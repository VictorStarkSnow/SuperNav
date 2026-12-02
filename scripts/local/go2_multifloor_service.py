#!/usr/bin/env python3
"""Go2 multi-floor navigation as a resident service for the web page (real-robot mode of multifloor.html).
NOT YET VERIFIED ON A ROBOT.

The same Navigator, SafetyGate, lidar localization, ObstacleGuard and watchdog as go2_multifloor_real.py; the
operator works from the page instead of the terminal:

    start   a floor and a pose clicked on the map, or a floor alone (the lidar searches the whole floor), or a floor
            and a rough position with a search radius
    goal    a floor and a point; preview the route; 开始 / 停止 (space bar) / ARM / 解除 ARM

Walking needs, as in the terminal program, --allow-walk at start-up AND ARM on the page; stairs need --allow-stairs
and going down --allow-down: the page cannot grant what the command line did not. Without --allow-walk (the
default) nothing is ever sent to the robot, not even StopMove: a dry run that shows the command it would send.
The robot stops (StopMove) and the gate disarms when the page has not polled for --heartbeat-s (3 s), when the
watchdog stops answering, on 停止 / space, and on every protection of the gate (tilt, stale state, error code,
follower fault).

    # on the robot's dock (Jetson, Python 3.8): source ~/supernav-go2/env.sh first (DDS writes segfault without it)
    python scripts/local/go2_multifloor_service.py --iface eth10 --host 0.0.0.0
    # ... walking: start the watchdog first (python scripts/local/go2_watchdog.py --iface eth10), then
    python scripts/local/go2_multifloor_service.py --iface eth10 --host 0.0.0.0 --allow-walk
    # the page: http://192.168.101.144:8792/ (the dock's Wi-Fi), or through the viewer:
    #     python -m supernav.web.server ... --go2-real http://192.168.101.144:8792   (multifloor.html → 真机)

Site maps: every data/go2/<name>/building that is not a simulation scene (the synthetic demo building and
data/go2/multifloor are left out; real mode never falls back to them), or the --building folders given. The page
chooses among them. Without any, the page says so.
    # without a robot (an in-process kinematic Go2 with a ray-cast lidar; nothing real is touched):
    python scripts/local/go2_multifloor_service.py --fake --building data/go2/multifloor/building --allow-walk \
        --allow-stairs --no-watchdog
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import signal
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from go2_lidar import ObstacleGuard, horizontal_slice, level  # noqa: E402
from go2_multifloor_real import (MOTION_STATES, Navigator, RobotState, SafetyGate, add_depth_args,  # noqa: E402
                                 add_detour_args, detour_options, make_depth, parse_states)
from multifloor_map import Building  # noqa: E402
from multifloor_nav import wrap  # noqa: E402
from system_load import SystemLoad  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "src/supernav/web/static"
PAGES = {"/multifloor.html": "text/html; charset=utf-8", "/multifloor.js": "text/javascript; charset=utf-8",
         "/multifloor.css": "text/css; charset=utf-8", "/go2.css": "text/css; charset=utf-8"}
PREFIX = "/api/go2real/"
ARM_WORD = "GO2_ARM"
LOW_BATTERY = 20                # % : the page warns below this


# ============================================================================================ front camera
class CameraFeed:
    """The newest front-camera JPEG, fetched only while someone is looking (a request within idle_s), at most hz a
    second. grab() -> JPEG bytes or None (on the robot: VideoClient.GetImageSample, ~12 ms, ~170 KB, passed through
    without decoding)."""

    def __init__(self, grab, hz=5.0, idle_s=3.0, clock=time.monotonic):
        self.grab, self.hz, self.idle_s, self.clock = grab, hz, idle_s, clock
        self.lock = threading.Lock()
        self.jpeg, self.stamp, self.wanted, self.error = None, -math.inf, -math.inf, ""
        self.frames = deque(maxlen=50)

    def frame(self, max_age=2.0):
        """-> JPEG bytes, or None when there is no fresh picture; marks the feed as wanted"""
        now = self.clock()
        with self.lock:
            self.wanted = now
            return self.jpeg if now - self.stamp <= max_age else None

    def rate(self, window=2.0):
        now = self.clock()
        with self.lock:
            return sum(1 for t in self.frames if now - t <= window) / window

    def step(self):
        """one grab if wanted; returns True if it grabbed"""
        if self.clock() - self.wanted > self.idle_s:
            return False
        try:
            jpeg = self.grab()
            self.error = ""
        except Exception as exc:                        # a camera problem must never touch navigation
            jpeg, self.error = None, repr(exc)
        if jpeg:
            now = self.clock()
            with self.lock:
                self.jpeg, self.stamp = bytes(jpeg), now
                self.frames.append(now)
        return True

    def run(self, stopping: threading.Event):
        while not stopping.is_set():
            t0 = time.monotonic()
            self.step()
            stopping.wait(max(0.02, 1.0 / self.hz - (time.monotonic() - t0)))


def video_client_grab():
    """the Go2 front camera over SDK2 (api/videohub); needs ChannelFactoryInitialize done (Go2Robot does it)"""
    from unitree_sdk2py.go2.video.video_client import VideoClient

    client = VideoClient()
    client.SetTimeout(1.0)
    client.Init()

    def grab():
        code, data = client.GetImageSample()
        return bytes(data) if code == 0 and data else None
    return grab


# ============================================================================================ the service
class Service:
    """Everything the page can do, behind one lock; tick() is one control step (20 Hz from run())."""

    def __init__(self, robot, building: Building | None, gate: SafetyGate, watchdog=None, clock=time.monotonic,
                 heartbeat_s=1.5, period=0.05, guard=None, nav_options=None, log_dir=None, source="robot",
                 allow_down=False, watchdog_note="", sites=None, camera: CameraFeed | None = None, vision=None,
                 planner=None, announce=None):
        """guard: a callable returning a new ObstacleGuard (or False for none) for every new start.
        sites: {name: Building} the page may choose from (default: just `building`, named "site"); building:
        the one in use first (None: no site map at all).
        vision: callable(site name) -> go2_visual_loc.VisualAssist or None (no visual map for that site): the
        front camera's part in localization (see Navigator); made again when the site changes.
        planner: a PlanWorker (route planning in a process of its own) or None: plan in the calling thread.
        announce: callable(text) that speaks on the robot without blocking (go2_voice.Announcer.say), or None."""
        self.planner = planner
        self.announce = announce
        self.obstacle_calls = None                      # go2_voice.ObstacleCalls, made with the first announcement
        self.sites = dict(sites) if sites is not None else ({"site": building} if building is not None else {})
        if building is None and self.sites:
            building = next(iter(self.sites.values()))
        self.site = next((k for k, b in self.sites.items() if b is building), None)
        self.robot, self.building, self.gate, self.watchdog, self.clock = robot, building, gate, watchdog, clock
        self.camera = camera
        self.vision_factory, self.vision = vision, None
        self.floor_matcher, self.matchers3d = "2d", {}   # --floor-matcher; GICP matchers per site (map preprocessed once)
        self._make_vision()
        self.heartbeat_s, self.period, self.source, self.allow_down = heartbeat_s, period, source, allow_down
        self.guard = guard or (lambda: True)
        self.nav_options = dict(nav_options or {})
        self.watchdog_note = watchdog_note
        self.lock = threading.RLock()
        self.nav = None
        self.start_request = None
        self.touched = clock()
        self.events = deque(maxlen=40)
        self.trail = deque(maxlen=3000)
        self.last = {}
        self.route_version = 0
        self.seen_trip = self.seen_failed = ""
        self.log_dir = Path(log_dir) if log_dir else None
        self.system = SystemLoad()                      # the machine the service (and the navigation) runs on
        self.step_times = deque(maxlen=200)             # step_ms of the last 10 s
        self.log = None
        self.faulted = ""                               # the control loop has died: see run()
        self.then = []                                  # the goals after the current one, in order (go "then")
        self.next_leg = None                            # the thread planning the next of them (see _next_goal)

    # ------------------------------------------------------------------ helpers
    def _make_vision(self):
        if self.vision is not None:
            self.vision.close()
            self.vision = None
        if self.vision_factory is not None and self.site is not None:
            try:
                self.vision = self.vision_factory(self.site)
            except Exception as exc:                    # no camera help: the lidar alone, as before
                self.vision = None
                print("视觉定位不可用：", repr(exc), flush=True)

    def note(self, text):
        self.events.append({"time": time.strftime("%H:%M:%S"), "text": text})
        print(time.strftime("%H:%M:%S"), text, flush=True)

    def touch(self):
        """the page is there (every poll and every button)"""
        self.touched = self.clock()

    def _floor(self, value):
        if self.building is None:
            raise ValueError("没有现场地图")
        if not isinstance(value, str) or value not in self.building.floors:
            raise ValueError("楼层不存在")
        return value

    @staticmethod
    def _xy(value, what):
        if (not isinstance(value, (list, tuple)) or len(value) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value)):
            raise ValueError(f"{what}坐标必须为有限 [x, y]")
        return [float(value[0]), float(value[1])]

    def _place(self, data, what):
        if not isinstance(data, dict):
            raise ValueError(f"缺少{what}")
        floor, xy = self._floor(data.get("floor")), self._xy(data.get("position"), what)
        if not self.building.floors[floor].contains(xy):
            raise ValueError(f"{what}不在 {floor} 的可行走区域内")
        return floor, xy

    def running(self):
        n = self.nav
        return bool(n and n.follower and not n.paused and not n.follower.finished and not n.follower.fault)

    # ------------------------------------------------------------------ operator actions
    def set_start(self, data):
        """{"floor", "position": [x, y] | null, "yaw_deg": deg | null, "search_radius": m | null}"""
        with self.lock:
            floor = self._floor(data.get("floor"))
            position, yaw, radius = data.get("position"), data.get("yaw_deg"), data.get("search_radius")
            if position is not None:
                position = self._xy(position, "起点")
                if not self.building.floors[floor].contains(position):
                    raise ValueError(f"起点不在 {floor} 的可行走区域内")
            if radius is not None:
                if isinstance(radius, bool) or not isinstance(radius, (int, float)) or not 0.2 <= radius <= 20:
                    raise ValueError("搜索半径须在 0.2–20 m")
                if position is None:
                    raise ValueError("按半径搜索需要在地图上点一个大致位置")
                yaw = 0.0 if yaw is None else yaw
            if yaw is not None:
                if isinstance(yaw, bool) or not isinstance(yaw, (int, float)) or not math.isfinite(yaw):
                    raise ValueError("朝向无效")
                yaw = math.radians(float(yaw))
            if position is not None and yaw is None:
                raise ValueError("给了起点位置就要给朝向（或改用激光搜索）")
            if self.gate.armed:
                self.gate.disarm()
                self.note("重新设起点：已解除 ARM")
            self.stop_robot()
            self._leave_nav()
            self.then = []
            if self.site not in self.matchers3d:
                from go2_multifloor_real import floor_matcher_options

                self.matchers3d[self.site] = floor_matcher_options(self.floor_matcher, self.building, self.note)
            self.nav = Navigator(self.robot, self.building, (floor, position, yaw), None, self.gate,
                                 clock=self.clock, guard=self.guard(), watchdog=self.watchdog, vision=self.vision,
                                 search_radius=float(radius) if radius is not None else None, **self.nav_options,
                                 **self.matchers3d[self.site])
            self.start_request = {"floor": floor, "position": position,
                                  "yaw_deg": None if yaw is None else math.degrees(yaw), "search_radius": radius}
            self.trail.clear()
            self.route_version += 1
            self.last = {}
            if position is not None and radius is None:
                self.note(f"起点：{floor} ({position[0]:.2f}, {position[1]:.2f}) {math.degrees(yaw):.0f}°")
            else:
                self.note(f"在 {floor} 用激光搜索起点" + (f"（{position[0]:.1f}, {position[1]:.1f} 附近 {radius} m）"
                                                          if radius is not None else "（整层）")
                          + "：请用遥控器让机器人原地慢转一圈")
            return self.snapshot()

    def select_site(self, data):
        """{"name"}: use another site map; forgets the start (and disarms), refused while navigating"""
        with self.lock:
            name = data.get("name")
            if not isinstance(name, str) or name not in self.sites:
                raise ValueError("没有这个现场地图")
            if self.running():
                raise ValueError("正在导航，先停止")
            if name != self.site:
                if self.gate.armed:
                    self.gate.disarm()
                self.stop_robot()
                self._leave_nav()
                self.nav, self.start_request, self.last = None, None, {}
                self.trail.clear()
                self.site, self.building = name, self.sites[name]
                self._make_vision()
                self.building.limits.allow_down = self.allow_down
                if hasattr(self.robot, "b"):            # the development stand-in ray-casts this map
                    self.robot.b = self.building
                self.route_version += 1
                self.note(f"现场地图：{name}")
            return self.snapshot()

    def preview(self, data):
        """{"goal": {"floor", "position"}, "start": {...} optional}: the route, nothing changes"""
        # the plan itself runs outside the lock: it takes ~1 s on the Orin NX, and the control thread waiting that
        # long for the lock sends no watchdog heartbeat (2026-11-30: a go tripped the watchdog this way)
        with self.lock:
            goal = self._place(data.get("goal"), "终点")
            nav = self.nav if self.nav is not None and self.nav.located else None
            plan = self._planner()
            if nav is None:
                if not data.get("start"):
                    raise ValueError("起点还没有确定：先设起点（或在地图上点一个起点来预览）")
                start = self._place(data["start"], "起点")
        if nav is not None:
            return nav.plan_from_here(goal, plan)
        route = plan(start, goal)
        if not self.gate.allow_stairs and len(route["floors"]) > 1:
            raise PermissionError("路线需要上下楼梯，但服务未以 --allow-stairs 启动")
        return route

    def _planner(self):
        """callable(start, goal) -> route on the current site (call it under the lock, use it outside)"""
        if self.planner is None:
            return self.building.plan
        site = self.site
        return lambda start, goal: self.planner(site, start, goal)

    def go(self, data):
        """{"goal": {...}, "then": [{...}, ...] optional}: follow the route to the goal (a new goal re-plans; the same
        one resumes), then on to each of `then` in turn (2026-12-01: 终点 1 → 终点 2). Each go replaces the list."""
        def check():
            nav = self.nav
            if nav is None or not nav.located:
                raise ValueError("起点还没有确定")
            if nav.failed:
                raise ValueError(nav.failed)
            if self.gate.allow_walk and not self.gate.armed:
                raise PermissionError("先 ARM" + (f"（{self.gate.tripped}）" if self.gate.tripped else ""))
            return nav

        with self.lock:
            goal = self._place(data.get("goal"), "终点")
            then = [self._place(g, f"终点 {i + 2}") for i, g in enumerate(data.get("then") or [])]
            self._refuse_if_faulted()
            nav = check()
            on_floor = nav.on_floor()
            plan = self._planner()
        # plan outside the lock (see preview): the control steps and their watchdog heartbeats go on meanwhile
        route = nav.plan_from_here(goal, plan) if on_floor else None
        with self.lock:
            self._refuse_if_faulted()
            if check() is not nav:
                raise ValueError("起点刚被重新设置，请再点一次")
            if nav.goal is None or nav.goal[0] != goal[0] or list(nav.goal[1]) != goal[1] or nav.follower is None:
                nav.set_goal(goal, route)
                self.route_version += 1
            nav.resume(route)
            self.route_version += 1                     # resume may have re-planned
            self.then = then
            self.note(f"开始导航 → {goal[0]} ({goal[1][0]:.2f}, {goal[1][1]:.2f})："
                      + " → ".join(nav.route["floors"]) + ("" if self.gate.allow_walk else "（演练，不发指令）")
                      + (f"；之后还有 {len(then)} 个终点" if then else ""))
            return self.snapshot()

    def _next_goal(self):
        """(under the lock, on arrival) go on to the next queued goal. go() plans outside the lock (~1 s on the
        robot), so it runs in a thread of its own: the control steps and the watchdog heartbeats go on meanwhile."""
        goal, rest = self.then[0], self.then[1:]
        self.then = []
        data = {"goal": {"floor": goal[0], "position": list(goal[1])},
                "then": [{"floor": g[0], "position": list(g[1])} for g in rest]}

        def run():
            try:
                self.go(data)
            except Exception as error:              # e.g. disarmed meanwhile: the page shows it, the robot stays
                self.note(f"前往下一个终点失败：{error}")

        self.next_leg = threading.Thread(target=run, daemon=True)
        self.next_leg.start()

    def stop(self, why="操作员停止"):
        with self.lock:
            was = self.running()
            self.stop_robot()
            if was:
                self.note(why)
            return self.snapshot()

    def stop_robot(self):
        """pause the route; the next step sends StopMove if the robot was moving"""
        n = self.nav
        if n is not None and n.follower is not None and not n.follower.finished:
            n.paused = True

    def restore_gait(self):
        """the robot's walking settings back after stairs (obstacle avoidance on again, ClassicWalk off): on disarm,
        a cleared goal, a new start and close. Never in a dry run (Navigator.restore_gait sends nothing there)."""
        nav = self.nav
        if nav is None or not self.gate.allow_walk:
            return
        why = nav.restore_gait()
        if why:
            self.note("恢复行走设置失败：" + why)

    def _leave_nav(self):
        """before the navigator is replaced: it gets no more steps, so stop the robot now if it was moving, and
        undo its stairs settings"""
        nav = self.nav
        if nav is None or not self.gate.allow_walk:
            return
        if nav.moving:
            nav.moving = False
            self.robot.stop()
        self.restore_gait()

    def arm(self, data):
        with self.lock:
            if data.get("confirm") != ARM_WORD:
                raise ValueError(f"需要确认字符串 {ARM_WORD}")
            if not self.gate.allow_walk:
                raise PermissionError("服务以演练模式启动（未加 --allow-walk），不能 ARM")
            self._refuse_if_faulted()
            if self.nav is None or not self.nav.located:
                raise ValueError("起点还没有确定，不能 ARM")
            if self.watchdog is not None:
                why = self.watchdog.problem(self.clock())
                if why:
                    raise PermissionError(why)
            self.touch()
            self.gate.arm(self.robot.read(), self.clock())   # refused unless a fresh state, walkable, with battery
            self.seen_trip = ""
            self.note("已 ARM")
            return self.snapshot()

    def disarm(self):
        with self.lock:
            self.stop_robot()
            if self.gate.armed:
                self.gate.disarm()
                self.note("已解除 ARM")
            self.restore_gait()
            return self.snapshot()

    def clear_goal(self):
        with self.lock:
            self.stop_robot()
            self.then = []
            if self.nav is not None:
                self.nav.clear_goal()
                self.restore_gait()
            self.route_version += 1
            return self.snapshot()

    # ------------------------------------------------------------------ control step
    def tick(self):
        now = self.clock()
        with self.lock:
            stale = self.heartbeat_s > 0 and now - self.touched > self.heartbeat_s     # 0: page heartbeat off
            if stale and self.running():
                self.stop_robot()
                self.note(f"网页 {self.heartbeat_s:.1f} 秒无响应：停止")
            if stale and self.gate.armed:
                self.gate.disarm("网页心跳超时")
            nav = self.nav
            if nav is None:
                if self.watchdog is not None:
                    self.watchdog.beat(False)           # keeps the watchdog's status visible on the page
                self.last = {"t": now, "mode": "nostart", "reason": "先设起点", "sent": [0.0, 0.0, 0.0]}
            else:
                was_running = self.running()
                t0 = time.monotonic()
                out = nav.step()
                out["step_ms"] = round((time.monotonic() - t0) * 1000, 1)
                self.step_times.append(out["step_ms"])
                self.last = out
                notes = nav.take_notes()
                for text in notes:
                    self.note(text)
                if "init" in out and out["init"]["ok"] and out.get("reason") not in notes:
                    self.note(out["reason"])
                if nav.failed and nav.failed != self.seen_failed:
                    self.seen_failed = nav.failed
                    self.note(nav.failed)
                if nav.located and nav.pose is not None:
                    p = nav.pose
                    floor = out.get("floor")
                    if (not self.trail or self.trail[-1][4] != floor
                            or math.hypot(p.x - self.trail[-1][0], p.y - self.trail[-1][1]) > 0.1):
                        self.trail.append((round(p.x, 3), round(p.y, 3), round(p.z, 3), round(p.yaw, 3), floor))
                f = nav.follower
                if was_running and f is not None and f.finished:
                    self.note("已到达" + (f"，前往下一个终点（还剩 {len(self.then)} 个）" if self.then else ""))
                    if self.announce is not None:
                        self.announce("已到达，前往下一个目的地。" if self.then else "已到达目的地。")
                    if self.then:
                        self._next_goal()
                elif was_running and f is not None and f.fault:
                    self.note("路线跟随故障：" + f.fault)
                if self.announce is not None:
                    if self.obstacle_calls is None:
                        from go2_voice import ObstacleCalls
                        self.obstacle_calls = ObstacleCalls()
                    text = self.obstacle_calls.update(out, self.clock(),
                                                      was_running and self.running() and self.gate.armed)
                    if text:
                        self.announce(text)
                if self.gate.tripped and self.gate.tripped != self.seen_trip:
                    self.seen_trip = self.gate.tripped
                    self.stop_robot()
                    self.note("保护停机：" + self.gate.tripped)
                    self.restore_gait()
                if self.log_dir is not None:
                    if self.log is None:
                        self.log_dir.mkdir(parents=True, exist_ok=True)
                        self.log = (self.log_dir / time.strftime("go2-web-%Y%m%d-%H%M%S.jsonl")).open("w")
                    self.log.write(json.dumps(out, ensure_ascii=False, default=float) + "\n")
        advance = getattr(self.robot, "advance", None)
        if callable(advance):
            advance(self.period, self.nav)

    def run(self, stopping: threading.Event):
        """the control loop. Should it ever end other than by `stopping` (an exception escaping the handler), the
        service is marked faulted: disarmed, the page is told, ARM and go are refused until it is restarted."""
        why = "控制循环已退出"
        try:
            while not stopping.is_set():
                t0 = time.monotonic()
                try:
                    self.tick()
                except Exception as exc:                # never leave the robot walking on an exception
                    with self.lock:
                        self.stop_robot()
                        if self.gate.armed:
                            self.gate.disarm(f"服务内部错误：{exc!r}")
                        self.note(f"服务内部错误：{exc!r}")
                        if self.gate.allow_walk:
                            try:
                                self.robot.stop()
                            except Exception as stop_exc:
                                self.note(f"StopMove 失败：{stop_exc!r}")
                stopping.wait(max(0.0, self.period - (time.monotonic() - t0)))
        except BaseException as exc:
            why = f"控制循环异常退出：{exc!r}"
            raise
        finally:
            if not stopping.is_set():
                self.fault(why)

    def fault(self, why):
        """the control loop is gone: nothing steps the navigator any more. Disarm, stop, and refuse ARM / go."""
        with self.lock:
            self.faulted = why or "控制循环已停止"
            self.gate.disarm(self.faulted)
            self.stop_robot()
            if self.gate.allow_walk:
                try:
                    self.robot.stop()
                except Exception as exc:
                    self.faulted += f"（StopMove 失败：{exc!r}）"
            try:
                self.note("服务故障：" + self.faulted + "，需重启服务")
            except Exception:
                pass

    def _refuse_if_faulted(self):
        if self.faulted:
            raise PermissionError(f"服务故障（{self.faulted}），需重启服务")

    def close(self):
        with self.lock:
            self.stop_robot()
            self.gate.disarm()
            if self.gate.allow_walk:                    # a dry run never sends anything, not even StopMove
                try:
                    self.robot.stop()
                finally:
                    self.restore_gait()
            if self.watchdog is not None:
                self.watchdog.close()
            if self.vision is not None:
                self.vision.close()
            if self.planner is not None:
                try:
                    self.planner.close()
                except Exception as exc:                # never let it cut the rest of the shutdown short
                    print("规划进程关闭出错：", repr(exc))
            if self.log is not None:
                self.log.close()

    # ------------------------------------------------------------------ what the page shows
    def layout(self):
        if self.building is None:
            return {"name": None, "floors": [], "connectors": [], "meta": {}, "service": self.flags(),
                    "error": "没有现场地图：把现场楼栋放到 data/go2/<名字>/building，或用 --building 指定"}
        info = self.building.layout()
        for f, floor in zip(info["floors"], self.building.floors.values()):
            f["walls"] = [] if floor.walls is None else np.argwhere(floor.walls).tolist()
        info["service"] = self.flags()
        return info

    def flags(self):
        return {"source": self.source, "walk": self.gate.allow_walk, "allow_stairs": self.gate.allow_stairs,
                "allow_down": self.allow_down, "heartbeat_s": self.heartbeat_s, "arm_word": ARM_WORD,
                "watchdog": self.watchdog is not None, "watchdog_note": self.watchdog_note,
                "low_battery": LOW_BATTERY, "site": self.site, "sites": sorted(self.sites),
                "camera": self.camera is not None, "walk_states": sorted(self.gate.walk_states),
                "vision": self.vision is not None,
                "motion_states": {str(k): v for k, v in MOTION_STATES.items()},
                "min_battery_arm": self.gate.min_battery_arm, "min_battery_walk": self.gate.min_battery_walk,
                "faulted": self.faulted}

    def route(self):
        with self.lock:
            nav = self.nav
            return {"version": self.route_version, "route": nav.route if nav is not None else None,
                    "goal": None if nav is None or nav.goal is None else {"floor": nav.goal[0],
                                                                          "position": list(nav.goal[1])}}

    def overlay(self, state, max_points=1500):
        """the lidar now, for the map: the wall-height slice the localizer matches, placed with the current map pose,
        and the floor height under the body measured in the cloud (the slice assumes body_height above it)"""
        nav = self.nav
        scan = getattr(self.robot, "scan", None)
        if nav is None or not nav.located or nav.pose is None or state is None or not callable(scan):
            return None
        got = scan(state, 0.5)
        if got is None or self.clock() - got[1] > 1.0:
            return None
        pts = np.asarray(got[0], float).reshape(-1, 3)
        lv = level(pts, state.rpy[0], state.rpy[1])
        r = np.hypot(lv[:, 0], lv[:, 1])
        ground = lv[(r > 0.4) & (r < 1.5) & (lv[:, 2] < -0.15), 2]
        sl = horizontal_slice(pts, state.rpy[0], state.rpy[1], nav.body_height)
        if len(sl) > max_points:
            sl = sl[np.linspace(0, len(sl) - 1, max_points).astype(int)]
        p = nav.pose
        c, s = math.cos(p.yaw), math.sin(p.yaw)
        world = np.column_stack([p.x + c * sl[:, 0] - s * sl[:, 1], p.y + s * sl[:, 0] + c * sl[:, 1]])
        return {"points": np.round(world, 2).tolist(), "floor": nav.floor,
                "ground_below_m": round(float(-np.median(ground)), 3) if len(ground) > 20 else None,
                "body_height_used": nav.body_height}

    def compute(self, system=None):
        """load of this machine, the control step times of the last 10 s, the lidar frame rate. Sample `system`
        outside the lock (nvidia-smi may take a while; the control loop must not wait for it)."""
        steps = sorted(self.step_times)
        rate = getattr(self.robot, "lidar_rate", None)
        depth = getattr(self.robot, "depth", None)
        return {"system": system,
                "step_ms": None if not steps else {"median": steps[len(steps) // 2],
                                                   "p95": steps[min(len(steps) - 1, int(len(steps) * 0.95))],
                                                   "max": steps[-1], "budget": round(self.period * 1000)},
                "lidar_hz": round(rate(), 1) if callable(rate) else None,
                "depth_hz": round(depth.rate(), 1) if depth is not None else None,
                "camera_hz": round(self.camera.rate(), 1) if self.camera is not None else None}

    def snapshot(self):
        system = self.system.sample()                   # outside the lock
        with self.lock:
            now = self.clock()
            nav, out = self.nav, self.last
            state = self.robot.read()
            power = self.robot.power() if callable(getattr(self.robot, "power", None)) else None
            robot = None
            if state is not None:
                robot = {"age_s": round(now - state.stamp, 3), "mode": state.mode, "error_code": state.error_code,
                         "body_height": state.body_height, "not_ready": self.gate.not_ready(state, arming=True),
                         "rpy_deg": [round(math.degrees(v), 1) for v in state.rpy],
                         "odometry": [round(float(v), 3) for v in state.position]}
            if power is not None:
                robot = dict(robot or {}, battery=power.get("soc"), voltage=power.get("voltage"),
                             battery_age_s=round(now - power["stamp"], 2))
            if self.watchdog is None:
                dog = {"enabled": False, "problem": self.watchdog_note}
            else:
                dog = {"enabled": True, "problem": self.watchdog.problem(now)}
            f = nav.follower if nav is not None else None
            stats = nav.localizer.stats if nav is not None else None
            connected = self.source == "robot" and state is not None and now - state.stamp < 1.0
            snap = {
                "service": self.flags(), "connected": connected, "armed": self.gate.armed, "tripped": self.gate.tripped,
                "running": self.running() and not self.faulted, "faulted": self.faulted,
                "stop_failure": getattr(self.robot, "stop_failure", ""),
                "gait_failure": getattr(self.robot, "gait_failure", ""),
                "heartbeat_age_s": round(now - self.touched, 2),
                "start": self.start_request, "located": bool(nav and nav.located),
                "failed": nav.failed if nav is not None else "",
                "goal": None if nav is None or nav.goal is None else {"floor": nav.goal[0], "position": list(nav.goal[1])},
                "then": [{"floor": g[0], "position": list(g[1])} for g in self.then],
                "route_version": self.route_version, "finished": bool(f and f.finished), "fault": f.fault if f else None,
                "mode": out.get("mode"), "floor": out.get("floor"), "pose": out.get("pose"),
                "progress": out.get("progress"), "reason": out.get("reason", ""), "message": out.get("message", ""),
                "wanted": out.get("wanted"), "sent": out.get("sent"), "obstacle": out.get("obstacle"),
                "scan": out.get("scan"), "init": out.get("init"), "step_ms": out.get("step_ms"),
                "relocalized": None if stats is None else {"accepted": stats["accepted"] + stats["accepted3d"],
                                                           "scans": stats["scans"] + stats["scans3d"],
                                                           "matcher": nav.floor_matcher if nav is not None else None},
                "robot": robot, "watchdog": dog, "events": list(self.events)[-12:],
                "trail": [list(p) for p in list(self.trail)[-1500:]],
                "compute": self.compute(system),
                "lidar": self.overlay(state) if connected or self.source != "robot" else None,
                "local_map": nav.local_view(now) if nav is not None else None,
                "detour": out.get("detour"), "blocked": out.get("blocked", ""), "sweep": out.get("sweep", ""),
                "camera": None if self.camera is None else {"error": self.camera.error},
                "vision": None if self.vision is None else (out.get("vision") or self.vision.status()),
            }
            return _clean(snap)


def _clean(value):
    """JSON-safe: numpy -> python, NaN / inf -> None"""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    return value


# ============================================================================================ a robot without a robot
class FakeGo2:
    """An in-process stand-in for the page and the tests: true pose in the map, odometry that drifts a little, a
    horizontal lidar slice ray-cast against the floor's wall grid, height from the route while on it. It does what
    it is told immediately (no dynamics). Its lidar is a 2D slice (steps would be walls in it): run it without the
    obstacle guard (--no-guard)."""

    def __init__(self, building, floor, x, y, yaw, error_code=100, battery=80, clock=time.monotonic, body_height=0.32):
        self.b, self.clock = building, clock
        self.x, self.y, self.yaw = x, y, yaw
        self.z = building.floors[floor].elevation
        self.ox, self.oy, self.oz, self.oyaw = 12.0, -4.0, 0.31, 0.7       # odometry starts somewhere else
        self.cmd, self.error_code, self.battery, self.body_height = (0.0, 0.0, 0.0), error_code, battery, body_height
        self.moves = self.stops = 0
        self.gaits = []
        self.last = clock()

    def read(self):
        return RobotState(self.clock(), (self.ox, self.oy, self.oz), (0.0, 0.0, self.oyaw), self.error_code, 0,
                          self.body_height, self.battery)

    def power(self):
        return {"stamp": self.clock(), "soc": self.battery, "voltage": 27.5, "current_ma": -2500}

    def move(self, vx, vy, wz):
        self.cmd = (vx, vy, wz)
        self.moves += 1

    def stop(self):
        self.cmd = (0.0, 0.0, 0.0)
        self.stops += 1

    def set_gait(self, name):
        self.gaits.append(name)

    def scan(self, state=None, window=1.0):
        floor = self.b.floor_at(self.z, 0.05)
        if floor is None:
            return None
        f = self.b.floors[floor]
        if f.walls is None:
            return None
        steps = np.arange(0.2, 10.0, 0.03)
        angles = np.linspace(-math.pi, math.pi, 160, endpoint=False)
        px = self.x + np.cos(self.yaw + angles)[:, None] * steps
        py = self.y + np.sin(self.yaw + angles)[:, None] * steps
        i = np.rint((px - f.origin[0]) / f.resolution).astype(int)
        j = np.rint((py - f.origin[1]) / f.resolution).astype(int)
        inside = (i >= 0) & (i < f.walls.shape[0]) & (j >= 0) & (j < f.walls.shape[1])
        hit = inside & f.walls[np.clip(i, 0, f.walls.shape[0] - 1), np.clip(j, 0, f.walls.shape[1] - 1)]
        rows = np.flatnonzero(hit.any(axis=1))
        r = steps[hit[rows].argmax(axis=1)]
        a = angles[rows]
        return np.column_stack([r * np.cos(a), r * np.sin(a), np.zeros(len(r))]), self.clock()

    def advance(self, dt, nav):
        vx, _, wz = self.cmd
        d = vx * dt
        self.yaw = wrap(self.yaw + wz * dt)
        self.x, self.y = self.x + d * math.cos(self.yaw), self.y + d * math.sin(self.yaw)
        self.oyaw = wrap(self.oyaw + wz * dt + math.radians(0.3) * abs(d))
        self.ox += 1.02 * d * math.cos(self.oyaw)
        self.oy += 1.02 * d * math.sin(self.oyaw)
        f = nav.follower if nav is not None else None
        if f is not None and d:
            seg = f.paths[f.seg]
            z = float(seg[np.linalg.norm(seg[:, :2] - [self.x, self.y], axis=1).argmin(), 2])
            self.oz += z - self.z
            self.z = z


# ============================================================================================ HTTP
def stop_is_beacon(raw: bytes) -> bool:
    """a stop request body {"hidden": true}: sent by the page (navigator.sendBeacon) when it is hidden or closed"""
    try:
        data = json.loads(raw)
    except ValueError:
        return False
    return isinstance(data, dict) and data.get("hidden") is True


class Handler(BaseHTTPRequestHandler):
    server_version = "go2-multifloor"
    # keep-alive: the page polls state every 300 ms over one connection instead of a new TCP connection each time
    # (on a lossy link a lost SYN alone costs 1 s, most of --heartbeat-s). Every answer carries Content-Length;
    # an error answer closes the connection (a request body may be left unread); an idle connection is closed
    # after `timeout` seconds so the threads of vanished pages do not pile up.
    protocol_version = "HTTP/1.1"
    timeout = 30

    def log_message(self, *_):
        pass

    def send(self, code, body, ctype="application/json; charset=utf-8"):
        gzip_ok = False
        if not isinstance(body, (bytes, bytearray)):
            body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
            gzip_ok = True                                   # JSON only: never the camera's JPEG
        if code >= 400:
            self.close_connection = True
        zipped = gzip_ok and len(body) > 1024 and "gzip" in (self.headers.get("Accept-Encoding") or "")
        if zipped:
            body = gzip.compress(body, compresslevel=5)
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        if zipped:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        service, url = self.server.service, urlsplit(self.path)
        try:
            if url.path == "/":
                self.send_response(302)
                self.send_header("Location", "/multifloor.html#real")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if url.path in PAGES and (STATIC / url.path[1:]).is_file():
                return self.send(200, (STATIC / url.path[1:]).read_bytes(), PAGES[url.path])
            if url.path == PREFIX + "state":
                # ?observer=1 (monitors, scripts): read only, NOT the page's heartbeat; a script polling the state
                # can never keep the robot walking after the page has gone
                if parse_qs(url.query).get("observer") != ["1"]:
                    service.touch()
                return self.send(200, service.snapshot())
            if url.path == PREFIX + "camera.jpg":
                frame = service.camera.frame() if service.camera is not None else None
                if frame is None:
                    return self.send(404, {"error": "无画面"})
                return self.send(200, frame, "image/jpeg")
            if url.path == PREFIX + "layout":
                return self.send(200, service.layout())
            if url.path == PREFIX + "route":
                return self.send(200, _clean(service.route()))
            return self.send(404, {"error": "not found"})
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        service, url = self.server.service, urlsplit(self.path)
        actions = {"site": service.select_site, "start": service.set_start, "plan": service.preview, "go": service.go,
                   "stop": lambda d: service.stop(), "arm": service.arm, "disarm": lambda d: service.disarm(),
                   "clear": lambda d: service.clear_goal()}
        name = url.path[len(PREFIX):] if url.path.startswith(PREFIX) else ""
        if name not in actions:
            return self.send(404, {"error": "not found"})
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            return self.send(403, {"error": "不允许跨站控制"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 4096:
                raise ValueError("请求过大")
            raw = self.rfile.read(n) if n else b""
            if name == "stop":
                # a stop may come from navigator.sendBeacon (the page being hidden or closed): text/plain, any
                # body. It takes no arguments and only ever stops. The page's beacon ({"hidden": true}) is no
                # heartbeat.
                hidden = stop_is_beacon(raw)
                if not hidden:
                    service.touch()
                return self.send(200, _clean(service.stop("网页已隐藏或关闭：停止" if hidden else "操作员停止")))
            data = json.loads(raw) if raw else {}
            if not isinstance(data, dict):
                raise ValueError("请求必须为 JSON 对象")
            service.touch()
            return self.send(200, _clean(actions[name](data)))
        except (ValueError, PermissionError, KeyError, TypeError) as exc:
            return self.send(400, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


# ============================================================================================ command line
def is_simulation_scene(folder: Path, building: Building):
    """the procedurally generated demo building and the simulation scenes: never a site map"""
    return bool((building.meta or {}).get("synthetic")) or folder.resolve().parent == (ROOT / "data/go2/multifloor").resolve()


# ------------------------------------------------------------------------ route planning in a process of its own
# A plan is pure Python, ~0.7-0.9 s on the Orin NX for the office + 1027 site map. In a thread it starves the control
# thread of the GIL (measured on the robot 2026-11-30: control steps 0.68 s apart during a plan; 0.19 s with a 1 ms
# switch interval), long enough for the watchdog (0.5 s) to stop the robot. In a process of its own it costs the
# control loop nothing.
_PLAN_SITES = {}


def _plan_init(folders, allow_down):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from multifloor_map import Building as _Building

    for name, folder in folders.items():
        b = _Building.load(folder)
        b.limits.allow_down = allow_down
        _PLAN_SITES[name] = b


def _plan_job(site, start, goal):
    return _PLAN_SITES[site].plan(start, goal)


def _plan_serve(conn, folders, allow_down):
    """the worker process: load the maps, then answer (site, start, goal) with ("ok", route) / ("error", exception)"""
    _plan_init(folders, allow_down)
    conn.send(("ok", None))
    while True:
        try:
            req = conn.recv()
        except (EOFError, OSError):
            return
        if req is None:
            return
        try:
            conn.send(("ok", _plan_job(*req)))
        except Exception as exc:                        # no route, unknown site: the caller gets the exception
            conn.send(("error", exc))


class PlanWorker:
    """Building.plan of each site in one worker process (spawned, so nothing of the DDS threads is inherited). A plain
    Process and a Pipe: ProcessPoolExecutor hangs at exit on the dock's Python 3.8."""

    def __init__(self, folders, allow_down=False, timeout=30.0):
        import multiprocessing

        self.folders, self.allow_down, self.timeout = {k: str(v) for k, v in folders.items()}, allow_down, timeout
        self.ctx = multiprocessing.get_context("spawn")
        self.lock = threading.Lock()                    # one request at a time
        self.proc = self.conn = None
        self._start()

    def _start(self):
        self.conn, child = self.ctx.Pipe()
        self.proc = self.ctx.Process(target=_plan_serve, args=(child, self.folders, self.allow_down), daemon=True,
                                     name="plan-worker")
        self.proc.start()
        child.close()
        self._answer(180.0)                             # the maps are loaded now, not on the first plan

    def _answer(self, timeout):
        if not self.conn.poll(timeout):
            self._stop()                                # a late answer would be taken for the next request's
            raise TimeoutError(f"规划进程 {timeout:.0f} 秒没有回应")
        kind, value = self.conn.recv()
        if kind == "error":
            raise value
        return value

    def __call__(self, site, start, goal):
        with self.lock:
            if self.proc is None or not self.proc.is_alive():
                self._start()
            self.conn.send((site, (start[0], list(start[1])), (goal[0], list(goal[1]))))
            return self._answer(self.timeout)

    def _stop(self):
        if self.proc is None:
            return
        try:
            self.conn.send(None)
        except (OSError, ValueError):
            pass
        self.proc.join(2.0)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(1.0)
        self.conn.close()
        self.proc = self.conn = None

    def close(self):
        with self.lock:
            self._stop()


def load_sites(folders, fake=False, error=None):
    """{name: Building}. Given folders: those (simulation scenes only with --fake). Otherwise every site map under
    data/go2/ (simulation scenes left out; with --fake and nothing else, the demo building for development)."""
    sites = {}
    if folders:
        for folder in folders:
            b = Building.load(folder)
            if is_simulation_scene(folder, b) and not fake:
                (error or print)(f"{folder} 是仿真场景，不是现场地图（只能和 --fake 一起用）")
                continue
            b.folder = folder
            sites[folder.resolve().parent.name if folder.name == "building" else folder.name] = b
        return sites
    for path in sorted((ROOT / "data/go2").glob("*/building/building.json")):
        b = Building.load(path.parent)
        b.folder = path.parent
        if not is_simulation_scene(path.parent, b):
            sites[path.parents[1].name] = b
    if fake and not sites and (ROOT / "data/go2/multifloor/building/building.json").is_file():
        sites["demo"] = Building.load(ROOT / "data/go2/multifloor/building")
        sites["demo"].folder = ROOT / "data/go2/multifloor/building"
    return sites


def visual_dirs(sites, folders=None):
    """{site name: <site>/visual} for the sites that have a visual map (db.npz)"""
    where = {}
    for folder in folders or []:
        folder = Path(folder).resolve()
        name = folder.parent.name if folder.name == "building" else folder.name
        where[name] = (folder.parent if folder.name == "building" else folder) / "visual"
    out = {}
    for name in sites:
        d = where.get(name, ROOT / "data/go2" / name / "visual")
        if (d / "db.npz").is_file():
            out[name] = d
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--iface", help="network interface wired to the Go2 (on the Go2 dock: eth10)")
    p.add_argument("--building", type=Path, action="append",
                   help="site map folder with building.json (repeat for several); default: every "
                        "data/go2/<name>/building that is not a simulation scene")
    p.add_argument("--default-site", default="",
                   help="site map the page opens with (a name from data/go2/<name>/building); default: the first one")
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0: reachable from other computers")
    p.add_argument("--port", type=int, default=8792)
    p.add_argument("--allow-walk", action="store_true", help="may send velocity commands (still needs ARM on the page)")
    p.add_argument("--allow-stairs", action="store_true", help="may take stairs upwards")
    p.add_argument("--allow-down", action="store_true", help="may also take stairs downwards")
    p.add_argument("--heartbeat-s", type=float, default=3.0,
                   help="stop when the page has not polled for this long. 3 s since 2026-11-27 (was 1.5): on a "
                        "~1 Mbit/s 4G / radio link with 720p video 1.5 s stopped the robot 2-3 times per test, 3 s "
                        "never (docs/GO2_REMOTE_LINK.zh-CN.md); a lost page then stops it after <= 3 s, ~1.2 m at 0.4 m/s. 0: off (2026-12-01, on request: the page's link dropped for 3 s on the stairs) -- "
                        "a lost page then does NOT stop the robot; the stop button, the remote and the other guards still do")
    p.add_argument("--stairs-gait", choices=["default", "classic", "free"], default="default")
    p.add_argument("--builtin-avoid", choices=["off", "stairs"], default="off",
                   help="Unitree's own obstacle avoidance: off for good (default since 2026-11-30, at the operator's request: it halts in front of steps and door posts; our lidar and depth guards stop the robot) or off on the stairs only and restored after them")
    p.add_argument("--state-topic", default="rt/sportmodestate")
    p.add_argument("--cloud-topic", default="rt/utlidar/cloud_base",
                   help="L1 lidar point cloud (default: Unitree's body-frame copy); empty string = no lidar")
    p.add_argument("--cloud-frame", choices=["body", "odom", "lidar"], default="body",
                   help="body (cloud_base), odom (cloud_deskewed, unverified), lidar (raw cloud: do not use)")
    p.add_argument("--battery-topic", default="rt/lf/lowstate", help="battery (bms_state.soc); empty = none")
    p.add_argument("--no-z-check", action="store_true")
    p.add_argument("--no-relocalize", action="store_true")
    p.add_argument("--no-guard", action="store_true", help="no lidar obstacle stop (not recommended)")
    p.add_argument("--no-drop-check", action="store_true", help="the guard looks for obstacles only, not for edges")
    add_depth_args(p)
    add_detour_args(p)
    p.add_argument("--watchdog", default="127.0.0.1:47110", help="HOST:PORT of go2_watchdog.py")
    p.add_argument("--watchdog-timeout", type=float, default=0.5)
    p.add_argument("--no-watchdog", action="store_true", help="walk without the watchdog process (not recommended)")
    p.add_argument("--body-height", type=float, default=0.30, help="body centre above the ground (the D435i guard)")
    p.add_argument("--floor-matcher", default="auto", choices=["auto", "2d", "3d"],
                   help="scan matching on floors: 3d = the whole levelled cloud against the building's map3d with "
                        "small_gicp (GICP; falls back to the numpy CloudMatcher without it), 2d = the wall slice against "
                        "the wall grid, auto (default) = 3d when small_gicp imports and the site has a map3d. Same gates "
                        "either way (odometry drift bound, IMU heading bound, turn rate, camera check); the start search "
                        "stays 2D. Orin NX 2026-11-27, office: small_gicp 33 ms vs 2D 42 ms per match")
    p.add_argument("--lidar-height", type=float, default=0.37,
                   help="height of the lidar cloud's frame (rt/utlidar/cloud_base, base_link) above the ground when "
                        "standing (m): the lidar obstacle guard's expected ground and the wall slice. Measured on the "
                        "robot 2026-11-27: the ground is 0.37 m below base_link (the body centre of --body-height, "
                        "which the D435i extrinsic uses, is ~5 cm lower). With 0.30 the flat floor read as a drop.")
    p.add_argument("--walk-states", default="100,1015,1091",
                   help="error_code values (motion states) the robot may walk in; measured: 100 standing/walking")
    p.add_argument("--min-battery", type=int, default=15, help="refuse ARM below this battery %%")
    p.add_argument("--stop-battery", type=int, default=8, help="stop a walking robot below this battery %%")
    p.add_argument("--init-timeout", type=float, default=60.0)
    p.add_argument("--record", type=Path, help="folder: keep the raw robot state and lidar for go2_record.py")
    p.add_argument("--log-dir", type=Path, help="write every control step as JSON lines here")
    p.add_argument("--no-announce", action="store_true",
                   help="no spoken announcements on the robot's speaker (default: on with a real robot when the "
                        "TTS voice is there, see go2_voice.py / go2_say.py)")
    p.add_argument("--voice", type=Path, default=None, help="the TTS voice directory (default: go2_say.DEFAULT_VOICE)")
    p.add_argument("--camera-hz", type=float, default=5.0,
                   help="front camera pictures a second while the page shows them (0 = no camera)")
    p.add_argument("--no-visual", action="store_true",
                   help="lidar only: do not use the front camera against the site's visual map (<site>/visual)")
    p.add_argument("--visual-period", type=float, default=5.0, help="seconds between camera checks of the pose")
    p.add_argument("--visual-stop", action="store_true",
                   help="pause the navigation when the camera disagrees with the lidar twice in a row")
    p.add_argument("--visual-threads", type=int, default=2, help="CPU threads of the visual worker process")
    p.add_argument("--visual-device", default="auto", choices=["auto", "cuda", "onnx"],
                   help="XFeat on the GPU (torch CUDA) when there is one (auto), or always the CPU (onnx)")
    p.add_argument("--visual-pnp", default="go2", choices=["go2", "r1"],
                   help="PnP of the visual localizer: go2_pnp (P3P LO-RANSAC) or r1_loc_lite.pnp (the old EPnP RANSAC)")
    p.add_argument("--visual-post", default="gpu", choices=["cpu", "gpu"],
                   help="with XFeat on CUDA: keypoint selection + undistortion on the GPU (default) or the CPU")
    p.add_argument("--visual-match", default="gpu", choices=["cpu", "gpu"],
                   help="with XFeat on CUDA: descriptor matching on the GPU (default) or the CPU. Both cpu = the "
                        "'hybrid': not faster on the Orin NX (126 vs 123 ms, 2026-11-27), but ~12 MB GPU memory "
                        "instead of ~340 MB")
    p.add_argument("--fake", action="store_true", help="no robot: an in-process kinematic Go2 (for the page and tests)")
    p.add_argument("--fake-start", default="", help="--fake: true start FLOOR,X,Y,YAW_DEG (default: the map's start)")
    p.add_argument("--fake-error-code", type=int, default=100, help="--fake: error_code (motion state) it reports")
    p.add_argument("--fake-battery", type=int, default=80, help="--fake: battery %% the fake robot reports")
    a = p.parse_args()

    sites = load_sites(a.building, a.fake, p.error)
    for b in sites.values():
        b.limits.allow_down = a.allow_down
    if a.default_site:
        if a.default_site not in sites:
            p.error(f"--default-site {a.default_site}: 没有这张地图（有：{', '.join(sites) or '无'}）")
        sites = {a.default_site: sites[a.default_site], **sites}        # the page lists the default first
    building = next(iter(sites.values()), None)
    if a.fake and building is None:
        p.error("--fake needs a map")
    gate = SafetyGate(allow_walk=a.allow_walk, allow_stairs=a.allow_stairs, walk_states=parse_states(a.walk_states),
                      min_battery_arm=a.min_battery, min_battery_walk=a.stop_battery)
    recorder = None
    depth_guard = None
    if a.fake:
        if a.fake_start:
            fl, x, y, yaw = a.fake_start.split(",")
        else:
            s = (building.meta or {}).get("start") or {"floor": next(iter(building.floors)), "position": None}
            fl = s["floor"]
            x, y = s["position"] if s.get("position") else building.floors[fl].planner.point(
                tuple(np.argwhere(building.floors[fl].free)[0]))[:2]
            yaw = 0.0
        robot = FakeGo2(building, fl, float(x), float(y), math.radians(float(yaw)), error_code=a.fake_error_code,
                        battery=a.fake_battery)
        source = "fake"
    else:
        if not a.iface:
            p.error("--iface is required (or --fake)")
        if a.record:
            from go2_record import Recorder

            recorder = Recorder(a.record, source="go2", lidar_frame=a.cloud_frame, lidar_topic=a.cloud_topic,
                                building=",".join(sorted(sites)),
                                body_height=a.lidar_height)
        from go2_multifloor_real import Go2Robot

        depth, depth_guard = make_depth(a)
        robot = Go2Robot(a.iface, a.state_topic, a.stairs_gait, a.cloud_topic, a.cloud_frame, recorder,
                         battery_topic=a.battery_topic, depth=depth, builtin_avoid=a.builtin_avoid)
        source = "robot"
        if a.allow_walk and a.builtin_avoid == "off":      # a dry run never changes the robot's settings
            why = robot.builtin_avoid_off()
            print("自带避障：" + (f"关闭失败（{why}）" if why else "已关闭（一直关闭，由激光和深度相机避障）"))
    watchdog, dog_note = None, ""
    if not a.allow_walk:
        dog_note = "演练模式不需要看门狗"
    elif a.no_watchdog:
        dog_note = "已用 --no-watchdog 关闭（不建议）"
        print("注意：没有看门狗。服务卡住或崩溃时，机器人何时停下取决于固件。")
    else:
        from go2_watchdog import Heartbeat, parse_address

        watchdog = Heartbeat(parse_address(a.watchdog), timeout=a.watchdog_timeout)
        why = watchdog.handshake()
        if why:
            print(f"{why}。先在另一个终端启动：python scripts/local/go2_watchdog.py --iface {a.iface or 'eth10'}"
                  "（或加 --no-watchdog，不建议）")
            return
        print("看门狗已连接：", a.watchdog)
    no_guard = a.no_guard or (not a.fake and not a.cloud_topic)
    guard = (lambda: False) if no_guard else \
        (lambda: ObstacleGuard(body_height=a.lidar_height, drop_check=not a.no_drop_check))
    if no_guard:
        print("注意：激光障碍急停已关闭。")
    if not sites:
        print("注意：没有现场地图（data/go2/<名字>/building）。网页上会提示，不能设起点。")
    else:
        print("现场地图：", "、".join(sites))
    announcer = None
    if source == "robot" and not a.no_announce:
        try:
            from go2_say import DEFAULT_VOICE
            from go2_voice import Announcer, robot_speaker

            voice = a.voice or DEFAULT_VOICE
            if Path(voice).is_dir():
                announcer = Announcer(robot_speaker(voice))
                print(f"语音播报：已开启（{voice}，喊话模式）")
            else:
                print(f"语音播报：没有语音模型（{voice}），不播报")
        except Exception as exc:                        # no speech: navigation still runs
            print("注意：语音播报不可用：", repr(exc))
    camera = None
    if a.camera_hz > 0 and source == "robot":
        try:
            camera = CameraFeed(video_client_grab(), hz=a.camera_hz)
        except Exception as exc:                        # no camera: navigation still runs
            print("注意：前置相机不可用：", repr(exc))
    vision = None
    vdirs = visual_dirs(sites, a.building) if camera is not None and not a.no_visual else {}
    if vdirs:
        from go2_visual_loc import VisualAssist

        print("视觉地图：", "、".join(f"{k}（{v}）" for k, v in vdirs.items()))

        def vision(name):
            if name not in vdirs:
                return None
            return VisualAssist(vdirs[name], frame=lambda: camera.frame(max_age=0.5), threads=a.visual_threads,
                                device=a.visual_device, pnp=a.visual_pnp, post=a.visual_post,
                                match=a.visual_match)
    elif camera is not None and not a.no_visual:
        print("没有视觉地图（<现场>/visual/db.npz），只用激光定位")
    sys.setswitchinterval(0.001)        # CPU-bound Python threads (the start search) yield the GIL 5x sooner
    planner = PlanWorker({name: b.folder for name, b in sites.items()}, a.allow_down) if sites else None
    service = Service(robot, building, gate, watchdog, sites=sites, camera=camera, heartbeat_s=a.heartbeat_s, guard=guard,
                      announce=announcer.say if announcer is not None else None,
                      vision=vision, planner=planner,
                      nav_options=dict(relocalize=not a.no_relocalize, body_height=a.lidar_height,
                                       init_timeout=a.init_timeout, z_check=not a.no_z_check,
                                       vision_period=a.visual_period, vision_stop=a.visual_stop,
                                       depth_guard=depth_guard, **detour_options(a)),
                      log_dir=a.log_dir, source=source, allow_down=a.allow_down, watchdog_note=dog_note)
    service.floor_matcher = a.floor_matcher
    server = Server((a.host, a.port), Handler)
    server.service = service
    stopping = threading.Event()
    loop = threading.Thread(target=service.run, args=(stopping,), daemon=True)
    loop.start()
    if camera is not None:
        threading.Thread(target=camera.run, args=(stopping,), daemon=True).start()

    def shutdown(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, shutdown)
    label = {"fake": "假机器人", "robot": "真机"}[source]
    mode = "可行走（仍需网页 ARM）" if a.allow_walk else "演练模式，不发任何指令"
    print(f"Go2 跨楼层导航服务（{label}，{mode}；楼梯 {'允许' if a.allow_stairs else '不允许'}，"
          f"下楼 {'允许' if a.allow_down else '不允许'}）→ http://{a.host}:{a.port}/", flush=True)
    if a.stairs_down == "backward":
        print(f"下楼梯：背对楼梯倒着下（{getattr(a, 'stairs_back_speed', 0.15):.2f} m/s；激光看身后，深度相机不看；身后贴近机身处看不到，请有人跟着）", flush=True)
    if a.heartbeat_s <= 0:
        print("网页心跳保护：已关闭（--heartbeat-s 0）——网页断开不会让机器人停下，只能用停止按钮、遥控器或其他保护停", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stopping.set()
        loop.join(timeout=2.0)
        service.close()
        server.server_close()
        if recorder:
            recorder.close()
            print("原始数据已保存：", a.record)


if __name__ == "__main__":
    main()
