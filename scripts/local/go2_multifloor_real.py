"""Multi-floor navigation on the real Unitree Go2 (EDU, SDK2 over DDS). NOT YET VERIFIED ON A ROBOT.

Same map, planner and route follower as the simulation (multifloor_map / multifloor_nav); only the robot differs:

    sensors     rt/sportmodestate: odometry position (x, y, z), IMU roll/pitch/yaw, error code      (Go2Robot.read)
                rt/utlidar/cloud_base: L1 lidar as Unitree publishes it already in the body frame (base_link,
                15 Hz); the last second of clouds, each placed with the odometry at its own stamp
                (go2_lidar.CloudBuffer). The raw rt/utlidar/cloud (utlidar_lidar frame) with the go2.urdf mounting
                pose does NOT match the robot (the ground comes out tilted 26 degrees): do not use it
    pose        start: the operator gives the floor, and either the pose or nothing (then the robot searches the
                whole floor with the lidar, or a circle around a rough position: --search-radius);
                then odometry -> map, corrected on every floor that has a wall grid by matching the lidar to it at
                2 Hz (multifloor_localize); the height is re-anchored each time a floor is reached; on stairs and
                landings, if the building has a 3D point map (building/map3d.npz), the levelled cloud is matched to
                it (x, y, z, yaw)
    locomotion  the built-in sport service: SportClient.Move(vx, vy, wz) at 20 Hz, StopMove to stop. Stairs use the
                built-in gait with obstacle avoidance switched off (current firmware climbs in its default gait;
                the old SwitchGait "climb" mode no longer exists in SDK2). No low-level joint control here.
    safety      SafetyGate: nothing moves unless the process was started with --allow-walk AND the operator typed
                ARM; stairs additionally need --allow-stairs (and --allow-down to descend). Any stale state, tilt
                beyond the limit, robot error code, follower fault, or disarm gives zero velocity.
                ObstacleGuard: something in the lidar in front of the robot (not ground, not above it) slows it
                down and stops it; it walks on once the way has been clear for a second. On level floors it also
                stops before ground that drops away or is missing along the arc it is turning on (it may still
                turn on the spot there). No lidar data: no walking.
                Local detour (go2_local_map, on by default, --no-detour): a rolling 6 m map of what the lidar (and
                the depth camera) see; blocked for detour_after_s on a level floor segment, the robot plans a short
                path around on (floor free grid AND local map free) back onto the route, or reports "路被堵" and
                waits. Never on stairs / connectors. Detour commands still pass the SafetyGate and the guard (then
                looking along the arc as well), and turns on the spot are checked against the swept body.
                Depth camera (optional, --depth-url): the D435i's depth through the same guard (go2_depth), a second
                check; the worse of the two answers is obeyed. No fresh depth: no walking.
                Watchdog (go2_watchdog.py, a process of its own, required with --allow-walk): heartbeats every
                step; if they stop while armed it sends StopMove itself; if it stops answering, the navigator
                disarms.
                Stopping is always StopMove (the robot keeps standing); Damp is never sent: on stairs it would fall.

Without --allow-walk the program is a dry run: it reads the robot, localizes, and prints the command it *would*
send while a person walks the robot with the remote. Use that first to check odometry and floor tracking.

    python scripts/local/go2_multifloor_real.py --iface eth0 --building data/go2/site/building \
        --start F1 1.5 6.5 0 --goal F3 1.3 2.0                      # dry run
    ... --start F1 --goal F3 1.3 2.0                                 # find the start on F1 with the lidar
    ... --record data/go2/site/recordings/run1                       # keep the raw state and lidar for go2_record.py
    ... --allow-walk                                                 # same floor only
    ... --allow-walk --allow-stairs                                  # up the stairs
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from go2_depth import tagged, worse
from go2_lidar import CloudBuffer, ObstacleGuard, horizontal_slice, level, rotation  # noqa: F401  (re-exported)
from go2_local_map import LIDAR_ORIGIN, LocalMap, View, plan_detour, sweep_hazard
from multifloor_localize import Localizer, Match, OdomAligner  # noqa: F401  (OdomAligner re-exported)
from multifloor_map import Building
from multifloor_nav import Command, RouteFollower, wrap

ROOT = Path(__file__).resolve().parents[2]
# Slower than the simulation: the built-in controller, a person next to the robot. Backing off after a stall
# (walking backwards on stairs) stays off on the real robot; one re-stand in place (stall_recover: StopMove +
# BalanceStand, Navigator._recover) is tried first, then a stall is a fault and the operator decides.
# 2026-12-02: on the steps the Go2's own gait slowed to a halt at 0.3 m/s commanded (its reported speed fell to
# 0.07, then 0 and it stood still under further commands); driven by the remote at 0.42 up / 0.55 backing down it
# climbed fine. Hence 0.45 up and stair_creep 0.3 (--stairs-speed / --stairs-creep / --stairs-back-speed).
# On floors 0.6 m/s (was 0.4 until 2026-12-02, at the operator's request; --walk-speed), the SafetyGate's max_vx.
REAL_FOLLOWER = dict(walk_speed=0.6, stair_speed=0.45, stair_down_speed=0.2, max_wz=0.6, stall_s=6.0, stall_retries=0,
                     step_max_wz=0.12,      # turning on the steps (2026-12-01: 0.3 rad/s going down rolled it over)
                     stair_creep=0.3,       # ... and walk on while turning there (2026-12-02: standing, it never turned)
                     stair_back_max_err=2.0,  # ... further round (up to ~115 deg): back off while turning (2026-12-02:
                                              # facing the side of the second flight it stood 13 s, not turning)
                     landing_align=0.5,     # on the landing: face the next flight (at max_wz) before stepping on it
                     stair_exit=0.3,        # off the last step straight, 0.3 m on, before the floor route turns it
                     stair_straight=True,   # on the steps steer along the flight, not round the landing's corner
                     stall_recover=1)       # stuck on the stairs: once StopMove + BalanceStand and try again, then fault


# ============================================================================================ robot state
@dataclass
class RobotState:
    stamp: float                 # time.monotonic() when the sample arrived
    position: tuple              # odometry x, y, z (m)
    rpy: tuple                   # roll, pitch, yaw (rad)
    error_code: int | None = None  # Go2: the motion state machine's number, NOT a fault code (100 standing / walking,
                                   # 1001 lying (damped), 1002 locked standing, 2006 standing down); None: the source
                                   # has none (simulation, test stand-ins)
    mode: int = 0                  # 0 both standing and lying on the robot: not used
    body_height: float | None = None   # rt/sportmodestate.body_height (standing ~0.32 m, lying ~0.07 m)
    battery: int | None = None     # % from rt/lf/lowstate, when fresh
    gyro: tuple | None = None      # IMU angular rate x, y, z (rad/s, body frame); None: the source has none
    # what the Go2's own locomotion reports (rt/sportmodestate), to tell afterwards whether it was carrying out the
    # commands (2026-12-02: on the stairs it stood still under Move commands and the log could not say why)
    velocity: tuple | None = None  # body velocity estimate vx, vy, vz (m/s)
    yaw_speed: float | None = None
    gait_type: int | None = None
    foot_force: tuple | None = None    # the four feet (raw units)
    range_obstacle: tuple | None = None    # its own obstacle ranges (m), front / ... as the SDK gives them


# The motion states the robot may be given velocity commands in. Measured on the Go2 (mcf motion service):
# 2026-11-26: 100 while standing and while walking (also during Move turns); 1001 lying, 2006 standing down.
# 2026-11-27: StandUp -> 1002; BalanceStand -> 1091 (stays there until moved); during a 180 degree Move turn 1015
# and 1091; after StopMove 100. Other gaits (ClassicWalk / FreeWalk for stairs) may report other numbers: not
# measured, so not allowed until they are (--walk-states). Unknown numbers are never walkable.
WALK_STATES = frozenset({100, 1015, 1091})
MOTION_STATES = {100: "平衡站立/行走", 1015: "执行速度指令（转向中实测）", 1091: "平衡站立（BalanceStand 后、未移动）",
                 1001: "趴下（阻尼）", 1002: "锁定站立", 2006: "正在趴下"}


# ============================================================================================ safety
NO_STATE_CHECK = object()   # SafetyGate.arm() without a state: a simulation / test without a robot state source


@dataclass
class SafetyGate:
    allow_walk: bool = False            # process-level permission (--allow-walk)
    allow_stairs: bool = False          # --allow-stairs
    armed: bool = False                 # operator typed ARM
    max_vx: float = 0.6
    max_wz: float = 0.8
    stale_s: float = 0.5                # robot state older than this: stop
    max_tilt_flat: float = math.radians(30)     # 20 until 2026-11-30: re-arming on the stairs after a stop (the gate
                                                # then counts as "flat") tripped at 21 deg three times; at the
                                                # operator's request
    max_tilt_stairs: float = math.radians(50)   # on stairs and ramps (a 30 degree ramp pitches the body 30 degrees)
    stairs_grace_s: float = 3.0         # the stairs limit still applies this long after the last stairs command:
                                        # the pose may say "off the stairs" while the last steps are under the robot
    walk_states: frozenset = WALK_STATES   # error_code values the robot may walk in (see WALK_STATES)
    min_body_height: float = 0.25       # standing: ~0.32 m; lying: ~0.07 m
    min_body_height_stairs: float = 0.15  # climbing, the front legs a step higher: 0.21-0.23 m on the first steps
                                          # (2026-11-30, pitch -19 deg, stopped at 0.25); lying is still far below
    min_battery_arm: int = 15           # % below which ARM is refused
    min_battery_walk: int = 8           # % below which a walking robot is stopped
    reason: str = ""
    last_stairs: float = -math.inf
    tripped: str = ""                   # latched until the operator arms again

    def not_ready(self, state: RobotState | None, arming=False, stairs=False):
        """"" when the robot is in a state to walk, else why not (not a fault: lying down, standing up, low battery).
        stairs: on stairs, where the body sits lower over its feet"""
        if state is None:
            return "没有机器人状态"
        code, height = state.error_code, state.body_height
        low = self.min_body_height_stairs if stairs else self.min_body_height
        if (code is not None and code not in self.walk_states) or (height is not None and height < low):
            what = [] if code is None else [f"error_code={code}" + (f" {MOTION_STATES[code]}" if code in MOTION_STATES
                                                                     else "（未知编号）")]
            what += [] if height is None else [f"机身高 {height:.2f} m"]
            return f"机器人不在可行走状态（{'，'.join(what)}）"
        floor = self.min_battery_arm if arming else self.min_battery_walk
        if state.battery is not None and state.battery < floor:
            return (f"电量 {state.battery}%，低于 {floor}%，不能 ARM" if arming
                    else f"电量 {state.battery}%，低于 {floor}%：请让机器人趴下充电")
        return ""

    def arm(self, state=NO_STATE_CHECK, now=None):
        """state: the robot now (robot.read()); ARM is refused unless there is one, younger than stale_s at `now`
        (default time.monotonic(), the clock RobotState.stamp uses), standing in a walkable state with battery.
        None (no state yet) is refused. Only arm() without any argument skips the checks: simulations and tests
        that have no robot state source."""
        if not self.allow_walk:
            raise PermissionError("未以 --allow-walk 启动，不能 ARM")
        if state is not NO_STATE_CHECK:
            if state is None:
                raise PermissionError("没有机器人状态，不能 ARM")
            now = time.monotonic() if now is None else now
            if now - state.stamp > self.stale_s:
                raise PermissionError(f"机器人状态已 {now - state.stamp:.1f} 秒未更新，不能 ARM")
            why = self.not_ready(state, arming=True)
            if why:
                raise PermissionError(why)
        self.armed, self.tripped = True, ""

    def disarm(self, why=""):
        self.armed = False
        if why:
            self.tripped = why

    def filter(self, command: Command, state: RobotState | None, now: float):
        """-> (vx, vy, wz) that may be sent. Zero unless everything is in order; `reason` says why not."""
        idle = trip = ""                             # idle: not permitted to move; trip: a protection stop
        if not self.allow_walk:
            idle = "演练模式（未加 --allow-walk）"
        elif self.tripped:
            idle = f"已触发保护：{self.tripped}（需重新 ARM）"
        elif not self.armed:
            idle = "未 ARM"
        elif command.mode == "done":
            idle = command.message or "已到达"
        elif command.gait == "stairs" and not self.allow_stairs:
            idle = "未加 --allow-stairs，不上楼梯"
        elif command.mode == "fault":
            trip = command.message or "路线跟随故障"
        elif state is None or now - state.stamp > self.stale_s:
            trip = "机器人状态超时"
        else:
            if command.gait == "stairs" or command.mode == "stairs":     # stairs, or any connector (a ramp too)
                self.last_stairs = now
            on_stairs = now - self.last_stairs < self.stairs_grace_s
            trip = self.not_ready(state, stairs=on_stairs)  # lying down, standing up, unknown state, battery empty
        if not trip and not idle:
            tilt = max(abs(state.rpy[0]), abs(state.rpy[1]))
            limit = self.max_tilt_stairs if on_stairs else self.max_tilt_flat
            if tilt > limit:
                trip = f"机身倾斜 {math.degrees(tilt):.0f}° 超过 {math.degrees(limit):.0f}°"
        if trip:
            self.disarm(trip)                        # latches: no silent restart when the cause goes away
        self.reason = idle or trip
        if self.reason:
            return 0.0, 0.0, 0.0
        clip = lambda v, m: max(-m, min(m, float(v)))  # noqa: E731
        return clip(command.vx, self.max_vx), clip(command.vy, 0.3), clip(command.wz, self.max_wz)


# ============================================================================================ navigation loop
class Navigator:
    """One control step: robot state -> map pose -> follower -> safety gate -> obstacle guard -> robot. No threads,
    no SDK: the robot is anything with read() -> RobotState | None, move(vx, vy, wz), stop(), set_gait(name) and,
    optionally, scan(state) -> (3D points in the body frame of `state`, newest arrival time) | None (the lidar)."""

    def __init__(self, robot, building: Building, start, goal, gate: SafetyGate, clock=time.monotonic,
                 relocalize=True, scan_period=0.5, guard: ObstacleGuard | None | bool = True, search_radius=None,
                 body_height=0.30, resume_s=1.0, init_window=4.0, init_period=1.0, init_timeout=60.0, watchdog=None,
                 vision=None, vision_period=5.0, vision_agree_m=1.0, vision_agree_deg=25.0, vision_stop=False,
                 max_scan_rate=math.radians(45), max_photo_rate=math.radians(30), depth_guard=None,
                 detour=True, detour_after_s=2.5, detour_retry_s=1.0, local_map: LocalMap | dict | None = None,
                 sweep="detour", lidar_origin=LIDAR_ORIGIN, floor_matcher="2d", matcher3d=None, search_in_thread=None,
                 lost_after_s=5.0, lost_min_scans=6, lost_radius=5.0, **follower):
        """start: (floor id, [x, y] or None, yaw or None). Without a pose the robot finds itself on that floor with
        the lidar before it does anything; with a pose and search_radius it searches around that position.
        goal: (floor id, [x, y]), or None: only localize and track the pose until set_goal() (the web service).
        watchdog: a go2_watchdog.Heartbeat (or anything with problem(now) and beat(armed, moving)); while it
        reports a problem the gate is disarmed.
        vision: a go2_visual_loc.VisualAssist (the front camera against the site's visual map), or None. The lidar
        stays the pose; the camera (1) picks the right one when the lidar's start search finds several places that
        fit as well, and (2) every vision_period s checks the tracked pose: two answers in a row more than
        vision_agree_m / vision_agree_deg away are reported (and, with vision_stop, pause the navigation).
        depth_guard: an ObstacleGuard (go2_depth.camera_guard) for the D435i, used when the robot has
        depth_scan(state, window) -> (points in the body frame of `state`, newest frame time) | None. It is a second
        check next to the lidar guard: the worse of the two answers is obeyed; no fresh depth is "blind" (stop).
        detour: keep a local obstacle map (local_map, default LocalMap()) and, blocked for detour_after_s on a
        level floor segment, go around (go2_local_map.plan_detour); needs the lidar guard. local_map: a LocalMap or a
        dict of LocalMap keyword arguments. sweep: "detour" (default)
        checks turns on the spot against the swept body while on a detour, "always" on every turn, "off" never.
        lidar_origin: where the lidar's rays start in the levelled cloud frame (for clearing the local map).
        lost_after_s / lost_min_scans / lost_radius: on a floor, no scan match accepted for lost_after_s seconds
        while at least lost_min_scans were tried = the pose is lost (2026-11-30: the robot carried by hand, the
        page kept showing a pose 7 m off while every match was refused). Then: disarm, pause the route, search
        again within lost_radius of the last pose, after init_timeout the whole floor, and after that ask the
        operator. None for lost_after_s: never."""
        self.robot, self.building, self.gate, self.clock = robot, building, gate, clock
        self.watchdog = watchdog
        self.goal, self.start, self.search_radius = goal, start, search_radius
        self.follower_params = {**REAL_FOLLOWER, **follower}
        has_lidar = callable(getattr(robot, "scan", None))
        self.relocalize = relocalize and has_lidar
        self.guard = (ObstacleGuard(body_height=body_height) if guard is True else guard or None) if has_lidar else None
        self.depth_guard = depth_guard if callable(getattr(robot, "depth_scan", None)) else None
        # the start search uses the last init_window seconds of lidar: turn the robot on the spot to show it all
        self.body_height, self.resume_s, self.init_window = body_height, resume_s, init_window
        self.init_period, self.init_timeout, self.init_started, self.init_why = init_period, init_timeout, None, ""
        self.scan_period, self.last_scan, self.scan_stamp = scan_period, -math.inf, None
        known = start[1] is not None and start[2] is not None and search_radius is None
        self.localizer = Localizer(building, start[0], start[1] if known else None, start[2] if known else None)
        self.route = self.follower = None
        self.failed = ""
        self.located = False                # the map pose is known (given, or found with the lidar)
        self.paused = False                 # follower kept, robot held still, pose still tracked
        self.pose = None                    # the newest map pose
        self.gait = "walk"
        self.floor = start[0]
        self.moving = False
        self.recovering = False         # the follower is in mode "recover" (Navigator._recover)
        self.clear_since = -math.inf
        self.log = []
        self.notes = []                     # messages for the operator, taken by take_notes()
        self.vision, self.vision_period, self.vision_stop = vision, vision_period, vision_stop
        self.vision_agree = (vision_agree_m, math.radians(vision_agree_deg))
        self.vision_asked, self.vision_rivals, self.vision_disagree = -math.inf, None, 0
        self.vision_state = None            # the last answer of the camera, for the page
        # IMU angular rate limits (rad/s): no scan match / no camera picture while the body turns faster
        self.max_scan_rate, self.max_photo_rate = max_scan_rate, max_photo_rate
        self.turned_at = -math.inf          # last step the body turned faster than max_scan_rate
        # After a lidar dropout its first clouds are not used for scan matching (nor the stairs' height check) for
        # lidar_settle_s. 2026-12-02 (real Go2): going up, the steps knock the head's lidar, which stops for 4-10 s;
        # the first matches after it came back fit 47 % of their points, moved the pose 0.6 m and measured the ground
        # 0.35 m below the route three times running -- a protective stop
        self.lidar_settle_s, self.lidar_dropout_s = 1.5, 1.0
        self.lidar_out, self.lidar_back_at = False, -math.inf
        # the start search can take seconds (2D search over a floor): on its own thread, so that every control step
        # still reads the robot, holds it still and answers the gate / watchdog / page heartbeat (2026-11-27: office,
        # 1.5 m radius, ~3.6 s per search blocked the loop). The answer is applied with the odometry of its scan.
        # None: on a thread when the clock is real time (the robot); inline with a simulated clock (tests, replay,
        # simulation), where sim time would run ahead of the worker and results must be deterministic.
        if search_in_thread is None:
            search_in_thread = clock is time.monotonic
        self.search_in_thread, self.search_job = search_in_thread, None
        # floors: "2d" = wall slice vs wall grid; "3d" = whole levelled cloud vs the building's 3D map (scan3d) with
        # matcher3d (e.g. go2_map_registration.GicpMatcher; None: the numpy CloudMatcher). Gates are the same.
        self.floor_matcher = floor_matcher if floor_matcher == "3d" and getattr(building, "cloud", None) is not None \
            else "2d"
        if self.floor_matcher == "3d" and matcher3d is not None:
            self.localizer.cloud_matcher = matcher3d
        # local obstacle map and detours
        self.local = None
        if detour and self.guard is not None:
            self.local = local_map if isinstance(local_map, LocalMap) else LocalMap(**(local_map or {}))
        self.detour_after_s, self.detour_retry_s, self.sweep_mode = detour_after_s, detour_retry_s, sweep
        self.lidar_origin = lidar_origin
        self.views = []                     # this step's points for the local map (lidar, depth)
        self.answers = []                   # this step's answer of each guard (lidar, depth), before `worse`
        # on stairs the height follows the route (_stairs_height); what checks it is the 3D match: this many accepted
        # matches in a row that put the ground further than stairs_z_tol from the route stop the robot (the wrong
        # flight, or the pose a whole step or more off)
        self.stairs_z_tol, self.stairs_z_after = 0.35, 3
        self.stairs_z_bad, self.stairs_z_fault = 0, ""
        # On stairs, `stairs_loc_after` consecutive 3D matches refused for the size of their correction (the matcher
        # sees the robot elsewhere, the bounds say no): the pose is not to be trusted, so the robot stands still
        # (no step, no turn) until a match is accepted; after stairs_loc_hold_s of that, a fault (disarm).
        # 2026-12-01: 12 s on a pose ~1.1 m behind the robot, steering at the wrong centre line, then it rolled over.
        self.stairs_loc_after, self.stairs_loc_hold_s = 3, 15.0
        self.stairs_loc_bad, self.stairs_loc_since = 0, None
        self.turn_away_min = 0.05           # an obstacle at least this far off the corridor's centre line may be
                                            # turned away from on the spot (a door post); a centred one may not
        self.detour = None                  # the detour being followed (see _start_detour)
        self.blocked = ""                   # "路被堵：..." while no detour can be found
        self.blocked_since = None           # since when forward motion has been held by an obstacle
        self.detour_tried = -math.inf
        self.detours = 0
        self.lost_after_s, self.lost_min_scans, self.lost_radius = lost_after_s, lost_min_scans, lost_radius
        self.match_ok_at, self.match_tries = None, 0     # last accepted scan match; tries since then
        self.lost_stage = None                          # None, "near" (searching near the last pose), "floor"
        self.last_state = None                          # the robot state of the latest step (for the log)
        if known:
            self._found(start[0], start[1])
        elif not has_lidar:
            raise ValueError("没有激光雷达时必须给出起点位姿")

    @staticmethod
    def turning(state, limit):
        """the IMU says the body turns faster than `limit` rad/s (about any axis); False without a gyro"""
        g = getattr(state, "gyro", None)
        return g is not None and limit is not None and max(abs(v) for v in g) > limit

    def take_notes(self):
        notes, self.notes = self.notes, []
        return notes

    # ------------------------------------------------------------------------------------- the camera's part
    def _vision_start(self, state, now, out):
        """while the start is unknown: a camera reply may settle an ambiguous lidar search"""
        rep = self.vision.poll() if self.vision is not None else None
        if rep is None or rep.get("meta") != "start" or self.vision_rivals is None:
            return False
        rivals, self.vision_rivals = self.vision_rivals, None
        best = rep.get("best")
        self.vision_state = {"kind": "start", "ok": best is not None, "best": best, "margin": rep.get("margin"),
                             "inliers": [r.get("inliers", 0) for r in rep.get("results", [])],
                             "error": rep.get("error", ""), "ms": rep.get("total_ms")}
        if best is None:
            self.notes.append("相机未能分辨激光给出的几个候选位置" + (f"（{rep['error']}）" if rep.get("error") else ""))
            return False
        self.localizer.update(state.position, state.rpy[2])
        p = self.localizer.accept(rivals[best])
        self.pose = self.localizer.update(state.position, state.rpy[2])
        try:
            self._found(self.start[0], [p.x, p.y])
            out["reason"] = f"起点已确定（激光 + 相机）：{self.start[0]} ({p.x:.2f}, {p.y:.2f}) {math.degrees(p.yaw):.0f}°"
        except (ValueError, PermissionError) as exc:
            self.failed = f"起点已确定，但{exc}"
            out["reason"] = self.failed
        self.notes.append(out["reason"])
        out["init"] = {"ok": True, "x": p.x, "y": p.y, "yaw": p.yaw, "why": "", "by": "camera"}
        return True

    def _vision_ask_start(self, m, state):
        """an ambiguous lidar search: ask the camera which of its rivals it sees"""
        if self.vision is None or not m.rivals or self.vision.busy or self.vision_rivals is not None \
                or self.turning(state, self.max_photo_rate):
            return
        rivals = list(self.localizer.rivals)
        poses = [(p.x, p.y, p.yaw) for p in self.localizer.rival_poses(state.position, state.rpy[2])]
        if self.vision.ask("check", poses, "start", wait_s=2.0, held_s=15.0, agree_m=2.0, agree_deg=25.0,
                           attitude=tuple(state.rpy[:2])):
            self.vision_rivals = rivals

    def _vision_track(self, state, now, pose):
        """located: compare the camera's answer with the pose the lidar had when the picture was asked for"""
        if self.vision is None:
            return
        rep = self.vision.poll()
        if rep is not None and isinstance(rep.get("meta"), dict) and rep["meta"].get("kind") == "track":
            x0, y0, yaw0 = rep["meta"]["pose"]
            st = {"kind": "track", "ok": bool(rep.get("ok")), "inliers": rep.get("inliers", 0),
                  "error": rep.get("error", ""), "why": rep.get("why", ""), "ms": rep.get("total_ms"), "t": now}
            if rep.get("ok"):
                dist = math.hypot(rep["x"] - x0, rep["y"] - y0)
                turn = abs(wrap(rep["yaw"] - yaw0))
                agree = dist <= self.vision_agree[0] and turn <= self.vision_agree[1]
                st.update(x=rep["x"], y=rep["y"], yaw=rep["yaw"], dist=dist, turn_deg=math.degrees(turn), agree=agree)
                self.vision_disagree = 0 if agree else self.vision_disagree + 1
                if self.vision_disagree == 2:
                    msg = (f"相机与激光位姿不一致：相机 ({rep['x']:.2f}, {rep['y']:.2f}) {math.degrees(rep['yaw']):.0f}°，"
                           f"激光 ({x0:.2f}, {y0:.2f}) {math.degrees(yaw0):.0f}°，相差 {dist:.2f} m / {math.degrees(turn):.0f}°")
                    if self.vision_stop and self.follower is not None and not self.paused:
                        self.paused = True
                        msg += "，已暂停导航"
                    self.notes.append(msg)
            self.vision_state = st
        tilt = max(abs(state.rpy[0]), abs(state.rpy[1]))
        if now - self.vision_asked >= self.vision_period - 1.0:
            self.vision.warm()                          # a fresh picture is there when the question is asked
        if not self.vision.busy and now - self.vision_asked >= self.vision_period and tilt <= math.radians(10) \
                and self.on_floor() and not self.turning(state, self.max_photo_rate):
            if self.vision.ask("near", [(pose.x, pose.y, pose.yaw)], {"kind": "track", "pose": (pose.x, pose.y, pose.yaw)},
                               attitude=tuple(state.rpy[:2])):
                self.vision_asked = now

    def _found(self, floor, xy):
        self.located = True
        self.match_ok_at, self.match_tries, self.lost_stage = None, 0, None
        if self.goal is not None:
            self._plan(floor, xy)

    def _lost(self, match, now):
        """count this step's scan match; True when the pose has just been declared lost (see __init__)"""
        if self.lost_after_s is None:
            return False
        # a refused match that still settles where the pose already is (small shift and turn, tight fit) says the
        # pose is right: it was refused for its share of points on the walls, e.g. a box not in the map hiding them
        # (simulation: inliers 34-69 %, shift <= 6 cm, rms 3 cm, pose error < 8 cm). Matches of too few points say
        # nothing either way.
        here = match is not None and match.shift < 0.3 and match.turn < math.radians(5) and 0 < match.rms <= 0.08
        if self.match_ok_at is None or (match is not None and match.ok) or here:
            self.match_ok_at, self.match_tries = now, 0
            return False
        if match is not None and match.points >= 50:
            self.match_tries += 1
        if not self.on_floor() or now - self.match_ok_at < self.lost_after_s or self.match_tries < self.lost_min_scans:
            return False
        p = self.pose
        why = f"定位丢失：{now - self.match_ok_at:.0f} 秒内 {self.match_tries} 次激光配准都对不上地图"
        if self.gate.armed:
            self.gate.disarm(why)
        self._send(0.0, 0.0, 0.0)
        if self.follower is not None:
            self.paused = True                          # the route waits; go again (and ARM) once found
        self._end_detour()
        self.localizer.lose(self.floor)
        self.located, self.lost_stage = False, "near"
        self.start, self.search_radius = (self.floor, [p.x, p.y], p.yaw), self.lost_radius
        self.init_started, self.init_why, self.failed, self.vision_rivals = None, "", "", None
        self.notes.append(why + f"，在 ({p.x:.1f}, {p.y:.1f}) 附近 {self.lost_radius:.0f} m 内重新搜索")
        return True

    def here(self):
        """(floor, [x, y]) a route may start from; ValueError while there is none"""
        if not self.located:
            raise ValueError("起点还没有确定")
        if self.pose is None:
            raise ValueError("还没有收到机器人状态")
        if not self.on_floor():
            raise ValueError("机器人在楼梯上，到了楼层再设目的地")
        return self.floor, [self.pose.x, self.pose.y]

    def plan_from_here(self, goal, planner=None):
        """the route from the current pose to goal, without following it; ValueError / PermissionError if none.
        planner: callable(start, goal) -> route instead of self.building.plan (the web service's planning process)"""
        start = self.here()
        route = (planner or self.building.plan)(start, goal)
        if not self.gate.allow_stairs and len(route["floors"]) > 1:
            raise PermissionError("路线需要上下楼梯，但服务未以 --allow-stairs 启动")
        return route

    def set_goal(self, goal, route=None):
        """a new goal from the current pose: replaces the route; the robot is held (paused) until resume().
        route: plan_from_here(goal) made just before (the web service plans outside its lock: a plan takes ~1 s on
        the Orin NX, and a control step waiting that long trips the watchdog)"""
        route = route if route is not None else self.plan_from_here(goal)
        self.goal, self.route = goal, route
        self.follower = RouteFollower(route, self.building, **self.follower_params)
        self.paused = True
        self._end_detour()
        return route

    def clear_goal(self):
        self.goal = self.route = self.follower = None
        self.paused = False
        self._end_detour()

    def restore_gait(self):
        """the robot's walking settings back (Go2Robot.restore_gait: obstacle avoidance, ClassicWalk) on a way out
        of the route; the next stairs command switches them again. Never in a dry run (nothing is ever sent there),
        nothing for a robot without restore_gait. -> "" or what failed."""
        self.gait = "walk"
        restore = getattr(self.robot, "restore_gait", None)
        if not self.gate.allow_walk or not callable(restore):
            return ""
        try:
            return restore() or ""
        except Exception as exc:
            return f"恢复步态异常 {exc!r}"

    def resume(self, route=None):
        """walk on after a pause. On a floor: re-plan from where the robot is now (it may have been moved by hand),
        or take `route` (plan_from_here(goal) made just before); on stairs: carry on, with the stall timer restarted."""
        if self.follower is None:
            raise ValueError("没有目的地")
        if self.follower.finished or self.follower.fault or (self.on_floor() and self.follower.phase == "follow"):
            self.set_goal(self.goal, route)
        else:
            self.follower.stall_ref = None
        self.paused = False

    def on_floor(self):
        """standing on a floor (not on a connector)"""
        f = self.follower
        return f is None or f.finished or f.segments[f.seg]["type"] == "floor" or f.phase == "align"

    def _plan(self, floor, xy):
        self.route = self.building.plan((floor, list(xy)), self.goal)
        if not self.gate.allow_stairs and len(self.route["floors"]) > 1:
            raise PermissionError("路线需要上下楼梯，但未加 --allow-stairs")
        self.follower = RouteFollower(self.route, self.building, **self.follower_params)

    def _scan(self, state, now, max_age=0.5, window=1.0):
        """the lidar in the body frame of `state`, or None when there is none or it is older than max_age"""
        if not callable(getattr(self.robot, "scan", None)):
            return None
        scan = self.robot.scan(state, window)
        if scan is None or now - scan[1] > max_age:
            return None
        return scan

    def _localize_start(self, state, now):
        """before the start is known: search with the lidar, plan once found"""
        self.localizer.update(state.position, state.rpy[2])
        self.gate.filter(Command(), state, now)
        self._send(0.0, 0.0, 0.0)
        out = {"t": now, "mode": "localizing", "floor": self.start[0], "sent": [0.0, 0.0, 0.0],
               "reason": "正在用激光确定起点", "armed": self.gate.armed}
        if self.init_started is None:
            self.init_started = now
        if self.vision is not None:
            self.vision.warm()                          # the lidar search may ask the camera at any step
        if self._vision_start(state, now, out):
            return self._with_vision(out)
        if self.vision_rivals is not None:
            out["reason"] = f"激光有 {len(self.vision_rivals)} 处位置吻合，正在用相机分辨"
        if now - self.init_started > self.init_timeout and self.lost_stage == "near":
            self.lost_stage = "floor"                   # not near the last pose: the whole floor
            self.search_job = None                      # a near search still running is dropped (it only reads)
            self.start, self.search_radius = (self.start[0], None, None), None
            self.init_started, self.init_why, self.vision_rivals = now, "", None
            self.notes.append(f"附近 {self.lost_radius:.0f} m 内没有找到：改为在 {self.start[0]} 整层搜索")
            return self._with_vision(out)
        if now - self.init_started > self.init_timeout:
            self.failed = f"{self.init_timeout:.0f} 秒内未能确定起点：{self.init_why or '没有可用的激光数据'}"
            out["reason"] = self.failed
            return self._with_vision(out)
        if now - self.last_scan < self.init_period or max(abs(state.rpy[0]), abs(state.rpy[1])) > math.radians(10) \
                or self.turning(state, self.max_scan_rate):
            return self._with_vision(out)
        job = self.search_job
        if job is not None:
            if job["thread"].is_alive():
                return self._with_vision(out)           # still searching: this step only holds the robot still
            self.search_job = None
            m = self.localizer.apply_start(job["result"], job["odom"])
            return self._with_vision(self._start_answer(m, state, out))
        scan = self._scan(state, now, window=self.init_window)
        if scan is None or scan[1] == self.scan_stamp:
            return self._with_vision(out)
        self.last_scan, self.scan_stamp = now, scan[1]
        if self.vision is not None:
            self.vision.hold()                          # the picture of now, for asking about the search's rivals
        hint = self.start[1] if self.search_radius is not None else None
        points = horizontal_slice(scan[0], state.rpy[0], state.rpy[1], self.body_height)
        # the same lidar in 3D, for telling apart the places the 2D slice cannot (Localizer.verify3d)
        cloud = level(scan[0], state.rpy[0], state.rpy[1]) if self.localizer.can_match3d() else None
        if self.search_in_thread:
            if self.localizer.can_match(self.start[0]):
                self.localizer._matcher(self.start[0])  # built here, not on the worker (one owner of the cache)
            odom = (tuple(state.position), float(state.rpy[2]))
            job = {"odom": odom, "result": None}

            def work(job=job, points=points, hint=hint, radius=self.search_radius, cloud=cloud):
                try:
                    job["result"] = self.localizer.search_start(points, hint, radius, cloud, self.body_height)
                except Exception as exc:            # a failed search is an answer, never a dead loop
                    job["result"] = (Match(False, why=f"搜索出错：{exc!r}"), 0)
            job["thread"] = threading.Thread(target=work, name="start-search", daemon=True)
            self.search_job = job
            job["thread"].start()
            return self._with_vision(out)
        m = self.localizer.apply_start(self.localizer.search_start(points, hint, self.search_radius, cloud,
                                                                   self.body_height), self.localizer.odom)
        return self._with_vision(self._start_answer(m, state, out))

    def _start_answer(self, m, state, out):
        """what an answer of the start search means for the navigator"""
        self.init_why = m.why
        out["init"] = {"ok": m.ok, "x": m.x, "y": m.y, "yaw": m.yaw, "inliers": m.inliers, "rms": m.rms,
                       "points": m.points, "why": m.why}
        if self.localizer.stats.get("verify3d"):
            out["init"]["verify3d"] = self.localizer.stats["verify3d"]
        if not m.ok and m.rivals:
            out["init"]["rivals"] = [list(r) for r in m.rivals]
            self._vision_ask_start(m, state)
            if self.vision_rivals is not None:
                out["reason"] = f"激光有 {len(m.rivals)} 处位置吻合，正在用相机分辨"
        if m.ok:
            self.vision_rivals = None                    # the lidar settled it alone; a late camera reply is dropped
            try:
                self.pose = self.localizer.update(state.position, state.rpy[2])
                self._found(self.start[0], [m.x, m.y])
                out["reason"] = f"起点已确定：{self.start[0]} ({m.x:.2f}, {m.y:.2f}) {math.degrees(m.yaw):.0f}°"
            except (ValueError, PermissionError) as exc:
                self.failed = f"起点已确定，但{exc}"
                out["reason"] = self.failed
        return out

    def _with_vision(self, out):
        if self.vision is not None:
            out["vision"] = dict(self.vision_state or {}, **self.vision.status())
            out["vision"]["last"] = None                 # the navigator's own summary is enough for the page
        return out

    def step(self):
        """one control step; with a watchdog, checked before (a late answer disarms) and reported after"""
        if self.watchdog is not None:
            why = self.watchdog.problem(self.clock())
            if why and self.gate.armed:
                self.gate.disarm(why)
        out = self._step()
        if self.watchdog is not None:
            self.watchdog.beat(self.gate.armed, any(out.get("sent", ())))
        st = self.last_state
        if st is not None:
            # what the pose was made from, for reading a log afterwards (2026-11-30: a heading 12 degrees off after a
            # spin had to be re-recorded on the robot because the log had none of this)
            out["imu"] = [round(float(v), 4) for v in st.rpy]
            if getattr(st, "gyro", None) is not None:
                out["gyro"] = [round(float(v), 4) for v in st.gyro]
            out["odom"] = [round(float(v), 4) for v in st.position]
            # the Go2's motion state every step (2026-12-01: on the stairs it stood still for 33 s under Move commands,
            # and the log could not tell which state it was in); None where the source has none
            out["error_code"] = st.error_code
            if getattr(st, "velocity", None) is not None:
                out["go2"] = {"v": [round(float(v), 3) for v in st.velocity], "wz": round(float(st.yaw_speed or 0), 3),
                              "gait": st.gait_type, "feet": list(st.foot_force or ()),
                              "ranges": [round(float(v), 2) for v in st.range_obstacle or ()]}
        failed = getattr(self.robot, "move_failed", None)
        if failed:
            out["move_failed"] = failed
            out["move_last_failure"] = getattr(self.robot, "move_last_failure", "")
        if self.located and self.match_ok_at is not None:
            out["match_age_s"] = round(self.clock() - self.match_ok_at, 2)
        if callable(getattr(self.robot, "lidar_arrivals", None)):
            out["lidar_in"] = self.robot.lidar_arrivals()
        return out

    def _step(self):
        now = self.clock()
        state = self.last_state = self.robot.read()
        if state is None:
            self.gate.filter(Command(), None, now)
            self._send(0.0, 0.0, 0.0)
            return {"t": now, "mode": "waiting", "reason": "等待机器人状态", "sent": [0.0, 0.0, 0.0]}
        if not self.located:
            return self._localize_start(state, now)
        pose = self.localizer.update(state.position, state.rpy[2])
        match = self._relocalize(state, now)
        if match is not None and match.ok:
            pose = self.localizer.update(state.position, state.rpy[2])
        ground = self._stairs_height(pose.x, pose.y)
        if ground is not None:                  # on stairs: the route's height, not the odometry's
            self.localizer.follow_height(ground)
            pose = self.localizer.update(state.position, state.rpy[2])
        else:
            self.stairs_z_bad = self.stairs_loc_bad = 0
        if self.stairs_z_fault and self.gate.armed:
            self.gate.disarm(self.stairs_z_fault)
            self.notes.append("保护停机：" + self.stairs_z_fault)
        self.stairs_z_fault = ""
        self.pose = pose
        if self._lost(match, now):
            return self._localize_start(state, now)
        self._vision_track(state, now, pose)
        if self.follower is None or self.paused:
            return self._with_vision(self._hold(state, now, pose, match))
        command = self.follower.update(pose, now)
        self._recover(command)
        drift = None
        if command.floor and command.floor != self.floor:           # reached a new floor: its elevation is known
            drift = self.localizer.reached_floor(command.floor)
            self.floor = command.floor
        if command.gait != self.gait and self.gate.armed and command.mode not in ("done", "fault"):
            self.robot.set_gait(command.gait)                       # never in a dry run: it changes robot settings
            self.gait = command.gait
        sent = self.gate.filter(command, state, now)
        obstacle = self._obstacle(state, now, command)
        reason = self.gate.reason
        detour_here = self._local_update(state, now, pose, command, obstacle)
        held = False                        # forward motion wanted and held back by the guards
        turning_away = False                # a turn on the spot away from what stopped the robot: swept first
        if obstacle is not None:
            # hold still until the way has been clear for resume_s; never latches (a person walking past)
            if obstacle.state in ("stop", "blind"):
                self.clear_since = None
            elif self.clear_since is None:
                self.clear_since = now
            waiting = self.clear_since is None or now - self.clear_since < self.resume_s
            guard = self.guard or self.depth_guard
            sign = -1.0 if command.vx < 0 else 1.0      # backing: the guards looked behind; speeds by magnitude
            held = sign * command.vx > 0 and obstacle.state != "blind" and \
                (0.0 if waiting else guard.speed(obstacle, sign * command.vx)) <= 0.0
            vx = 0.0 if waiting and sign * command.vx > 0 else sign * guard.speed(obstacle, sign * sent[0])
            if sign * sent[0] > 0 and sign * vx < sign * sent[0]:
                reason = obstacle.message or "前方障碍，等待"
                # in front of an edge the robot may still turn on the spot (the route may turn away from it);
                # in front of an obstacle (a person) it stands still, unless it is turning onto a detour or
                # turning away from it: a door post that a corner-cutting approach points the robot at
                # (2026-11-30, F1 door at (-5.75, 15.4): stuck 20 s facing the post while the route turned away)
                # (the swept area is checked below)
                turning_away = obstacle.kind == "obstacle" and self.detour is None and sign > 0 \
                    and self._turns_away(sent[2])
                turn = sent[2] if obstacle.kind in ("drop", "hole") or self.detour is not None or turning_away \
                    else 0.0
                sent = (vx, sent[1], sent[2]) if sign * vx > 0 else (0.0, 0.0, turn)
            if obstacle.state == "blind" and any(sent):
                # the guards cannot see: nothing at all, not even a turn on the spot (or a step sideways / back)
                sent = (0.0, 0.0, 0.0)
                reason = obstacle.message or "看不见前方，停止"
        if self.stairs_loc_bad >= self.stairs_loc_after and any(sent):
            sent = (0.0, 0.0, 0.0)
            if self.stairs_loc_since is None:
                self.stairs_loc_since = now
                self.notes.append("楼梯上定位不可信（激光连续要求大幅修正）：原地等待")
            reason = "楼梯上定位不可信，等待激光匹配"
            if now - self.stairs_loc_since > self.stairs_loc_hold_s and self.gate.armed:
                why = f"楼梯上定位 {self.stairs_loc_hold_s:.0f} 秒未恢复"
                self.gate.disarm(why)
                self.notes.append("保护停机：" + why)
        elif self.stairs_loc_bad < self.stairs_loc_after:
            self.stairs_loc_since = None
        swept = ""
        # in front of an obstacle or an edge a turn on the spot is always checked against the swept body
        stopped = obstacle is not None and obstacle.state == "stop"
        if (self._sweep_on() or stopped or turning_away) and (sent[1] or sent[2]) and abs(sent[0]) < 0.1:
            riser = self._stairs_zone()
            swept = sweep_hazard(self.views, None if riser else self.local, (pose.x, pose.y, pose.yaw), sent[1],
                                 sent[2], now, min_height=None if riser is None else 0.10 + 2 * riser)
            if swept:
                sent = (sent[0], 0.0, 0.0)
                reason = swept
        if detour_here:
            self._detour_step(now, pose, held or bool(swept))
        if command.vx * sent[0] <= 0 and command.vx != 0 and self.follower is not None:
            self.follower.hold()             # held back, not stalled: no stall fault for this
        self._send(*sent)
        out = {"t": now, "mode": command.mode, "floor": command.floor, "segment": command.segment,
               "progress": command.progress, "pose": [pose.x, pose.y, pose.z, pose.yaw], "z_error": command.z_error,
               "wanted": [command.vx, command.vy, command.wz], "sent": list(sent), "reason": reason,
               "message": command.message, "armed": self.gate.armed}
        if obstacle is not None and obstacle.state != "clear":
            out["obstacle"] = {"state": obstacle.state, "kind": obstacle.kind, "distance": obstacle.distance,
                               "points": obstacle.points, "source": obstacle.source}
        if held or (obstacle is not None and obstacle.state == "blind" and command.vx != 0):
            out["held"] = True              # forward motion wanted, held back by an obstacle (spoken: go2_voice)
        if swept:
            out["sweep"] = swept
        self._detour_out(out, now)
        if drift is not None:
            out["z_drift_removed"] = drift
        self._match_out(out, match)
        return self._with_vision(out)

    @staticmethod
    def _match_out(out, match):
        if match is not None:
            out["scan"] = {"ok": match.ok, "shift": match.shift, "turn": match.turn, "rms": match.rms,
                           "inliers": match.inliers, "points": match.points, "why": match.why}

    def _hold(self, state, now, pose, match):
        """no goal, or paused: track the pose, send nothing (one StopMove if it was moving). The gate still checks
        the robot (a fall while paused and armed latches as usual)."""
        self.gate.filter(Command(), state, now)
        self._send(0.0, 0.0, 0.0)
        self._local_hold(state, now, pose)
        idle = "已暂停" if self.follower is not None else "没有目的地"
        out = {"t": now, "mode": "paused" if self.follower is not None else "idle", "floor": self.floor,
               "pose": [pose.x, pose.y, pose.z, pose.yaw], "sent": [0.0, 0.0, 0.0], "wanted": [0.0, 0.0, 0.0],
               "progress": self.follower._command(pose).progress if self.follower else 0.0,
               "reason": self.gate.reason if self.gate.tripped else idle, "message": "", "armed": self.gate.armed}
        self._detour_out(out, now)
        self._match_out(out, match)
        return out

    def _obstacle(self, state, now, command):
        """what the guards see ahead on the current segment (the worse of lidar and depth camera); None without one.
        Backing (vx < 0: down the stairs facing up them): the lidar guard looks behind, on the cloud turned half
        round; the depth camera looks the other way and is left out (not "blind": it cannot see where the robot goes)."""
        if (self.guard is None and self.depth_guard is None) or self.follower is None \
                or command.mode in ("done", "fault"):
            return None
        grade, riser, curvature = self._ahead(command)
        arc = self.detour is not None                   # on a detour: look along the turn as well
        found = None
        self.views, self.answers = [], []
        if self.guard is not None:
            scan = self._scan(state, now, max_age=math.inf, window=0.5)
            pts = None if scan is None else level(scan[0], state.rpy[0], state.rpy[1])
            backing = command.vx < 0
            seen_pts = pts if pts is None or not backing else pts * np.array([-1.0, -1.0, 1.0])
            found = tagged(self.guard.check(None) if scan is None else self.guard.check(
                seen_pts, now - scan[1], grade, riser, curvature, arc=arc), "lidar")
            self.answers.append(found)
            if scan is not None and now - scan[1] <= self.guard.stale_s:
                self.views.append(View(pts, self.guard, self.lidar_origin, self.guard.drop_check))
        if self.depth_guard is not None and command.vx >= 0:
            # on and next to stairs the newest frame only: remembered step faces end up in front of the climber
            depth = self.robot.depth_scan(state) if grade == 0.0 else self.robot.depth_scan(state, memory=False)
            pts = None if depth is None else level(depth[0], state.rpy[0], state.rpy[1])
            seen = self.depth_guard.check(None) if depth is None else self.depth_guard.check(
                pts, now - depth[1], grade, riser, curvature, arc=arc)
            self.answers.append(tagged(seen, "depth"))
            found = worse(found, self.answers[-1])
            if depth is not None and now - depth[1] <= self.depth_guard.stale_s:
                # marks only (its rays are not cast: the camera's pose is not known here); its drops only if its
                # guard reports drops (off by default: floor reflections)
                self.views.append(View(pts, self.depth_guard, None, self.depth_guard.drop_check))
        return found

    def _turns_away(self, wz):
        """True when a turn at wz moves the corridor off everything the guards see in it: every obstacle is clearly
        on the side the robot turns away from (a centred one, e.g. a person in front, is not: stand still)"""
        if abs(wz) < 1e-3 or not self.answers:
            return False
        for o in self.answers:
            if o is None or o.state == "clear" or o.kind in ("drop", "hole"):
                continue
            if o.kind != "obstacle" or o.lateral * wz >= 0 or abs(o.lateral) < self.turn_away_min:
                return False
        return True

    # ------------------------------------------------------------------------------------- local map and detours
    def _stairs_zone(self, near=1.0):
        """the riser height (m) of the stairs the robot is on, or within `near` m of along the route (before or
        after them); None elsewhere (a ramp: its riser, 0)"""
        f = self.follower
        if f is None or f.finished or f.fault or self.building is None:
            return None
        seg = f.segments[f.seg]
        if seg["type"] != "connector":
            path = f.paths[f.seg]
            steps = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
            done, left = float(steps[: f.idx].sum()), float(steps[f.idx:].sum())
            if f.seg > 0 and f.segments[f.seg - 1]["type"] == "connector" and done < near:
                seg = f.segments[f.seg - 1]
            elif f.seg + 1 < len(f.segments) and f.segments[f.seg + 1]["type"] == "connector" and left < near:
                seg = f.segments[f.seg + 1]
            else:
                return None
        return float(self.building.connectors[seg["connector"]].riser or 0.0)

    def _sweep_on(self):
        return self.sweep_mode == "always" or (self.sweep_mode == "detour" and self.detour is not None)

    def _local_update(self, state, now, pose, command, obstacle):
        """feed the local map with this step's points; -> True where a detour may be planned (a level floor
        segment, not near stairs or a ramp)"""
        f = self.follower
        if self.local is None or f is None or f.finished or f.fault:
            return False
        seg = f.segments[f.seg]
        if seg["type"] != "floor" or command.mode != "walk":
            if seg["type"] != "floor":
                self.local.reset()                      # stairs: the next floor starts a new map
                self._end_detour()
            return False
        floor = self.building.floors[seg["floor"]]
        self.local.anchor(seg["floor"], floor.origin, pose.x, pose.y)
        if obstacle is not None and obstacle.kind == "hole" and obstacle.source == "lidar":
            self.local.mark_hole((pose.x, pose.y, pose.yaw), obstacle.distance, self.guard.half_width,
                                 self.guard.hole_bin, now)
        self.local.update(self.views, (pose.x, pose.y, pose.yaw), now)
        grade, riser, _ = self._ahead(command)
        return grade == 0.0 and riser == 0.0

    def _local_hold(self, state, now, pose):
        """paused or idle on a floor: keep the local map current for the page"""
        if self.local is None or not self.on_floor() or self.floor not in self.building.floors \
                or not self.local.due(now):
            return
        scan = self._scan(state, now, window=0.5)
        self.views = [] if scan is None else [View(level(scan[0], state.rpy[0], state.rpy[1]), self.guard,
                                                   self.lidar_origin, self.guard.drop_check)]
        floor = self.building.floors[self.floor]
        self.local.anchor(self.floor, floor.origin, pose.x, pose.y)
        self.local.update(self.views, (pose.x, pose.y, pose.yaw), now)

    def _along(self):
        f = self.follower
        cum = self.detour["cum"]
        return float(cum[min(f.idx, len(cum) - 1)])

    def _detour_step(self, now, pose, held):
        """blocked long enough: plan a detour (or report the way blocked); on a detour: notice the rejoin, and
        re-plan at once when the local map shows the detour's way ahead blocked"""
        f = self.follower
        if self.detour is not None and (f.seg != self.detour["seg"] or self._along() >= self.detour["length"] - 0.05):
            self.notes.append("绕行完成，已回到原路线")
            self._end_detour()
        if held:
            if self.blocked_since is None:
                self.blocked_since = now
        else:
            self.blocked_since = None
            self.blocked = ""
        due = self.blocked_since is not None and now - self.blocked_since >= self.detour_after_s
        invalid = False
        if self.detour is not None and not due and self.local.last_update == now:
            ahead = f.paths[f.seg][f.idx:]
            cum = self.detour["cum"][f.idx:]
            ahead = ahead[cum <= self.detour["length"] + 0.5, :2]
            floor = self.building.floors[f.segments[f.seg]["floor"]]
            invalid = len(ahead) > 1 and not self.local.path_clear(floor, np.vstack([[pose.x, pose.y], ahead]), now,
                                                                   skip_near=0.3)
        if (due or invalid) and now - self.detour_tried >= self.detour_retry_s:
            self.detour_tried = now
            self._try_detour(now, pose, "绕行路线被占，重新规划" if invalid and not due else "")

    def _try_detour(self, now, pose, why=""):
        f = self.follower
        seg = f.seg
        if self.detour is not None:                     # plan against the original route, not the detour
            base, lo, hi = self.detour["base"], self.detour["base_idx"], self.detour["base_rejoin"]
            near = np.linalg.norm(base[lo:hi + 1, :2] - [pose.x, pose.y], axis=1)
            idx = lo + int(near.argmin())
        else:
            base, idx = f.paths[seg], f.idx
        floor = self.building.floors[f.segments[seg]["floor"]]
        plan = plan_detour(self.local, floor, base, idx, (pose.x, pose.y, pose.yaw), now)
        if isinstance(plan, str):
            msg = "路被堵：" + plan
            if msg != self.blocked:
                self.notes.append(msg)
            self.blocked = msg
            return False
        segments = list(f.segments)
        segments[seg] = dict(segments[seg], path=plan.points,
                             distance_m=float(np.linalg.norm(np.diff(np.asarray(plan.points)[:, :2], axis=0), axis=1).sum()))
        follower = RouteFollower(dict(f.route, segments=segments), self.building, **self.follower_params)
        follower.seg, follower.idx, follower.floor, follower.phase = seg, 0, f.floor, "follow"
        path = follower.paths[seg]
        cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
        self.follower = follower
        self.detour = {"seg": seg, "path": [p[:2] for p in plan.points[:plan.rejoin + 1]], "length": plan.length,
                       "cum": cum, "base": base, "base_idx": int(idx), "base_rejoin": int(plan.base_index),
                       "since": now, "skipped": plan.skipped}
        self.detours += 1
        self.blocked, self.blocked_since = "", None
        self.notes.append((why + "：" if why else "") + f"局部绕行 {plan.length:.1f} m，"
                          f"在原路线前方 {plan.skipped:.1f} m 处并回")
        return True

    def _end_detour(self):
        self.detour = None
        self.blocked, self.blocked_since = "", None

    def _detour_out(self, out, now):
        if self.detour is not None:
            out["detour"] = {"path": [[round(float(x), 3), round(float(y), 3)] for x, y in self.detour["path"]],
                             "length": round(self.detour["length"], 2), "since": self.detour["since"],
                             "floor": self.follower.segments[self.detour["seg"]]["floor"] if self.follower else None}
        if self.blocked:
            out["blocked"] = self.blocked
            if not self.paused and not self.gate.reason:
                out["reason"] = self.blocked

    def local_view(self, now=None):
        """the local map for the page (hazard and margin cells), or None"""
        if self.local is None or not self.local.ready:
            return None
        return self.local.view(self.clock() if now is None else now)

    def _ahead(self, command):
        """(grade, riser, curvature) of the ground the robot is about to walk on"""
        f = self.follower
        seg = f.segments[f.seg]
        if seg["type"] != "connector":
            path = f.paths[f.seg]
            done = float(np.linalg.norm(np.diff(path[: f.idx + 1, :2], axis=0), axis=1).sum()) if f.idx else 0.0
            left = float(np.linalg.norm(np.diff(path[f.idx:, :2], axis=0), axis=1).sum())
            if f.seg > 0 and f.segments[f.seg - 1]["type"] == "connector" and done < 1.0:
                # just off the stairs or ramp: the pose says "floor" while the last of the slope is still underfoot
                seg = f.segments[f.seg - 1]
            elif f.seg + 1 < len(f.segments) and left < (self.guard or self.depth_guard).slow_distance + 0.5:
                # near the end of a floor segment the stairs or ramp of the next one are already in view
                seg = f.segments[f.seg + 1]
        grade = riser = 0.0
        if seg["type"] == "connector":
            c = self.building.connectors[seg["connector"]]
            grade = math.tan(math.radians(c.max_slope_deg)) * (1 if seg["direction"] == "up" else -1)
            riser = c.riser
        # (backing: in the cloud turned half round, which the guard then looks at, the robot goes forward at -vx)
        curvature = command.wz / abs(command.vx) if abs(command.vx) > 0.05 else 0.0
        return grade, riser, curvature

    def _watch_lidar(self, now):
        """note when the lidar comes back from a dropout (no cloud for lidar_dropout_s)"""
        if not callable(getattr(self.robot, "lidar_arrivals", None)):
            return
        age = self.robot.lidar_arrivals().get("age_s")
        if age is None:
            return
        if age > self.lidar_dropout_s:
            self.lidar_out = max(self.lidar_out or 0.0, float(age))
        elif self.lidar_out:
            self.notes.append(f"雷达中断 {self.lidar_out:.0f} 秒后恢复：{self.lidar_settle_s:.1f} 秒内的点云不用于定位")
            self.lidar_out, self.lidar_back_at = False, now
            self.stairs_z_bad = 0           # a run of wrong heights does not go on across a dropout

    def _relocalize(self, state, now):
        """a scan match; None if not attempted. Standing level on a floor that has a wall grid: the 2D match of a
        horizontal slice. Elsewhere (stairs, landings, a floor without walls), when the building has a 3D point
        map: the whole levelled cloud against it."""
        self._watch_lidar(now)
        if not self.relocalize or now - self.last_scan < self.scan_period:
            return None
        if now - self.lidar_back_at < self.lidar_settle_s:
            return None                     # the lidar has just come back: its first clouds are not to be trusted
        if self.turning(state, self.max_scan_rate):
            self.turned_at = now
            return None                     # the clouds of the last second smear while the body spins
        f = self.follower
        floor = self.floor if f is None or f.finished or f.segments[f.seg]["type"] == "floor" else None
        tilt = max(abs(state.rpy[0]), abs(state.rpy[1]))
        flat = self.localizer.can_match(floor) and tilt <= math.radians(10)
        # and until the matched window holds no cloud from the spin: right after a fast turn the drift bound is at
        # its widest, and a smeared cloud then moved the heading ~12 degrees (2026-11-30)
        if now - self.turned_at < (1.0 if flat else 0.3) + 0.2:
            return None
        if not flat and not (self.localizer.can_match3d() and tilt <= math.radians(45)):
            return None
        # on stairs the odometry drifts fastest: fewer clouds, so that their drift does not smear the cloud
        scan = self._scan(state, now, window=1.0 if flat else 0.3)
        if scan is None or scan[1] == self.scan_stamp:
            return None                                             # no new cloud since the last match
        self.last_scan, self.scan_stamp = now, scan[1]
        if flat and self.floor_matcher != "3d":
            m = self.localizer.scan(horizontal_slice(scan[0], state.rpy[0], state.rpy[1], self.body_height), floor)
        else:
            on_stairs = f is not None and not f.finished and f.segments[f.seg]["type"] == "connector"
            m = self.localizer.scan3d(level(scan[0], state.rpy[0], state.rpy[1]), self.body_height, free_z=on_stairs)
            if on_stairs and m.ok:
                self._check_stairs_height(m)
            if on_stairs:
                self.stairs_loc_bad = 0 if m.ok else self.stairs_loc_bad + ("修正量" in (m.why or ""))
        if getattr(m, "recovered", False):
            self.notes.append(f"激光连续多次一致，重新对准：修正 {m.shift:.2f} m、{math.degrees(m.turn):.0f}°")
        return m

    def _stairs_height(self, x, y):
        """the route's ground height at (x, y) while the follower is on a connector (stairs, ramp), else None: the
        nearest point of the segment ahead of the follower's progress (as the follower itself looks for it)"""
        f = self.follower
        if f is None or f.finished or f.fault or f.segments[f.seg]["type"] != "connector":
            return None
        window = f.paths[f.seg][f.idx: f.idx + 30]
        i = int(np.linalg.norm(window[:, :2] - np.array([x, y]), axis=1).argmin())
        return float(window[i, 2])

    def _check_stairs_height(self, m):
        """an accepted 3D match on the stairs: does the ground it measures agree with the route there?"""
        route = self._stairs_height(m.x, m.y)
        if route is None:
            return
        diff = (m.z - self.body_height) - route
        self.stairs_z_bad = self.stairs_z_bad + 1 if abs(diff) > self.stairs_z_tol else 0
        if self.stairs_z_bad >= self.stairs_z_after:
            self.stairs_z_fault = (f"楼梯上激光测得的高度与路线不符（连续 {self.stairs_z_bad} 次，差 {diff:+.2f} m）")
            self.stairs_z_bad = 0

    def _recover(self, command):
        """the follower stalled and asks for a re-stand (mode "recover"): once on entering it, when armed, StopMove +
        BalanceStand on the robot (Go2Robot.recover); the gate then sends nothing until the follower goes on"""
        entering = command.mode == "recover" and not self.recovering
        self.recovering = command.mode == "recover"
        if not entering or not self.gate.armed or not callable(getattr(self.robot, "recover", None)):
            return
        why = self.robot.recover()
        self.moving = False                                    # it was just stopped
        self.notes.append("楼梯上卡住：已重新站稳（StopMove + BalanceStand），再试一次" if not why
                          else f"楼梯上卡住：重新站稳失败（{why}），再试一次")

    def _send(self, vx, vy, wz):
        if vx or vy or wz:
            self.robot.move(vx, vy, wz)
            self.moving = True
        elif self.moving:                                          # one StopMove when going from moving to still
            self.robot.stop()
            self.moving = False

    def finished(self):
        if self.failed:
            return True
        return self.follower is not None and (self.follower.finished or bool(self.follower.fault))


# ============================================================================================ Go2 over SDK2
class Go2Robot:
    """The real robot. Importing this module does not need the SDK; creating a Go2Robot does."""

    # --cloud-frame lidar only (NOT the default; do not use it for navigation). go2.urdf's radar_joint, xyz
    # (0.28945, 0, -0.046825) rpy (0, 2.8782, 0), is wrong for the points of rt/utlidar/cloud: measured on the robot
    # (2026-11-26) the ground comes out tilted 26 degrees and 0.53 m below the body. Its frame is turned about 90
    # degrees about the sensor axis against the URDF's. LIDAR_ROT is an estimate from aligning rt/utlidar/cloud to
    # rt/utlidar/cloud_base (Unitree's own body-frame copy of the same scans): it levels a standing frame to within
    # 3.4 degrees, but cloud_base is not an exact rigid copy (2.4 cm median misfit) and the translation is poorly
    # determined (the ground still comes out ~0.1 m too low). Use rt/utlidar/cloud_base with --cloud-frame body.
    LIDAR_XYZ = (0.28945, 0.0, -0.046825)
    LIDAR_ROT = ((0.04987, -0.97296, 0.22554), (-0.98969, -0.0785, -0.1198), (0.13426, -0.21724, -0.96684))
    STOP_TIMEOUT_S = 0.3        # StopMove's reply timeout (its own client)
    STOP_BUDGET_S = 1.0         # stop() gives up retrying StopMove after this (it runs under the service lock)

    def __init__(self, iface, state_topic="rt/sportmodestate", stairs_gait="default",
                 cloud_topic="rt/utlidar/cloud_base", cloud_frame="body", recorder=None, buffer: CloudBuffer | None = None, battery_topic="rt/lf/lowstate",
                 depth=None, builtin_avoid="stairs"):
        """depth: a go2_depth.DepthObstacles (fed by a DepthFeed) or None; it gets the odometry from here.
        builtin_avoid: Unitree's own obstacle avoidance. "stairs": off on the stairs only, back as it was after them;
        "off": off for good (builtin_avoid_off() at start, never switched on again: our lidar and depth guards stop
        the robot instead). Nothing is changed here: a dry run must not touch the robot's settings."""
        sdk = ROOT / "third_party/unitree_sdk2_python"
        if sdk.is_dir():
            sys.path.insert(0, str(sdk))
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.go2.obstacles_avoid.obstacles_avoid_client import ObstaclesAvoidClient
        from unitree_sdk2py.go2.sport.sport_client import SportClient
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

        ChannelFactoryInitialize(0, iface)
        self.lock = threading.Lock()
        self.state = None
        self.recorder = recorder
        self.buffer = buffer or CloudBuffer()
        self.depth = depth
        self.lidar_rot = np.array(self.LIDAR_ROT)
        # everything the callbacks use must exist before the first subscription: they start at once
        self.odom_added, self.odom_period = -math.inf, 0.01     # odometry into the cloud buffers at most 100 Hz
        self.sub = ChannelSubscriber(state_topic, SportModeState_)
        self.sub.Init(self._on_state, 10)
        self.sport = SportClient()
        self.sport.SetTimeout(3.0)
        self.sport.Init()
        # StopMove waits for a reply: a client of its own with a short timeout, so that stop() stays bounded
        self.stopper = SportClient()
        self.stopper.SetTimeout(self.STOP_TIMEOUT_S)
        self.stopper.Init()
        self.avoid = ObstaclesAvoidClient()
        self.avoid.SetTimeout(3.0)
        self.avoid.Init()
        self.stairs_gait = stairs_gait
        self.builtin_avoid = builtin_avoid
        self.avoid_was_on = None
        self.stairs_engaged = False                     # set_gait("stairs") touched the robot's settings
        self.stop_failure = self.gait_failure = ""      # the last failed stop() / gait change, for the page
        self.cloud_frame = cloud_frame
        self.cloud_times = deque(maxlen=200)            # arrival times of the last clouds (frame rate)
        self.cloud_last = None                          # (arrival, points in it) of the newest cloud
        if cloud_topic:
            from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_

            self.cloud_sub = ChannelSubscriber(cloud_topic, PointCloud2_)
            self.cloud_sub.Init(self._on_cloud, 2)
        self.battery = None
        if battery_topic:       # rt/lf/lowstate: 20 Hz on the robot (rt/lowstate is 500 Hz: too much for Python)
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_

            self.battery_sub = ChannelSubscriber(battery_topic, LowState_)
            self.battery_sub.Init(self._on_lowstate, 1)

    def _on_lowstate(self, msg):
        self.battery = {"stamp": time.monotonic(), "soc": int(msg.bms_state.soc), "voltage": float(msg.power_v),
                        "current_ma": int(msg.bms_state.current)}

    def power(self):
        """{'stamp', 'soc' (%), 'voltage', 'current_ma'} or None"""
        return self.battery

    def lidar_arrivals(self):
        """what reaches us from the lidar, before any use: {"age_s" of the newest cloud, its "points", clouds
        "placed" / "dropped" (no odometry at its time) so far}. For the log: when the guard says "雷达数据中断" this
        tells whether nothing came (2026-11-30: 8.5 s on the first steps, pitched -27 deg), clouds came empty, or
        they came and could not be placed."""
        with self.lock:
            last = self.cloud_last
            stats = self.buffer.stats
            return {"age_s": None if last is None else round(time.monotonic() - last[0], 2),
                    "points": None if last is None else last[1],
                    "placed": int(stats.get("clouds", 0)), "dropped": int(stats.get("dropped", 0))}

    def lidar_rate(self, window=2.0):
        """lidar clouds per second over the last `window` seconds (0.0 when none arrive)"""
        now = time.monotonic()
        with self.lock:
            return sum(1 for t in self.cloud_times if now - t <= window) / window

    @staticmethod
    def _seconds(stamp):
        t = float(stamp.sec) + float(stamp.nanosec) * 1e-9
        return t if t > 0 else None

    def _on_state(self, msg):
        now = time.monotonic()
        s = RobotState(now, tuple(msg.position), tuple(msg.imu_state.rpy), int(msg.error_code), int(msg.mode),
                       float(msg.body_height), gyro=tuple(float(v) for v in msg.imu_state.gyroscope),
                       velocity=tuple(float(v) for v in msg.velocity), yaw_speed=float(msg.yaw_speed),
                       gait_type=int(msg.gait_type), foot_force=tuple(int(v) for v in msg.foot_force),
                       range_obstacle=tuple(float(v) for v in msg.range_obstacle))
        robot_t = self._seconds(msg.stamp)
        # the state arrives at ~350 Hz; the cloud buffers interpolate between odometry samples, 100 Hz is plenty
        # (each sample costs every later lookup a list of the buffer's times: CPU, measured 2026-11-27)
        keep = now - self.odom_added >= self.odom_period
        with self.lock:
            self.state = s
            if keep:
                self.buffer.add_odometry(robot_t, now, s.position, s.rpy)
        if keep:
            self.odom_added = now
            if self.depth is not None:
                self.depth.add_odometry(robot_t, now, s.position, s.rpy)
        if self.recorder:
            self.recorder.state(robot_t, now, s.position, s.rpy, s.error_code, s.mode, body_height=s.body_height,
                                gyro=s.gyro)

    def _on_cloud(self, msg):
        """cloud_frame says what the publisher uses: 'body' (rt/utlidar/cloud_base, base_link; the default and the
        only one checked on the robot), 'odom' (rt/utlidar/cloud_deskewed; whether its odom frame is the one of
        rt/sportmodestate is not checked), or 'lidar' (rt/utlidar/cloud, converted with the approximate LIDAR_ROT:
        do not use)"""
        now = time.monotonic()
        offsets = {f.name: f.offset for f in msg.fields}
        if not {"x", "y", "z"} <= set(offsets) or msg.point_step == 0:
            return
        raw = np.frombuffer(bytes(msg.data), np.uint8).reshape(-1, msg.point_step)
        pts = np.stack([raw[:, offsets[k]:offsets[k] + 4].copy().view("<f4")[:, 0] for k in "xyz"], axis=1)
        pts = pts[np.isfinite(pts).all(axis=1)].astype(float)
        frame = "odom" if self.cloud_frame == "odom" else "body"
        if self.cloud_frame == "lidar":
            pts = pts @ self.lidar_rot.T + self.LIDAR_XYZ
        robot_t = self._seconds(msg.header.stamp)
        with self.lock:
            self.buffer.add_cloud(robot_t, now, pts, frame=frame)
            self.cloud_times.append(now)
            self.cloud_last = (now, len(pts))
        if self.recorder:
            self.recorder.cloud(robot_t, now, pts, frame)

    def scan(self, state=None, window=1.0):
        """the last `window` seconds of lidar in the body frame of `state` (default: the newest state)"""
        with self.lock:
            state = state or self.state
            return None if state is None else self.buffer.points(state.position, state.rpy, window)

    def depth_scan(self, state=None, window=None, memory=True):
        """the depth camera's recent points in the body frame of `state`, or None (no camera configured / no frame).
        memory=False: the newest frame only (on stairs)"""
        if self.depth is None:
            return None
        state = state or self.state
        return None if state is None else self.depth.points(state.position, state.rpy, window, memory=memory)

    def read(self):
        """the newest state, with the battery if a fresh one (< 2 s) arrived"""
        with self.lock:
            s, b = self.state, self.battery
        if s is not None and b is not None and time.monotonic() - b["stamp"] < 2.0:
            s = replace(s, battery=b["soc"])
        return s

    def move(self, vx, vy, wz):
        """no-reply call: valid only while it keeps being sent. Its code only says whether the request went out on
        DDS (0) or not; it is counted (move_sent / move_failed / move_last_failure), the robot's own reply to it is
        what rt/sportmodestate reports (RobotState.velocity, gait_type)"""
        try:
            code = self.sport.Move(vx, vy, wz)
        except Exception as exc:
            code = repr(exc)
        self.move_sent = getattr(self, "move_sent", 0) + 1
        if code not in (0, None):
            self.move_failed = getattr(self, "move_failed", 0) + 1
            self.move_last_failure = f"{time.strftime('%H:%M:%S')} Move 返回 {code}"
        return code

    def recover(self):
        """stuck on the stairs under Move commands (2026-12-02): StopMove, then BalanceStand, both with a reply, so the
        locomotion starts its gait afresh; the robot stays standing (no StandDown / Damp / RecoveryStand).
        -> "" or what failed"""
        client = getattr(self, "stopper", None) or self.sport          # the short-timeout client: never blocks long
        failed = [self._rpc("StopMove", client.StopMove), self._rpc("BalanceStand", client.BalanceStand)]
        return "；".join(f for f in failed if f)

    def stop(self):
        """Move(0, 0, 0) at once (no reply, cannot block), then StopMove on the short-timeout client until the robot
        acknowledges it (code 0), within STOP_BUDGET_S in all. -> True when acknowledged; a failure is printed and
        kept in stop_failure (the page shows it)."""
        t0 = time.monotonic()
        failed = []
        try:
            code = self.sport.Move(0.0, 0.0, 0.0)
            if code:
                failed.append(f"Move(0,0,0) 返回 {code}")
        except Exception as exc:                        # never let a stop raise before StopMove was tried
            failed.append(f"Move(0,0,0) 异常 {exc!r}")
        stopper = getattr(self, "stopper", None) or self.sport
        tries = 0
        while True:
            tries += 1
            try:
                code = stopper.StopMove()
            except Exception as exc:
                code = repr(exc)
            if code == 0:
                self.stop_failure = ""
                return True
            failed.append(f"StopMove 返回 {code}")
            # one StopMove may take up to two timeouts (send + reply)
            if time.monotonic() - t0 + 0.05 + 2 * self.STOP_TIMEOUT_S > self.STOP_BUDGET_S:
                break
            time.sleep(0.05)
        self.stop_failure = f"{time.strftime('%H:%M:%S')} 停止未确认（{tries} 次）：{'；'.join(failed[-3:])}"
        print("注意：", self.stop_failure, flush=True)
        return False

    def _rpc(self, what, call, *args):
        """one SDK call with a reply: -> "" or what went wrong"""
        try:
            got = call(*args)
        except Exception as exc:
            return f"{what} 异常 {exc!r}"
        code = got[0] if isinstance(got, tuple) else got
        return "" if code == 0 else f"{what} 返回 {code}"

    def set_gait(self, name):
        """stairs: obstacle avoidance off (it treats steps as obstacles and halts in front of them); optionally a
        named built-in gait. walk: restore_gait()."""
        if name != "stairs":
            return self.restore_gait()
        first = not self.stairs_engaged
        self.stairs_engaged = True                      # before any call: an interrupted switch is still undone
        failed = []
        if first and self.builtin_avoid != "off":       # what was there before the first flight of stairs
            try:
                code, on = self.avoid.SwitchGet()
            except Exception as exc:
                code, on = repr(exc), None
            if code == 0 and on is not None:
                self.avoid_was_on = bool(on)
            else:
                failed.append(f"SwitchGet 返回 {code}（恢复时默认打开避障）")
        failed.append(self._rpc("SwitchSet(False)", self.avoid.SwitchSet, False))
        if self.stairs_gait == "classic":
            failed.append(self._rpc("ClassicWalk(True)", self.sport.ClassicWalk, True))
        elif self.stairs_gait == "free":
            failed.append(self._rpc("FreeWalk", self.sport.FreeWalk))
        why = "；".join(f for f in failed if f)
        if why:
            self.gait_failure = f"{time.strftime('%H:%M:%S')} 楼梯步态：{why}"
            print("注意：", self.gait_failure, flush=True)
        return why

    def builtin_avoid_off(self):
        """builtin_avoid "off": switch Unitree's obstacle avoidance off now (the service with --allow-walk, at start)
        and read it back. -> "" or what failed (kept in gait_failure for the page)"""
        why = self._rpc("SwitchSet(False)", self.avoid.SwitchSet, False)
        if not why:
            try:
                code, on = self.avoid.SwitchGet()
            except Exception as exc:
                code, on = repr(exc), None
            why = "" if code == 0 and on is False else f"SwitchGet 返回 {code}，避障 {on}"
        if why:
            self.gait_failure = f"{time.strftime('%H:%M:%S')} 关闭自带避障：{why}"
            print("注意：", self.gait_failure, flush=True)
        return why

    def restore_gait(self):
        """undo set_gait("stairs") after the stairs and on every way out (exit, disarm, new start, cleared goal):
        ClassicWalk off (stairs_gait classic) and Unitree's obstacle avoidance back to what it was before the
        stairs, ON when that is not known (SwitchGet failed). Nothing is sent when the stairs settings were never
        touched. A failure is kept (stairs_engaged stays set: the next call tries again). -> "" or what failed."""
        if not self.stairs_engaged:
            return ""
        failed = []
        if self.stairs_gait == "classic":
            failed.append(self._rpc("ClassicWalk(False)", self.sport.ClassicWalk, False))
        if self.avoid_was_on is not False and self.builtin_avoid != "off":
            failed.append(self._rpc("SwitchSet(True)", self.avoid.SwitchSet, True))
        why = "；".join(f for f in failed if f)
        if why:
            self.gait_failure = f"{time.strftime('%H:%M:%S')} 恢复步态/避障：{why}"
            print("注意：", self.gait_failure, flush=True)
        else:
            self.stairs_engaged, self.avoid_was_on, self.gait_failure = False, None, ""
        return why


# ============================================================================================ command line
def floor_matcher_options(choice, building, log=print):
    """Navigator keyword arguments for --floor-matcher: {"floor_matcher": "2d"} or {"floor_matcher": "3d",
    "matcher3d": GicpMatcher (or None: the numpy CloudMatcher)}"""
    if choice == "2d" or getattr(building, "cloud", None) is None:
        return {"floor_matcher": "2d"}
    try:
        from go2_map_registration import GicpMatcher

        return {"floor_matcher": "3d", "matcher3d": GicpMatcher(building.cloud)}
    except Exception as exc:                            # no small_gicp: numpy 3D only if asked for, else 2D
        if choice == "3d":
            log(f"small_gicp 不可用（{exc!r}），楼层上用 numpy CloudMatcher")
            return {"floor_matcher": "3d"}
        return {"floor_matcher": "2d"}


def add_depth_args(p):
    p.add_argument("--depth-url", default="",
                   help="go2_d435i_stream.py on the dock (e.g. http://127.0.0.1:8090): use the D435i depth as a second "
                        "obstacle guard next to the lidar; no fresh depth then stops the robot")
    p.add_argument("--depth-extrinsic", type=Path, default=None,
                   help="D435i calibration JSON (default data/go2/d435i_extrinsic.json)")
    p.add_argument("--depth-memory", type=float, default=10.0,
                   help="seconds the guard remembers what the camera saw and cannot see any more")
    p.add_argument("--depth-stale", type=float, default=0.5, help="depth older than this: blind (stop)")
    p.add_argument("--depth-hz", type=float, default=7.5, help="depth frames used per second (the camera gives 15)")
    p.add_argument("--depth-drop-check", action="store_true",
                   help="let the D435i report drops (ground lower than expected) too. Off by default: on the shiny "
                        "corridor tiles of site_1027 (2026-11-27) the camera saw the reflections in the floor as ground "
                        "~1 m ahead lying below it and slowed every walk; drops are left to the lidar guard. The "
                        "camera still stops for obstacles.")


def add_detour_args(p):
    p.add_argument("--no-detour", action="store_true",
                   help="no local obstacle map and no detours: stop in front of obstacles and wait (the old behaviour)")
    p.add_argument("--detour-after", type=float, default=2.5,
                   help="seconds held by an obstacle on a level floor before a local detour is planned")
    p.add_argument("--detour-inflate", type=float, default=0.35,
                   help="local map: keep the robot centre this far from what it saw (m; Go2 half width 0.155 + margin)")
    p.add_argument("--stairs-down", choices=("forward", "backward"), default="forward",
                   help="going down stairs: facing down them (default), or facing up them and walking backwards at "
                        "0.15 m/s like Unitree's stair mode 1 (the lidar guard then looks behind; the depth camera "
                        "cannot, and the lidar sees little right behind the body: supervise)")
    p.add_argument("--walk-speed", type=float, default=None,
                   help="walking on floors this fast (m/s; default 0.6, at most the safety gate's 0.6)")
    p.add_argument("--stairs-speed", type=float, default=None,
                   help="climbing stairs this fast (m/s; default 0.45). 2026-12-02: at 0.3 the Go2 slowed to a halt on "
                        "the steps; by remote at 0.42 it climbed fine")
    p.add_argument("--stairs-creep", type=float, default=None,
                   help="on the steps, turning with a large heading error: walk on this fast meanwhile (m/s; default 0.3)")
    p.add_argument("--stairs-back-speed", type=float, default=0.15,
                   help="with --stairs-down backward: backing down the stairs this fast (m/s). 2026-12-02: at 0.15 the "
                        "real Go2 moved 4 cm at the top step and then stood still")
    p.add_argument("--stairs-off-path", type=float, default=1.2,
                   help="on stairs / connectors: further than this (m) from the route is a fault (on floors 0.8 m). "
                        "2026-12-02: turning on the landing between two flights the robot was 0.81 m off")


def detour_options(a):
    """Navigator keyword arguments for the detour flags"""
    stairs = {"stair_down_facing": getattr(a, "stairs_down", "forward")}
    for flag, key in (("walk_speed", "walk_speed"), ("stairs_speed", "stair_speed"), ("stairs_creep", "stair_creep")):
        if getattr(a, flag, None) is not None:
            stairs[key] = getattr(a, flag)
    if getattr(a, "stairs_back_speed", None) is not None:
        stairs["stair_back_speed"] = a.stairs_back_speed
    if getattr(a, "stairs_off_path", None) is not None:
        stairs["stair_off_path"] = a.stairs_off_path
    if getattr(a, "no_detour", False):
        return {"detour": False, **stairs}
    return {"detour": True, "detour_after_s": a.detour_after, "local_map": {"inflate": a.detour_inflate}, **stairs}


def make_depth(a, stop=None):
    """-> (DepthObstacles or None, its guard or None); starts the DepthFeed thread"""
    if not a.depth_url:
        return None, None
    from go2_depth import DEFAULT_EXTRINSIC, DepthCamera, DepthFeed, DepthObstacles, camera_guard

    depth = DepthObstacles(DepthCamera.from_json(a.depth_extrinsic or DEFAULT_EXTRINSIC), max_age=a.depth_memory)
    feed = DepthFeed(a.depth_url, depth, max_hz=a.depth_hz)
    depth.feed = feed
    threading.Thread(target=feed.run, args=(stop or threading.Event(),), daemon=True).start()
    guard = camera_guard(body_height=a.body_height,
                         drop_check=getattr(a, "depth_drop_check", False) and not getattr(a, "no_drop_check", False),
                         stale_s=a.depth_stale)
    print(f"深度相机避障：{a.depth_url}（外参 {a.depth_extrinsic or DEFAULT_EXTRINSIC}）")
    return depth, guard


def parse_states(text):
    """'100,1002' -> frozenset({100, 1002})"""
    return frozenset(int(v) for v in str(text).replace(" ", "").split(",") if v)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--iface", required=True, help="network interface wired to the Go2 (192.168.123.x)")
    p.add_argument("--building", type=Path, required=True, help="folder with building.json")
    p.add_argument("--start", nargs="+", required=True, metavar="FLOOR [X Y YAW_DEG]",
                   help="the floor the robot stands on, and its pose in the map if known (else found with the lidar)")
    p.add_argument("--search-radius", type=float,
                   help="with a start pose: search for the start within this many metres of it (any heading)")
    p.add_argument("--init-timeout", type=float, default=60.0, help="give up finding the start after this many seconds")
    p.add_argument("--goal", nargs=3, required=True, metavar=("FLOOR", "X", "Y"))
    p.add_argument("--allow-walk", action="store_true", help="may send velocity commands (still needs ARM)")
    p.add_argument("--allow-stairs", action="store_true", help="may take stairs upwards")
    p.add_argument("--allow-down", action="store_true", help="may also take stairs downwards")
    p.add_argument("--stairs-gait", choices=["default", "classic", "free"], default="default")
    p.add_argument("--builtin-avoid", choices=["off", "stairs"], default="off",
                   help="Unitree's own obstacle avoidance: off for good (default since 2026-11-30, at the operator's request: it halts in front of steps and door posts; our lidar and depth guards stop the robot) or off on the stairs only and restored after them")
    p.add_argument("--state-topic", default="rt/sportmodestate")
    p.add_argument("--no-z-check", action="store_true", help="do not fault when odometry height disagrees with the route")
    p.add_argument("--cloud-topic", default="rt/utlidar/cloud_base",
                   help="L1 lidar point cloud; empty string = no lidar. Default: Unitree's body-frame copy")
    p.add_argument("--cloud-frame", choices=["body", "odom", "lidar"], default="body",
                   help="frame of --cloud-topic: body (rt/utlidar/cloud_base), odom (rt/utlidar/cloud_deskewed, "
                        "unverified), lidar (raw rt/utlidar/cloud: the mounting pose is only approximate, do not use)")
    p.add_argument("--no-relocalize", action="store_true", help="odometry only, no lidar scan matching")
    p.add_argument("--no-guard", action="store_true", help="no lidar obstacle stop (not recommended)")
    p.add_argument("--no-drop-check", action="store_true",
                   help="the lidar guard looks for obstacles only, not for drops and missing ground (dark, shiny or "
                        "glass floors may look like holes to it)")
    add_detour_args(p)
    add_depth_args(p)
    p.add_argument("--watchdog", default="127.0.0.1:47110", help="HOST:PORT of go2_watchdog.py")
    p.add_argument("--watchdog-timeout", type=float, default=0.5,
                   help="disarm when the watchdog has not answered a heartbeat sent this long ago")
    p.add_argument("--no-watchdog", action="store_true", help="walk without the watchdog process (not recommended)")
    p.add_argument("--body-height", type=float, default=0.30, help="base height above the ground when standing (m)")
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
                   help="error_code values (motion states) the robot may walk in, comma separated; measured: 100 "
                        "standing/walking. Add a stairs gait's number only after measuring it")
    p.add_argument("--min-battery", type=int, default=15, help="refuse ARM below this battery %%")
    p.add_argument("--stop-battery", type=int, default=8, help="stop a walking robot below this battery %%")
    p.add_argument("--record", type=Path, help="folder: keep the raw robot state and lidar for go2_record.py replay")
    p.add_argument("--log", type=Path, help="write every control step as JSON lines")
    a = p.parse_args()

    if len(a.start) not in (1, 4):
        p.error("--start takes FLOOR or FLOOR X Y YAW_DEG")
    building = Building.load(a.building)
    building.limits.allow_down = a.allow_down
    gate = SafetyGate(allow_walk=a.allow_walk, allow_stairs=a.allow_stairs, walk_states=parse_states(a.walk_states),
                      min_battery_arm=a.min_battery, min_battery_walk=a.stop_battery)
    recorder = None
    if a.record:
        from go2_record import Recorder

        recorder = Recorder(a.record, source="go2", lidar_frame=a.cloud_frame, lidar_topic=a.cloud_topic,
                            building=str(a.building),
                            body_height=a.lidar_height)
    depth, depth_guard = make_depth(a)
    robot = Go2Robot(a.iface, a.state_topic, a.stairs_gait, a.cloud_topic, a.cloud_frame, recorder, depth=depth,
                     builtin_avoid=a.builtin_avoid)
    if a.allow_walk and a.builtin_avoid == "off":          # a dry run never changes the robot's settings
        why = robot.builtin_avoid_off()
        print("自带避障：" + (f"关闭失败（{why}）" if why else "已关闭（一直关闭，由激光和深度相机避障）"))
    start = (a.start[0], None, None) if len(a.start) == 1 else \
        (a.start[0], [float(a.start[1]), float(a.start[2])], math.radians(float(a.start[3])))
    guard = False if a.no_guard else ObstacleGuard(body_height=a.lidar_height, drop_check=not a.no_drop_check)
    watchdog = None
    if a.allow_walk and not a.no_watchdog:
        from go2_watchdog import Heartbeat, parse_address

        watchdog = Heartbeat(parse_address(a.watchdog), timeout=a.watchdog_timeout)
        why = watchdog.handshake()
        if why:
            print(f"{why}。先在另一个终端启动：python scripts/local/go2_watchdog.py --iface {a.iface}"
                  "（或加 --no-watchdog，不建议）")
            return
        print("看门狗已连接：", a.watchdog)
    nav = Navigator(robot, building, start, (a.goal[0], [float(a.goal[1]), float(a.goal[2])]), gate,
                    relocalize=not a.no_relocalize, guard=guard, search_radius=a.search_radius,
                    body_height=a.lidar_height, init_timeout=a.init_timeout, watchdog=watchdog,
                    z_check=not a.no_z_check, depth_guard=depth_guard, **detour_options(a),
                    **floor_matcher_options(a.floor_matcher, building))
    if a.no_guard or not a.cloud_topic:
        print("注意：激光障碍急停已关闭。")
    elif a.no_drop_check:
        print("注意：只检测障碍物，不检测台阶边缘和地面缺失。")
    if a.allow_walk and watchdog is None:
        print("注意：没有看门狗。导航程序卡住或崩溃时，机器人何时停下取决于固件。")
    if nav.route:
        r = nav.route
        print(f"路线：{' → '.join(r['floors'])}，{r['distance_m']:.1f} m，爬升 {r['climb_m']:.1f} m")
    else:
        print(f"起点未给出：先在 {a.start[0]} 用激光确定位置。用遥控器让机器人原地慢慢转一圈，让雷达看全四周。")
    if a.allow_walk:
        print("机器人须已站立、周围无人、遥控器在手。输入 ARM 回车开始行走；之后回车 = 立即停止并解除。")
        if input("> ").strip() != "ARM":
            print("未 ARM，退出。")
            return
        if watchdog is not None:
            why = watchdog.handshake()                  # the operator may have taken a while to type ARM
            if why:
                print(why, "，退出。")
                return
        try:
            gate.arm(robot.read())
        except PermissionError as exc:
            print(exc, "，退出。")
            return
        threading.Thread(target=lambda: (input(), gate.disarm("操作员按回车停止")), daemon=True).start()
    else:
        print("演练模式：不发送任何运动指令。用遥控器带机器人走，观察定位与楼层。Ctrl-C 结束。")
    log = a.log.open("w") if a.log else None
    last_print = 0.0
    try:
        while not nav.finished():
            t0 = time.monotonic()
            out = nav.step()
            out["step_ms"] = round((time.monotonic() - t0) * 1000, 1)
            if out["step_ms"] > 250:
                print(f"注意：这一步用了 {out['step_ms']:.0f} ms（看门狗超时 {a.watchdog_timeout * 1000:.0f} ms）")
            if log:
                log.write(json.dumps(out, ensure_ascii=False) + "\n")
            if "init" in out:
                print("起点定位：", out["reason"] if out["init"]["ok"] else out["init"]["why"])
            if t0 - last_print > 0.5 and "pose" in out:
                last_print = t0
                x, y, z, yaw = out["pose"]
                print(f"[{out['mode']:7s}] 楼层 {out['floor'] or '楼梯上'}  ({x:6.2f}, {y:6.2f}, {z:5.2f}) "
                      f"{math.degrees(yaw):5.0f}°  {out['progress'] * 100:3.0f}%  发送 {out['sent']}  {out['reason']}  "
                      f"重定位 {nav.localizer.stats['accepted']}/{nav.localizer.stats['scans']}")
            if gate.tripped and a.allow_walk:
                print("已停止：", gate.tripped)
                break
            time.sleep(max(0.0, 0.05 - (time.monotonic() - t0)))
        print("结束：", nav.failed or (nav.follower and nav.follower.fault)
              or ("已到达" if nav.follower and nav.follower.finished else gate.tripped or "中止"))
    except KeyboardInterrupt:
        print("Ctrl-C：停止")
    finally:
        if a.allow_walk:                                # a dry run never sends anything, not even StopMove
            try:
                robot.stop()
            finally:
                why = nav.restore_gait()                # stopped on the stairs: avoidance back on, ClassicWalk off
                if why:
                    print("注意：", why)
        if watchdog is not None:
            watchdog.close()                            # a clean exit: the watchdog stands down
        if log:
            log.close()
        if recorder:
            recorder.close()
            print("原始数据已保存：", a.record)


if __name__ == "__main__":
    main()
