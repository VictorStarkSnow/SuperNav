"""The web service of the real-Go2 mode (go2_multifloor_service.py) with the in-process fake Go2: permissions,
heartbeat, pause / resume, start search, and the HTTP surface. No robot, no DDS."""

import json
import math
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/local"))
from go2_multifloor_real import SafetyGate  # noqa: E402
from go2_multifloor_service import ARM_WORD, FakeGo2, Handler, Server, Service  # noqa: E402
from multifloor_demo import build_demo  # noqa: E402

GOAL_F1 = {"floor": "F1", "position": [10.0, 6.5]}
GOAL_F3 = {"floor": "F3", "position": [1.3, 2.0]}


@pytest.fixture(scope="module")
def demo():
    return build_demo()[0]


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def make(demo, walk=True, stairs=True, error_code=100, watchdog=None, down=False):
    clock = Clock()
    robot = FakeGo2(demo, "F1", 1.5, 6.5, 0.0, error_code=error_code, clock=clock)
    demo.limits.allow_down = down
    gate = SafetyGate(allow_walk=walk, allow_stairs=stairs)
    return Service(robot, demo, gate, watchdog=watchdog, clock=clock, guard=lambda: False, allow_down=down), robot, clock


def ticks(service, clock, seconds, page=True, until=None):
    for _ in range(int(round(seconds / service.period))):
        if page:
            service.touch()
        service.tick()
        clock.t += service.period
        if until and until():
            return True
    return False


def located(demo, **kw):
    s, robot, clock = make(demo, **kw)
    s.set_start({"floor": "F1", "position": [1.5, 6.5], "yaw_deg": 0})
    ticks(s, clock, 0.2)
    assert s.nav.located
    return s, robot, clock


def test_dry_run_follows_the_route_but_never_sends_anything(demo):
    s, robot, clock = located(demo, walk=False)
    with pytest.raises(PermissionError, match="演练"):
        s.arm({"confirm": ARM_WORD})
    s.go({"goal": GOAL_F1})
    ticks(s, clock, 3.0)
    snap = s.snapshot()
    assert snap["running"] and snap["wanted"] != [0.0, 0.0, 0.0] and snap["sent"] == [0.0, 0.0, 0.0]
    assert "演练" in snap["reason"]
    s.stop()
    ticks(s, clock, 0.5)
    s.close()
    assert robot.moves == robot.stops == 0              # not even StopMove


def test_walking_needs_arm_with_the_confirm_word_and_a_known_start(demo):
    s, robot, clock = make(demo)
    with pytest.raises(ValueError, match="起点"):
        s.arm({"confirm": ARM_WORD})
    s.set_start({"floor": "F1", "position": [1.5, 6.5], "yaw_deg": 0})
    ticks(s, clock, 0.2)
    with pytest.raises(PermissionError, match="ARM"):
        s.go({"goal": GOAL_F1})
    with pytest.raises(ValueError, match=ARM_WORD):
        s.arm({"confirm": "yes"})
    s.arm({"confirm": ARM_WORD})
    s.go({"goal": GOAL_F1})
    assert ticks(s, clock, 120, until=lambda: s.snapshot()["finished"])
    assert math.hypot(robot.x - 10.0, robot.y - 6.5) < 0.5 and robot.moves > 0


def test_the_page_cannot_grant_stairs_or_going_down(demo):
    s, _, clock = located(demo, stairs=False)
    with pytest.raises(PermissionError, match="--allow-stairs"):
        s.preview({"goal": GOAL_F3})
    s.arm({"confirm": ARM_WORD})
    with pytest.raises(PermissionError, match="--allow-stairs"):
        s.go({"goal": GOAL_F3})
    # with stairs but without --allow-down a route downwards does not exist
    s2, _, clock2 = make(demo, stairs=True, down=False)
    s2.set_start({"floor": "F3", "position": [1.3, 2.0], "yaw_deg": 0})
    ticks(s2, clock2, 0.2)
    with pytest.raises(ValueError):
        s2.preview({"goal": GOAL_F1})
    s3, _, clock3 = make(demo, stairs=True, down=True)
    s3.set_start({"floor": "F3", "position": [1.3, 2.0], "yaw_deg": 0})
    ticks(s3, clock3, 0.2)
    assert s3.preview({"goal": GOAL_F1})["floors"][-1] == "F1"
    demo.limits.allow_down = False


def test_page_heartbeat_timeout_stops_and_disarms(demo):
    s, robot, clock = located(demo)
    s.arm({"confirm": ARM_WORD})
    s.go({"goal": GOAL_F1})
    ticks(s, clock, 2.0)
    assert robot.cmd[0] > 0
    ticks(s, clock, 1.6, page=False)                    # the page went away
    snap = s.snapshot()
    assert robot.cmd == (0.0, 0.0, 0.0) and robot.stops >= 1
    assert not snap["armed"] and "心跳" in snap["tripped"] and not snap["running"]
    with pytest.raises(PermissionError):
        s.go({"goal": GOAL_F1})                         # needs a new ARM


def test_heartbeat_zero_turns_the_page_heartbeat_off(demo):
    """2026-12-01, on request: --heartbeat-s 0 -- a page that stops polling no longer stops the robot; the stop
    button still does."""
    s, robot, clock = located(demo)
    s.heartbeat_s = 0
    s.arm({"confirm": ARM_WORD})
    s.go({"goal": GOAL_F1})
    ticks(s, clock, 2.0)
    ticks(s, clock, 10.0, page=False)                   # the page went away for 10 s
    assert robot.cmd[0] > 0 and s.gate.armed and not s.gate.tripped and s.running()
    s.stop()
    ticks(s, clock, 0.2, page=False)
    assert robot.cmd == (0.0, 0.0, 0.0) and not s.running()


def test_observer_polls_are_not_a_heartbeat(demo):
    s, robot, clock = located(demo)
    server = Server(("127.0.0.1", 0), Handler)
    server.service = s
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/api/go2real/"
    try:
        s.arm({"confirm": ARM_WORD})
        s.go({"goal": GOAL_F1})
        for _ in range(40):                              # 2 s of observer polls only
            urllib.request.urlopen(base + "state?observer=1").read()
            s.tick()
            clock.t += 0.05
        assert not s.gate.armed and "心跳" in s.gate.tripped
    finally:
        server.shutdown()
        server.server_close()


def test_stop_pauses_with_one_stopmove_and_go_resumes_from_where_it_is(demo):
    s, robot, clock = located(demo)
    s.arm({"confirm": ARM_WORD})
    s.go({"goal": GOAL_F1})
    ticks(s, clock, 3.0)
    stops = robot.stops
    s.stop()
    ticks(s, clock, 1.0)
    assert robot.cmd == (0.0, 0.0, 0.0) and robot.stops == stops + 1 and s.gate.armed
    robot.x, robot.y = robot.x + 0.3, robot.y - 0.2        # pushed by hand while paused (odometry unaware)
    s.go({"goal": GOAL_F1})
    assert ticks(s, clock, 120, until=lambda: s.snapshot()["finished"])


def test_lidar_search_then_full_route_up_two_floors(demo):
    s, robot, clock = make(demo)
    s.set_start({"floor": "F1", "position": [2.0, 6.0], "search_radius": 1.5})
    assert ticks(s, clock, 10, until=lambda: s.nav.located)
    s.arm({"confirm": ARM_WORD})
    s.go({"goal": GOAL_F3})
    assert ticks(s, clock, 400, until=lambda: s.snapshot()["finished"])
    snap = s.snapshot()
    assert snap["floor"] == "F3" and math.hypot(robot.x - 1.3, robot.y - 2.0) < 0.5
    assert robot.gaits.count("stairs") == 2 and len(snap["trail"]) > 50
    assert any("已到达" in e["text"] for e in snap["events"])


def test_goal_1_then_goal_2(demo):
    """2026-12-01: 终点 1 → 终点 2. go with "then": on arrival at the first goal the service plans the next leg in a
    thread of its own (planning takes ~1 s on the robot) and goes on, still armed; the page sees the queue."""
    s, robot, clock = located(demo)
    s.arm({"confirm": ARM_WORD})
    back = {"floor": "F1", "position": [3.0, 6.5]}
    snap = s.go({"goal": GOAL_F1, "then": [back]})
    assert snap["then"] == [back]

    def at(goal):
        if s.next_leg is not None:
            s.next_leg.join(5)
        snap = s.snapshot()
        return snap["finished"] and snap["goal"] == goal

    nearest = [99.0]

    def leg_two():
        nearest[0] = min(nearest[0], math.hypot(robot.x - 10.0, robot.y - 6.5))
        return at(back)

    assert ticks(s, clock, 240, until=leg_two)
    assert nearest[0] < 0.5                             # went to goal 1 first
    assert math.hypot(robot.x - 3.0, robot.y - 6.5) < 0.5
    snap = s.snapshot()
    assert snap["then"] == [] and snap["armed"]
    texts = [e["text"] for e in snap["events"]]
    assert any("前往下一个终点" in t for t in texts) and sum(t.startswith("开始导航") for t in texts) == 2


def test_arrival_is_announced(demo):
    """2026-12-01: the robot says so on its speaker when it reaches a goal (and when it goes on to the next)"""
    s, robot, clock = located(demo)
    said = []
    s.announce = said.append
    s.arm({"confirm": ARM_WORD})
    s.go({"goal": GOAL_F1, "then": [{"floor": "F1", "position": [3.0, 6.5]}]})

    def done():
        if s.next_leg is not None:
            s.next_leg.join(5)
        return s.snapshot()["finished"] and not s.then and len(said) == 2
    assert ticks(s, clock, 240, until=done)
    assert said == ["已到达，前往下一个目的地。", "已到达目的地。"]


def test_obstacle_calls_are_announced_while_moving(demo):
    """2026-12-02: held back by an obstacle on the way, the robot asks on its speaker to be let through"""
    s, robot, clock = located(demo)
    said = []
    s.announce = said.append
    s.arm({"confirm": ARM_WORD})
    s.go({"goal": GOAL_F1})
    real_step = s.nav.step

    def held_step():
        out = real_step()
        out["held"] = True
        return out
    s.nav.step = held_step
    assert ticks(s, clock, 60, until=lambda: "前方有障碍，请让一下。" in said)
    s.nav.step = real_step
    assert ticks(s, clock, 10, until=lambda: "谢谢。" in said)


def test_clearing_or_a_new_start_forgets_the_later_goals(demo):
    s, _, clock = located(demo)
    s.arm({"confirm": ARM_WORD})
    s.go({"goal": GOAL_F1, "then": [{"floor": "F1", "position": [3.0, 6.5]}]})
    s.clear_goal()
    assert s.snapshot()["then"] == []
    with pytest.raises(ValueError, match="终点 2"):
        s.go({"goal": GOAL_F1, "then": [{"floor": "F1", "position": [-50.0, -50.0]}]})


def test_a_new_start_disarms(demo):
    s, _, clock = located(demo)
    s.arm({"confirm": ARM_WORD})
    s.set_start({"floor": "F1", "position": [2.0, 6.0], "yaw_deg": 90})
    assert not s.gate.armed


def test_arm_needs_a_walkable_motion_state_and_shows_why_not(demo):
    """error_code is the Go2's motion state: 100 standing may walk; 1001 lying may not, and the page says why"""
    s, robot, clock = located(demo, error_code=1001)
    robot.body_height = 0.07
    snap = s.snapshot()
    assert snap["robot"]["error_code"] == 1001 and "不在可行走状态" in snap["robot"]["not_ready"]
    with pytest.raises(PermissionError, match="error_code=1001"):
        s.arm({"confirm": ARM_WORD})
    robot.error_code, robot.body_height = 100, 0.32
    s.arm({"confirm": ARM_WORD})
    assert s.gate.armed and s.snapshot()["robot"]["not_ready"] == ""
    assert s.snapshot()["service"]["walk_states"] == [100, 1015, 1091]


class DeadWatchdog:
    def beat(self, armed, moving=False, bye=False):
        pass

    def problem(self, now):
        return "看门狗无响应（看门狗未运行，或导航程序卡住了）"

    def close(self):
        pass


def test_no_arm_without_the_watchdog(demo):
    s, _, clock = located(demo, watchdog=DeadWatchdog())
    with pytest.raises(PermissionError, match="看门狗"):
        s.arm({"confirm": ARM_WORD})
    assert s.snapshot()["watchdog"]["problem"].startswith("看门狗无响应")


def test_http_surface(demo):
    s, _, clock = make(demo, walk=False)
    server = Server(("127.0.0.1", 0), Handler)
    server.service = s
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"

    def post(name, body, headers=None):
        req = urllib.request.Request(base + "/api/go2real/" + name, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    try:
        layout = json.loads(urllib.request.urlopen(base + "/api/go2real/layout").read())
        assert [f["id"] for f in layout["floors"]] == ["F1", "F2", "F3"] and layout["service"]["walk"] is False
        assert post("start", {"floor": "F9"})[0] == 400
        assert post("start", {"floor": "F1", "position": [1.5, 6.5], "yaw_deg": 0}, {"Origin": "http://evil"})[0] == 403
        code, snap = post("start", {"floor": "F1", "position": [1.5, 6.5], "yaw_deg": 0})
        assert code == 200 and snap["start"]["floor"] == "F1"
        ticks(s, clock, 0.2)
        code, route = post("plan", {"goal": GOAL_F3})
        assert code == 200 and route["floors"] == ["F1", "F2", "F3"]
        assert post("arm", {"confirm": ARM_WORD})[0] == 400
        assert post("nope", {})[0] == 404
        state = json.loads(urllib.request.urlopen(base + "/api/go2real/state").read())
        assert state["located"] and state["robot"]["battery"] == 80
        c = state["compute"]
        assert c["system"]["memory"]["total_mb"] > 0 and c["lidar_hz"] is None       # the fake has no cloud stream
        assert c["step_ms"]["budget"] == 50 and c["step_ms"]["max"] >= c["step_ms"]["median"]
        assert state["service"]["low_battery"] == 20
    finally:
        server.shutdown()
        server.server_close()


def test_real_mode_lists_site_maps_only_and_says_when_there_is_none(demo, tmp_path):
    from go2_multifloor_service import load_sites

    folder = Path(__file__).resolve().parents[1] / "data/go2/multifloor/building"
    if not (folder / "building.json").is_file():
        demo.save(tmp_path / "building")
        folder = tmp_path / "building"
    refused = []
    assert load_sites([folder], fake=False, error=refused.append) == {} and "仿真场景" in refused[0]
    assert len(load_sites([folder], fake=True)) == 1
    # no site map at all: the service still runs and the page is told so; nothing can be started
    clock = Clock()
    s = Service(FakeGo2(demo, "F1", 1.5, 6.5, 0.0, clock=clock), None, SafetyGate(), clock=clock)
    assert s.layout()["floors"] == [] and "没有现场地图" in s.layout()["error"]
    with pytest.raises(ValueError, match="没有现场地图"):
        s.set_start({"floor": "F1", "position": None})
    s.tick()
    assert s.snapshot()["service"]["sites"] == []


def test_switching_site_maps_forgets_the_start_and_disarms(demo):
    from multifloor_demo import build_demo

    other = build_demo()[0]
    clock = Clock()
    robot = FakeGo2(demo, "F1", 1.5, 6.5, 0.0, clock=clock)
    gate = SafetyGate(allow_walk=True, allow_stairs=True)
    s = Service(robot, demo, gate, clock=clock, guard=lambda: False, sites={"a": demo, "b": other})
    assert s.snapshot()["service"]["site"] == "a" and s.snapshot()["service"]["sites"] == ["a", "b"]
    s.set_start({"floor": "F1", "position": [1.5, 6.5], "yaw_deg": 0})
    ticks(s, clock, 0.2)
    s.arm({"confirm": ARM_WORD})
    s.go({"goal": GOAL_F1})
    with pytest.raises(ValueError, match="停止"):
        s.select_site({"name": "b"})
    s.stop()
    with pytest.raises(ValueError):
        s.select_site({"name": "../etc"})
    snap = s.select_site({"name": "b"})
    assert snap["service"]["site"] == "b" and snap["start"] is None and not snap["armed"] and robot.b is other


def test_the_development_stand_in_is_never_reported_as_a_connected_robot(demo):
    s, robot, clock = located(demo)
    s.source = "fake"                                   # what --fake sets
    assert s.snapshot()["connected"] is False
    s.source = "robot"
    assert s.snapshot()["connected"] is True
    robot.read = lambda: None                           # no rt/sportmodestate: not connected
    assert s.snapshot()["connected"] is False


def test_camera_is_fetched_only_while_someone_looks_and_never_breaks_navigation():
    from go2_multifloor_service import CameraFeed

    clock = Clock()
    grabs = []

    def grab():
        grabs.append(clock.t)
        if len(grabs) == 3:
            raise RuntimeError("videohub timeout")
        return b"\xff\xd8jpeg"

    cam = CameraFeed(grab, hz=5, idle_s=3.0, clock=clock)
    assert not cam.step() and grabs == []              # nobody asked: no grab
    assert cam.frame() is None                          # asking marks it wanted, nothing yet
    assert cam.step() and cam.frame() == b"\xff\xd8jpeg"
    clock.t += 0.2
    cam.step()
    clock.t += 0.2
    cam.step()                                          # the third grab raises: kept as an error, no exception
    assert "videohub" in cam.error and cam.frame() == b"\xff\xd8jpeg"
    clock.t += 2.5
    assert cam.frame() is None                          # older than 2 s: "无画面"
    clock.t += 3.1
    n = len(grabs)
    assert not cam.step() and len(grabs) == n           # not looked at for 3 s: stops grabbing


def test_live_lidar_overlay_lies_on_the_walls_and_camera_endpoint(demo):
    from go2_multifloor_service import CameraFeed

    s, robot, clock = located(demo)
    ov = s.snapshot()["lidar"]
    assert ov["floor"] == "F1" and len(ov["points"]) > 50
    f = demo.floors["F1"]
    cells = np.rint((np.array(ov["points"]) - f.origin) / f.resolution).astype(int)
    near = [f.walls[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2].any() for i, j in cells]
    assert np.mean(near) > 0.9                          # the slice drawn at the current pose lies on the map's walls
    server = Server(("127.0.0.1", 0), Handler)
    server.service = s
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/api/go2real/camera.jpg"
    try:
        with pytest.raises(urllib.error.HTTPError) as no_camera:
            urllib.request.urlopen(url)
        assert no_camera.value.code == 404
        s.camera = CameraFeed(lambda: b"\xff\xd8pic", clock=clock)
        s.camera.frame()
        s.camera.step()
        with urllib.request.urlopen(url) as r:
            assert r.headers["Content-Type"] == "image/jpeg" and r.read() == b"\xff\xd8pic"
        assert s.snapshot()["compute"]["camera_hz"] > 0
    finally:
        server.shutdown()
        server.server_close()


def test_arm_is_refused_without_a_fresh_robot_state(demo):
    from dataclasses import replace

    s, robot, clock = located(demo)
    real = robot.read
    robot.read = lambda: None
    with pytest.raises(PermissionError, match="没有机器人状态"):
        s.arm({"confirm": ARM_WORD})
    robot.read = lambda: replace(real(), stamp=clock.t - 2.0)
    with pytest.raises(PermissionError, match="未更新"):
        s.arm({"confirm": ARM_WORD})
    robot.read = real
    s.arm({"confirm": ARM_WORD})
    assert s.gate.armed


def test_a_failing_stopmove_does_not_kill_the_control_loop(demo):
    s, robot, clock = located(demo)
    s.arm({"confirm": ARM_WORD})

    def boom(*_):
        raise RuntimeError("step")

    def bad_stop():
        raise RuntimeError("dds timeout")
    s.nav.step = boom
    robot.stop = bad_stop
    stopping = threading.Event()
    calls = []
    tick = s.tick
    s.tick = lambda: (calls.append(1), len(calls) >= 5 and stopping.set(), tick())
    s.run(stopping)                                     # before: the StopMove exception ended the loop at once
    assert len(calls) >= 5 and not s.faulted and not s.gate.armed
    assert any("StopMove 失败" in e["text"] for e in s.events)


def test_a_dead_control_loop_marks_the_service_faulted_and_refuses_arm(demo):
    s, robot, clock = located(demo)
    s.arm({"confirm": ARM_WORD})
    s.go({"goal": GOAL_F1})
    ticks(s, clock, 0.5)
    stops = robot.stops

    def die():
        raise SystemExit("gone")                        # escapes the loop's `except Exception`
    s.tick = die
    with pytest.raises(SystemExit):
        s.run(threading.Event())
    snap = s.snapshot()
    assert snap["faulted"] and snap["service"]["faulted"] and not snap["running"] and not snap["armed"]
    assert robot.stops == stops + 1 and robot.cmd == (0.0, 0.0, 0.0)
    with pytest.raises(PermissionError, match="服务故障"):
        s.arm({"confirm": ARM_WORD})
    with pytest.raises(PermissionError, match="服务故障"):
        s.go({"goal": GOAL_F1})


class GaitGo2(FakeGo2):
    """a FakeGo2 that, like Go2Robot, can undo its stairs settings"""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.restores = 0

    def restore_gait(self):
        self.restores += 1
        return ""


def make_gait(demo, walk=True):
    clock = Clock()
    robot = GaitGo2(demo, "F1", 1.5, 6.5, 0.0, clock=clock)
    demo.limits.allow_down = False
    s = Service(robot, demo, SafetyGate(allow_walk=walk, allow_stairs=True), clock=clock, guard=lambda: False)
    s.set_start({"floor": "F1", "position": [1.5, 6.5], "yaw_deg": 0})
    ticks(s, clock, 0.2)
    return s, robot, clock


def test_stairs_settings_are_restored_on_every_way_out(demo):
    s, robot, clock = make_gait(demo)
    s.arm({"confirm": ARM_WORD})
    s.go({"goal": GOAL_F3})
    assert ticks(s, clock, 400, until=lambda: robot.gaits[-1:] == ["stairs"])
    s.disarm()                                          # stopped on the stairs
    assert robot.restores == 1 and s.nav.gait == "walk"
    s.arm({"confirm": ARM_WORD})
    s.go({"goal": GOAL_F3})
    ticks(s, clock, 0.2)
    assert robot.gaits[-1] == "stairs"                  # re-armed on the stairs: switched again
    s.clear_goal()
    assert robot.restores == 2
    s.set_start({"floor": "F1", "position": [1.5, 6.5], "yaw_deg": 0})
    assert robot.restores == 3
    s.close()
    assert robot.restores == 4


def test_a_dry_run_never_restores_anything(demo):
    s, robot, clock = make_gait(demo, walk=False)
    s.go({"goal": GOAL_F3})
    ticks(s, clock, 2.0)
    s.disarm()
    s.clear_goal()
    s.set_start({"floor": "F1", "position": [1.5, 6.5], "yaw_deg": 0})
    s.close()
    assert robot.restores == 0 and robot.gaits == [] and robot.moves == robot.stops == 0


def test_a_beacon_stop_from_a_hidden_page_is_accepted(demo):
    """navigator.sendBeacon: text/plain, maybe an empty or non-JSON body, same Origin"""
    import http.client

    s, robot, clock = located(demo)
    s.arm({"confirm": ARM_WORD})
    s.go({"goal": GOAL_F1})
    ticks(s, clock, 1.0)
    assert s.running()
    server = Server(("127.0.0.1", 0), Handler)
    server.service = s
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host = f"127.0.0.1:{server.server_port}"
    try:
        for body in (b"", b"{}", b'{"hidden": true}', b"not json"):
            s.go({"goal": GOAL_F1})
            conn = http.client.HTTPConnection(host, timeout=5)
            conn.request("POST", "/api/go2real/stop", body=body,
                         headers={"Content-Type": "text/plain;charset=UTF-8", "Origin": "http://" + host})
            r = conn.getresponse()
            assert r.status == 200, r.read()
            r.read()
            conn.close()
            assert not s.running()
            assert ("网页已隐藏" in s.events[-1]["text"]) == (body == b'{"hidden": true}')
        conn = http.client.HTTPConnection(host, timeout=5)        # other actions still need a JSON object
        conn.request("POST", "/api/go2real/go", body=b"hidden", headers={"Content-Type": "text/plain"})
        assert conn.getresponse().status == 400
        conn.close()
        conn = http.client.HTTPConnection(host, timeout=5)        # and a stop from another site is refused
        conn.request("POST", "/api/go2real/stop", body=b"", headers={"Origin": "http://evil.example"})
        assert conn.getresponse().status == 403
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_go_and_preview_plan_once_and_outside_the_lock(demo, monkeypatch):
    """2026-11-30: go() planned twice (set_goal, then resume) under the service lock; ~1.8 s on the Orin NX, the
    control thread waited for the lock, sent no heartbeat, and the watchdog stopped the robot"""
    s, robot, clock = located(demo)
    s.arm({"confirm": ARM_WORD})
    plan, held = demo.plan, []

    def watched(*a, **kw):
        got = []

        def probe():                                    # another thread, like the control loop
            got.append(s.lock.acquire(timeout=1.0))
            if got[0]:
                s.lock.release()
        t = threading.Thread(target=probe)
        t.start()
        t.join()
        held.append(not got[0])
        return plan(*a, **kw)
    monkeypatch.setattr(demo, "plan", watched)
    s.preview({"goal": GOAL_F1})
    s.go({"goal": GOAL_F1})
    assert held == [False, False]                       # one plan each, and the lock was free meanwhile
    ticks(s, clock, 2.0)
    assert s.snapshot()["running"] and robot.moves > 0
    s.stop()
    ticks(s, clock, 0.2)
    s.go({"goal": GOAL_F1})                             # resume: re-planned from here, once, outside the lock
    assert held == [False, False, False]
    s.close()


def test_routes_are_planned_in_a_process_of_its_own(demo):
    """the page's plans run in a PlanWorker process: same routes, and the service walks them"""
    from go2_multifloor_service import PlanWorker

    folder = Path(__file__).resolve().parents[1] / "data/go2/multifloor/building"
    worker = PlanWorker({"site": folder})
    try:
        start, goal = ("F1", [1.5, 6.5]), (GOAL_F3["floor"], GOAL_F3["position"])
        demo.limits.allow_down = False
        assert worker("site", start, goal)["floors"] == demo.plan(start, goal)["floors"]
        with pytest.raises(Exception):
            worker("site", start, ("F1", [-100.0, -100.0]))                   # errors come back too
        s, robot, clock = located(demo)
        s.planner = worker
        s.arm({"confirm": ARM_WORD})
        assert s.preview({"goal": GOAL_F1})["floors"] == ["F1"]
        s.go({"goal": GOAL_F1})
        assert ticks(s, clock, 120, until=lambda: s.snapshot()["finished"])
        assert math.hypot(robot.x - 10.0, robot.y - 6.5) < 0.5
        s.close()
    finally:
        worker.close()


def _events(s):
    return [e["text"] for e in s.snapshot()["events"]]


def test_a_lost_pose_is_noticed_disarms_and_is_found_again_nearby(demo):
    """2026-11-30: carried by hand, the robot's pose stayed 7 m off on the page while every match was refused"""
    s, robot, clock = located(demo)
    ticks(s, clock, 2.0)
    s.arm({"confirm": ARM_WORD})
    assert s.nav.located and s.snapshot()["armed"]
    robot.x, robot.yaw = robot.x + 3.0, robot.yaw + 0.6  # carried 3 m and turned: the odometry did not see it
    assert ticks(s, clock, 15, until=lambda: not s.nav.located)
    snap = s.snapshot()
    assert not snap["armed"] and "定位丢失" in snap["tripped"] and any("定位丢失" in t for t in _events(s))
    with pytest.raises(ValueError):
        s.arm({"confirm": ARM_WORD})                    # nothing to walk on while lost
    assert ticks(s, clock, 60, until=lambda: s.nav.located)
    p = s.nav.pose
    assert math.hypot(p.x - robot.x, p.y - robot.y) < 0.3
    assert s.nav.localizer.stats["lost"] == 1
    ticks(s, clock, 10)                                 # tracking again: not lost a second time
    assert s.nav.located and s.nav.localizer.stats["lost"] == 1
    s.close()


def test_a_lost_pose_far_away_is_found_on_the_whole_floor(demo):
    s, robot, clock = located(demo)
    ticks(s, clock, 2.0)
    robot.x, robot.yaw = 10.0, robot.yaw + 0.6          # 8.5 m away, beyond the near search
    assert ticks(s, clock, 15, until=lambda: not s.nav.located)
    assert ticks(s, clock, 200, until=lambda: s.nav.located), _events(s)[-3:]
    assert any("整层搜索" in t for t in _events(s))
    p = s.nav.pose
    assert math.hypot(p.x - robot.x, p.y - robot.y) < 0.3
    s.close()


def test_a_walk_that_loses_its_pose_stops_and_waits_for_go(demo):
    s, robot, clock = located(demo)
    s.arm({"confirm": ARM_WORD})
    s.go({"goal": GOAL_F1})
    ticks(s, clock, 2.0)
    assert s.snapshot()["running"]
    robot.x, robot.yaw = robot.x + 2.0, robot.yaw + 0.5  # pushed and turned
    assert ticks(s, clock, 15, until=lambda: not s.nav.located)
    stops = robot.stops
    assert ticks(s, clock, 60, until=lambda: s.nav.located)
    ticks(s, clock, 3.0)
    snap = s.snapshot()
    assert not snap["running"] and not snap["armed"] and robot.cmd == (0.0, 0.0, 0.0) and robot.stops >= stops
    s.arm({"confirm": ARM_WORD})
    s.go({"goal": GOAL_F1})
    assert ticks(s, clock, 120, until=lambda: s.snapshot()["finished"])
    assert math.hypot(robot.x - 10.0, robot.y - 6.5) < 0.5
    s.close()


def test_a_pose_that_still_fits_where_it_is_is_not_lost(demo):
    """refused matches that settle on the pose itself (a box hiding the walls) are no sign of a lost pose. The price:
    carried straight along a corridor, the scan fits just as well 2 m further on (the corridor's own ambiguity), so
    that is not noticed by the lidar either."""
    s, robot, clock = located(demo)
    ticks(s, clock, 2.0)
    robot.x += 2.0
    assert not ticks(s, clock, 15, until=lambda: not s.nav.located)
    s.close()


def test_the_whole_floor_fallback_also_happens_with_the_search_on_a_thread(demo):
    """on the robot the start search runs on a thread, so a search job is nearly always in flight when the near
    search times out (2026-11-30: the fallback never happened and the search just failed)"""
    s, robot, clock = located(demo)
    s.nav.search_in_thread = True
    ticks(s, clock, 2.0)
    robot.x, robot.yaw = 10.0, robot.yaw + 0.6
    assert ticks(s, clock, 15, until=lambda: not s.nav.located)
    import time as _time
    for _ in range(400):                                # real time for the worker threads, sim time for the rest
        s.touch()
        s.tick()
        clock.t += s.period * 4
        _time.sleep(0.01)
        if any("整层搜索" in t for t in _events(s)):
            break
    assert any("整层搜索" in t for t in _events(s)) and not s.nav.failed
    s.close()
