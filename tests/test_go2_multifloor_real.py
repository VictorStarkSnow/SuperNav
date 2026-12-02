"""Real-Go2 multi-floor navigation without a robot: odometry alignment, the safety gate and the control step."""

import math
from collections import deque
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/local"))
from go2_multifloor_real import Navigator, OdomAligner, RobotState, SafetyGate  # noqa: E402
from multifloor_demo import build_demo  # noqa: E402
from multifloor_nav import Command, wrap  # noqa: E402

START, GOAL = ("F1", [1.5, 6.5], 0.0), ("F3", [1.3, 2.0])


class FakeGo2:
    """does what it is told, in its own odometry frame (rotated and shifted against the map); its odometry
    height follows the route plus a drift per metre climbed"""

    def __init__(self, z_drift=0.0, yaw0=1.0, origin=(5.0, -3.0, 0.2)):
        self.x, self.y, self.z, self.yaw = *origin, yaw0
        self.cmd = (0.0, 0.0, 0.0)
        self.t = 0.0
        self.moves = self.stops = 0
        self.gaits = []
        self.z_drift, self.climbed = z_drift, 0.0
        self.frozen = False
        self.roll = 0.0
        self.error = 100                # the Go2's motion state while standing / walking (not a fault code)
        self.height = 0.32              # body height standing
        self.battery = 80
        self.route_z = None

    def read(self):
        stamp = self.t - (10.0 if self.frozen else 0.0)
        return RobotState(stamp, (self.x, self.y, self.z), (self.roll, 0.0, self.yaw), self.error, 0, self.height,
                          self.battery)

    def move(self, vx, vy, wz):
        self.cmd = (vx, vy, wz)
        self.moves += 1

    def stop(self):
        self.cmd = (0.0, 0.0, 0.0)
        self.stops += 1

    def set_gait(self, name):
        self.gaits.append(name)

    def advance(self, dt, nav):
        vx, _, wz = self.cmd
        self.yaw = wrap(self.yaw + wz * dt)
        self.x += vx * math.cos(self.yaw) * dt
        self.y += vx * math.sin(self.yaw) * dt
        f = nav.follower
        z = float(f.paths[f.seg][f.idx, 2])
        if self.route_z is not None:
            dz = z - self.route_z
            self.z += dz + abs(dz) * self.z_drift
        self.route_z = z
        self.t += dt


def make(robot=None, armed=True, allow_walk=True, allow_stairs=True, **kw):
    robot = robot or FakeGo2()
    gate = SafetyGate(allow_walk=allow_walk, allow_stairs=allow_stairs)
    if armed and allow_walk:
        gate.arm()
    nav = Navigator(robot, build_demo()[0], START, GOAL, gate, clock=lambda: robot.t, **kw)
    return nav, robot, gate


def run(nav, robot, seconds=600.0, dt=0.05, each=None):
    outs = []
    while robot.t < seconds and not nav.finished():
        outs.append(nav.step())
        if each:
            each(outs[-1])
        robot.advance(dt, nav)
    return outs


def test_aligner_maps_the_start_sample_to_the_given_map_pose():
    al = OdomAligner((5.0, -3.0, 0.2), 1.0, (1.5, 6.5), 0.0, 3.0)
    p = al.pose((5.0, -3.0, 0.2), 1.0)
    assert (p.x, p.y, p.z, p.yaw) == pytest.approx((1.5, 6.5, 3.0, 0.0))
    # one metre forward in the robot's heading is one metre along map +x
    p = al.pose((5.0 + math.cos(1.0), -3.0 + math.sin(1.0), 0.2), 1.0)
    assert (p.x, p.y) == pytest.approx((2.5, 6.5))
    assert al.anchor_height(3.5, 6.0) == pytest.approx(0.3)        # had drifted 0.3 m high
    assert al.pose((0, 0, 3.5), 0).z == pytest.approx(6.0)


def test_dry_run_never_commands_the_robot():
    nav, robot, gate = make(allow_walk=False, armed=False)
    outs = [nav.step() for _ in range(50)]
    assert robot.moves == 0 and robot.stops == 0 and robot.gaits == []
    assert all(o["sent"] == [0.0, 0.0, 0.0] for o in outs) and "演练" in outs[-1]["reason"]
    assert any(o["wanted"][0] > 0 or o["wanted"][2] != 0 for o in outs)   # it still says what it would do
    with pytest.raises(PermissionError):
        gate.arm()


def test_nothing_moves_until_armed():
    nav, robot, gate = make(armed=False)
    assert nav.step()["reason"] == "未 ARM" and robot.moves == 0
    gate.arm()
    assert nav.step()["sent"] != [0.0, 0.0, 0.0] and robot.moves == 1


def test_route_with_stairs_is_refused_without_the_stairs_permission():
    with pytest.raises(PermissionError, match="allow-stairs"):
        make(allow_stairs=False)
    robot = FakeGo2()
    gate = SafetyGate(allow_walk=True)
    gate.arm()
    nav = Navigator(robot, build_demo()[0], START, ("F1", [7.0, 6.0]), gate, clock=lambda: robot.t)
    run(nav, robot)
    assert nav.follower.finished and robot.gaits == []                # a same-floor route needs no stairs


def test_full_route_reaches_the_third_floor_in_odometry_frame():
    nav, robot, gate = make()
    outs = run(nav, robot)
    assert nav.follower.finished and outs[-1]["floor"] == "F3"
    assert math.dist(outs[-1]["pose"][:2], GOAL[1]) < 0.25
    assert robot.gaits == ["stairs", "walk", "stairs", "walk"]
    assert robot.cmd == (0.0, 0.0, 0.0) and robot.stops >= 1          # stopped at the goal
    assert max(abs(o["sent"][0]) for o in outs) <= gate.max_vx


def test_height_drift_does_not_build_up_on_the_stairs():
    """odometry that gains 8 cm per metre climbed: on the stairs the height follows the route (nothing builds up,
    so nearly nothing is left to remove on reaching a floor); the top is at 6 m"""
    nav, robot, _ = make(robot=FakeGo2(z_drift=0.08))
    outs = run(nav, robot)
    assert nav.follower.finished
    removed = [o["z_drift_removed"] for o in outs if "z_drift_removed" in o]
    assert len(removed) == 2 and max(abs(r) for r in removed) < 0.03    # was 0.24 m per storey
    assert max(abs(o["z_error"]) for o in outs if o.get("mode") == "stairs") < 0.05
    assert abs(outs[-1]["pose"][2] - 6.0) < 0.05


def test_on_stairs_the_height_is_the_routes_however_the_odometry_lags():
    """2026-11-30: the Go2's odometry height barely rose on the stairs (0.2-0.27 m over a 0.9 m climb) and the pose
    reached the follower's 0.8 m height fault after ~5 steps. A robot whose odometry does not climb at all now
    climbs both flights."""
    class FlatOdom(FakeGo2):
        def advance(self, dt, nav):
            z = self.z
            super().advance(dt, nav)
            self.z = z                                                 # odometry height never changes
    nav, robot, _ = make(robot=FlatOdom())
    outs = run(nav, robot)
    assert nav.follower.finished and not nav.follower.fault, outs[-1].get("reason")
    assert abs(outs[-1]["pose"][2] - 6.0) < 0.05


def test_a_3d_match_far_from_the_route_height_on_the_stairs_stops_the_robot():
    """what checks the height on the stairs now: accepted 3D matches that put the ground 0.35 m or more off the route
    3 times in a row (the wrong flight, or a whole step off) disarm; one stray match does not"""
    from multifloor_localize import Match

    nav, robot, gate = make()
    outs = []
    while robot.t < 600 and not (nav.follower and nav.follower.segments[nav.follower.seg]["type"] == "connector"
                                  and nav.follower.idx > 20):
        outs.append(nav.step())
        robot.advance(0.05, nav)
    assert gate.armed
    route = nav._stairs_height(nav.pose.x, nav.pose.y)
    off = Match(True, nav.pose.x, nav.pose.y, nav.pose.yaw, z=route + nav.body_height + 0.5)
    good = Match(True, nav.pose.x, nav.pose.y, nav.pose.yaw, z=route + nav.body_height + 0.05)
    for m in (off, off, good, off, off):                               # never 3 in a row
        nav._check_stairs_height(m)
    nav.step()
    assert gate.armed
    nav._check_stairs_height(off)                                      # the third in a row
    out = nav.step()
    assert not gate.armed and "高度与路线不符" in gate.tripped and out["sent"] == [0.0, 0.0, 0.0]


def test_stale_state_stops_and_latches():
    nav, robot, gate = make()
    for _ in range(20):
        nav.step()
        robot.advance(0.05, nav)
    assert robot.cmd != (0.0, 0.0, 0.0)
    robot.frozen = True
    out = nav.step()
    assert out["sent"] == [0.0, 0.0, 0.0] and "超时" in out["reason"] and robot.cmd == (0.0, 0.0, 0.0)
    robot.frozen = False
    assert nav.step()["sent"] == [0.0, 0.0, 0.0] and not gate.armed    # no silent restart
    gate.arm()
    assert nav.step()["sent"] != [0.0, 0.0, 0.0]


@pytest.mark.parametrize("fault", ["tilt", "error"])
def test_tilt_and_robot_error_stop(fault):
    nav, robot, gate = make()
    nav.step()
    if fault == "tilt":
        robot.roll = math.radians(35)
    else:
        robot.error = 1001
    out = nav.step()
    assert out["sent"] == [0.0, 0.0, 0.0] and gate.tripped and not gate.armed


def test_stairs_allow_more_tilt_than_the_floor():
    gate = SafetyGate(allow_walk=True, allow_stairs=True)
    gate.arm()
    state = lambda t: RobotState(t, (0, 0, 0), (0.0, math.radians(35), 0.0))  # noqa: E731
    walk = Command(vx=0.3, mode="walk", gait="walk")
    assert gate.filter(Command(vx=0.3, mode="stairs", gait="stairs"), state(0.0), 0.0)[0] == pytest.approx(0.3)
    # the pose may leave the stairs before the robot does: the stairs limit holds for a few seconds more
    assert gate.filter(walk, state(2.0), 2.0)[0] == pytest.approx(0.3)
    assert gate.filter(walk, state(3.5), 3.5) == (0.0, 0.0, 0.0) and gate.tripped
    ramp = SafetyGate(allow_walk=True)
    ramp.arm()                                                      # a ramp: walking gait, but on a connector
    assert ramp.filter(Command(vx=0.3, mode="stairs", gait="walk"), state(0.0), 0.0)[0] == pytest.approx(0.3)
    fresh = SafetyGate(allow_walk=True)
    fresh.arm()
    assert fresh.filter(walk, state(0.0), 0.0) == (0.0, 0.0, 0.0)      # never on stairs: the floor limit


def test_the_floor_tilt_limit_is_30_degrees():
    """30 since 2026-11-30 (was 20): re-arming on the stairs after a stop, where the gate counts as "flat", tripped at
    21 deg three times in a row"""
    walk = Command(vx=0.3, mode="walk", gait="walk")
    for deg, moves in ((21, True), (29, True), (31, False)):
        gate = SafetyGate(allow_walk=True)
        gate.arm()
        sent = gate.filter(walk, RobotState(0.0, (0, 0, 0), (0.0, math.radians(deg), 0.0)), 0.0)
        assert (sent[0] > 0) is moves, (deg, gate.reason)
        if not moves:
            assert "超过 30°" in gate.reason


def test_speeds_are_clamped():
    gate = SafetyGate(allow_walk=True)
    gate.arm()
    state = RobotState(0.0, (0, 0, 0), (0.0, 0.0, 0.0))
    assert gate.filter(Command(vx=3.0, vy=-2.0, wz=-5.0), state, 0.0) == (gate.max_vx, -0.3, -gate.max_wz)


def test_disarm_stops_with_stopmove_once():
    nav, robot, gate = make()
    for _ in range(5):
        nav.step()
        robot.advance(0.05, nav)
    gate.disarm("操作员")
    nav.step()
    nav.step()
    assert robot.stops == 1 and robot.cmd == (0.0, 0.0, 0.0)


def test_follower_fault_stops_the_robot():
    nav, robot, gate = make()
    nav.step()
    robot.x += 3.0                                                     # odometry jump: far off the route
    out = nav.step()
    assert out["mode"] == "fault" and out["sent"] == [0.0, 0.0, 0.0] and nav.finished() and not gate.armed


def test_default_lidar_input_is_unitrees_body_frame_cloud():
    """rt/utlidar/cloud_base (base_link) by default; the raw cloud with go2.urdf's mount did not fit the robot (the
    ground came out tilted 26 degrees), its replacement LIDAR_ROT is a proper rotation"""
    import inspect
    import threading
    from types import SimpleNamespace

    import numpy as np
    from go2_multifloor_real import Go2Robot

    defaults = inspect.signature(Go2Robot.__init__).parameters
    assert defaults["cloud_topic"].default == "rt/utlidar/cloud_base" and defaults["cloud_frame"].default == "body"
    R = np.array(Go2Robot.LIDAR_ROT)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-3) and abs(np.linalg.det(R) - 1) < 1e-3

    pts = np.array([[1.0, 0.5, -0.3], [2.0, -1.0, 0.2]], np.float32)
    data = np.zeros((2, 32), np.uint8)
    data[:, 0:12] = pts.view(np.uint8).reshape(2, 12)
    msg = SimpleNamespace(fields=[SimpleNamespace(name=k, offset=4 * i) for i, k in enumerate("xyz")], point_step=32,
                          data=data.tobytes(), header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0)))
    for frame, expect in [("body", pts), ("lidar", pts @ R.T + np.array(Go2Robot.LIDAR_XYZ))]:
        robot = Go2Robot.__new__(Go2Robot)
        got = []
        robot.__dict__.update(lock=threading.Lock(), cloud_frame=frame, lidar_rot=R, recorder=None,
                              cloud_times=deque(maxlen=5), buffer=SimpleNamespace(
                                  add_cloud=lambda t, now, p, frame: got.append((p, frame))))
        robot._on_cloud(msg)
        assert got[0][1] == "body" and np.allclose(got[0][0], expect, atol=1e-5)
        assert len(robot.cloud_times) == 1



@pytest.mark.parametrize("code,height,battery,armable", [
    (100, 0.32, 80, True),          # standing, charged
    (1001, 0.07, 80, False),        # lying (damped)
    (2006, 0.20, 80, False),        # standing down
    (777, 0.32, 80, False),         # an unknown number: never walkable
    (100, 0.07, 80, False),         # the code says standing but the body is on the floor
    (100, 0.32, 12, False),         # battery below 15 %: no ARM
])
def test_arm_only_when_standing_in_a_walkable_state_with_battery(code, height, battery, armable):
    gate = SafetyGate(allow_walk=True)
    state = RobotState(0.0, (0, 0, 0), (0.0, 0.0, 0.0), code, 0, height, battery)
    if armable:
        gate.arm(state, now=0.0)
        assert gate.armed
    else:
        with pytest.raises(PermissionError) as why:
            gate.arm(state, now=0.0)
        assert not gate.armed
        text = str(why.value)
        assert ("电量" in text) if battery < 15 else ("不在可行走状态" in text and "故障" not in text)
        if code == 777:
            assert "error_code=777" in text and "未知编号" in text


def test_standing_down_while_walking_stops_and_disarms_and_shows_the_raw_code():
    nav, robot, gate = make()
    nav.step()
    assert robot.moves == 1
    robot.error, robot.height = 2006, 0.25
    out = nav.step()
    assert out["sent"] == [0.0, 0.0, 0.0] and not gate.armed and robot.stops == 1
    assert "error_code=2006 正在趴下" in gate.tripped and "机器人错误码" not in gate.tripped


def test_low_battery_stops_a_walking_robot_and_the_extra_walk_states_are_configurable():
    nav, robot, gate = make()
    nav.step()
    robot.battery = 7
    nav.step()
    assert not gate.armed and "趴下充电" in gate.tripped
    gate = SafetyGate(allow_walk=True, walk_states=frozenset({100, 1002}))
    gate.arm(RobotState(0.0, (0, 0, 0), (0.0, 0.0, 0.0), 1002, 0, 0.32, 80), now=0.0)
    assert gate.armed
    from go2_multifloor_real import parse_states
    assert parse_states("100, 1002") == frozenset({100, 1002})


def test_sources_without_a_motion_state_are_not_refused():
    """the simulation and replays of it report no error_code / body height / battery: nothing to check there"""
    gate = SafetyGate(allow_walk=True)
    gate.arm(RobotState(0.0, (0, 0, 0), (0.0, 0.0, 0.0)), now=0.0)
    assert gate.armed and gate.not_ready(RobotState(0.0, (0, 0, 0), (0.0, 0.0, 0.0))) == ""


class DepthGo2(FakeGo2):
    """a FakeGo2 with a depth camera: `seen` is what depth_scan returns (body-frame points, frame time) or None"""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.seen = None
        self.memory_asked = []

    def depth_scan(self, state=None, window=None, memory=True):
        self.memory_asked.append(memory)
        return None if self.seen is None else (self.seen(), self.t)


def test_depth_camera_guard_stops_for_what_it_sees_and_when_it_sees_nothing():
    from go2_depth import camera_guard

    robot = DepthGo2()
    nav, robot, gate = make(robot, depth_guard=camera_guard())
    out = run(nav, robot, seconds=3.0)
    assert out[-1]["obstacle"]["state"] == "blind" and out[-1]["obstacle"]["source"] == "depth"
    assert out[-1]["sent"][0] == 0.0 and "深度相机" in out[-1]["reason"]
    floor = np.column_stack([np.repeat(np.linspace(0.3, 1.5, 30), 10), np.tile(np.linspace(-0.4, 0.4, 10), 30),
                             np.full(300, -0.30)])
    robot.seen = lambda: floor
    out = run(nav, robot, seconds=robot.t + 4.0)
    assert out[-1]["sent"][0] > 0 and "obstacle" not in out[-1]
    box = np.column_stack([np.full(40, 0.45), np.repeat(np.linspace(-0.1, 0.1, 8), 5), np.tile(np.linspace(-0.2, 0.0, 5), 8)])
    robot.seen = lambda: np.vstack([floor, box])
    out = run(nav, robot, seconds=robot.t + 0.5)
    o = out[-1]["obstacle"]
    assert o["state"] == "stop" and o["source"] == "depth" and o["kind"] == "obstacle"
    assert out[-1]["sent"][0] == 0.0 and out[-1]["sent"][2] == 0.0 and out[-1]["reason"].startswith("相机：")


def test_without_a_depth_guard_the_depth_scan_is_not_used():
    robot = DepthGo2()
    nav, robot, _ = make(robot)
    out = run(nav, robot, seconds=2.0)
    assert out[-1]["sent"][0] > 0 and "obstacle" not in out[-1]


def test_go2robot_sets_what_its_callbacks_use_before_it_subscribes():
    """DDS callbacks start the moment their subscriber is Init()ed: an attribute assigned after that raises in the
    callback and nothing arrives (2026-11-27: odom_added, the robot state was lost). Checked on the source: every
    self.<name> a callback reads is assigned before that callback's own .Init(self._on_...)."""
    import inspect
    import re

    from go2_multifloor_real import Go2Robot

    init = inspect.getsource(Go2Robot.__init__)
    for name in ("_on_state", "_on_cloud", "_on_lowstate"):
        sub = init.index(f".Init(self.{name}")
        before = init[:sub]
        assigned = set()
        for lhs in re.findall(r"^\s*((?:self\.\w+\s*,\s*)*self\.\w+)\s*=", before, re.M):
            assigned |= set(re.findall(r"self\.(\w+)", lhs))
        body = inspect.getsource(getattr(Go2Robot, name))
        used = set(re.findall(r"self\.(\w+)", body)) - set(dir(Go2Robot))
        late = used - assigned - {"state", "battery"}           # written by the callbacks themselves
        assert not late, f"{name} uses {late} before they are set"


def test_the_d435i_reports_no_drops_unless_asked_the_lidar_still_does(tmp_path):
    import argparse

    from go2_multifloor_real import add_depth_args, make_depth

    p = argparse.ArgumentParser()
    add_depth_args(p)
    p.add_argument("--body-height", type=float, default=0.30)
    p.add_argument("--no-drop-check", action="store_true")
    stop = __import__("threading").Event()
    stop.set()                                                # the feed thread ends at once
    for argv, want in ([], False), (["--depth-drop-check"], True), (["--depth-drop-check", "--no-drop-check"], False):
        a = p.parse_args(["--depth-url", "http://127.0.0.1:9"] + argv)
        _, guard = make_depth(a, stop)
        assert guard.drop_check is want


def _turn_only(nav, wz=0.5):
    """the follower asks for a turn on the spot (vx = 0) on the current floor segment"""
    real = nav.follower.update

    def update(pose, now):
        c = real(pose, now)
        return Command(vx=0.0, vy=0.0, wz=wz, mode="walk", gait="walk", floor=c.floor, segment=c.segment,
                       progress=c.progress)
    nav.follower.update = update


def test_a_blind_guard_stops_turns_on_the_spot_too():
    from go2_depth import camera_guard

    robot = DepthGo2()
    nav, robot, gate = make(robot, depth_guard=camera_guard())
    _turn_only(nav)
    outs = run(nav, robot, seconds=1.0)                       # the camera sends nothing: blind
    assert all(o["obstacle"]["state"] == "blind" for o in outs)
    assert all(o["sent"] == [0.0, 0.0, 0.0] for o in outs) and robot.moves == 0
    assert outs[-1]["wanted"][2] == 0.5


def test_a_turn_in_front_of_an_obstacle_is_checked_against_the_swept_body():
    from go2_depth import camera_guard

    floor = np.column_stack([np.repeat(np.linspace(0.3, 1.5, 30), 10), np.tile(np.linspace(-0.4, 0.4, 10), 30),
                             np.full(300, -0.30)])
    box = np.column_stack([np.full(40, 0.45), np.repeat(np.linspace(-0.1, 0.1, 8), 5),
                           np.tile(np.linspace(-0.2, 0.0, 5), 8)])
    side = np.column_stack([np.repeat(np.linspace(0.1, 0.3, 8), 5), np.full(40, 0.24),
                            np.tile(np.linspace(-0.2, 0.0, 5), 8)])    # beside the front left corner
    for extra, may_turn in ((None, True), (side, False)):
        robot = DepthGo2()
        robot.seen = (lambda e: lambda: np.vstack([floor, box] + ([] if e is None else [e])))(extra)
        nav, robot, gate = make(robot, depth_guard=camera_guard(), detour=False)
        _turn_only(nav)
        out = run(nav, robot, seconds=0.5)[-1]
        assert out["obstacle"]["state"] == "stop"
        if may_turn:
            assert out["sent"] == [0.0, 0.0, 0.5] and "sweep" not in out
        else:
            assert out["sent"] == [0.0, 0.0, 0.0] and out["sweep"]


def test_arm_is_refused_without_a_robot_state_or_with_a_stale_one():
    gate = SafetyGate(allow_walk=True)
    with pytest.raises(PermissionError, match="没有机器人状态"):
        gate.arm(None)
    state = RobotState(10.0, (0, 0, 0), (0.0, 0.0, 0.0), 100, 0, 0.32, 80)
    with pytest.raises(PermissionError, match="未更新"):
        gate.arm(state, now=10.0 + gate.stale_s + 0.1)
    assert not gate.armed
    gate.arm(state, now=10.0 + gate.stale_s - 0.1)
    assert gate.armed


class SdkCalls:
    """a SportClient / ObstaclesAvoidClient stand-in: records calls, answers from `codes` (name -> code or callable)"""

    def __init__(self, log, codes=None):
        self.log, self.codes = log, codes or {}

    def __getattr__(self, name):
        def call(*args):
            self.log.append((name,) + args)
            got = self.codes.get(name, 0)
            return got(*args) if callable(got) else got
        return call


def bare_go2(sport=None, stopper=None, avoid=None, stairs_gait="default", builtin_avoid="stairs"):
    from go2_multifloor_real import Go2Robot

    robot = Go2Robot.__new__(Go2Robot)
    log = []
    robot.__dict__.update(sport=SdkCalls(log, sport), stopper=SdkCalls(log, stopper), avoid=SdkCalls(log, avoid),
                          stairs_gait=stairs_gait, builtin_avoid=builtin_avoid, avoid_was_on=None,
                          stairs_engaged=False, stop_failure="",
                          gait_failure="")
    return robot, log


def test_go2_stop_sends_move_zero_first_and_stopmove_until_acknowledged_within_a_bound():
    import time

    robot, log = bare_go2()
    assert robot.stop() and log == [("Move", 0.0, 0.0, 0.0), ("StopMove",)] and robot.stop_failure == ""
    answers = iter([3104, 0])                                   # the first StopMove times out, the second is answered
    robot, log = bare_go2(stopper={"StopMove": lambda: next(answers)})
    assert robot.stop() and [c[0] for c in log] == ["Move", "StopMove", "StopMove"]

    def slow():                                                 # never answered: each call waits out its timeout
        time.sleep(robot.STOP_TIMEOUT_S)
        return 3104
    robot, log = bare_go2(stopper={"StopMove": slow})
    t0 = time.monotonic()
    assert not robot.stop()
    assert time.monotonic() - t0 <= robot.STOP_BUDGET_S + 0.1 and "3104" in robot.stop_failure
    robot, log = bare_go2(sport={"Move": lambda *a: 1 / 0})     # Move raising must not skip StopMove
    assert robot.stop() and log[-1] == ("StopMove",)


def test_go2_restore_gait_undoes_the_stairs_settings():
    # avoidance was on: off for the stairs, on again after; ClassicWalk off again
    robot, log = bare_go2(avoid={"SwitchGet": (0, True)}, stairs_gait="classic")
    assert robot.restore_gait() == "" and log == []             # never touched: nothing sent
    robot.set_gait("stairs")
    assert ("SwitchSet", False) in log and ("ClassicWalk", True) in log
    del log[:]
    assert robot.set_gait("walk") == "" and log == [("ClassicWalk", False), ("SwitchSet", True)]
    assert not robot.stairs_engaged
    # SwitchGet failed: the state before is unknown, avoidance is switched ON
    robot, log = bare_go2(avoid={"SwitchGet": (3104, None)})
    robot.set_gait("stairs")
    del log[:]
    assert robot.restore_gait() == "" and log == [("SwitchSet", True)]
    # it was off before: left off
    robot, log = bare_go2(avoid={"SwitchGet": (0, False)})
    robot.set_gait("stairs")
    del log[:]
    assert robot.restore_gait() == "" and log == []
    # a failed restore is reported, kept, and tried again
    codes = {"SwitchGet": (0, True), "SwitchSet": 3104}
    robot, log = bare_go2(avoid=codes)
    robot.set_gait("stairs")
    assert "SwitchSet(True) 返回 3104" in robot.restore_gait() and robot.stairs_engaged and robot.gait_failure
    codes["SwitchSet"] = 0
    assert robot.restore_gait() == "" and not robot.stairs_engaged and robot.gait_failure == ""


def test_navigator_restore_gait_resets_its_gait_and_never_sends_in_a_dry_run():
    class GaitGo2(FakeGo2):
        restores = 0

        def restore_gait(self):
            self.restores += 1
            return ""
    nav, robot, gate = make(GaitGo2())
    nav.gait = "stairs"
    assert nav.restore_gait() == "" and robot.restores == 1 and nav.gait == "walk"
    nav, robot, gate = make(GaitGo2(), allow_walk=False, armed=False)
    assert nav.restore_gait() == "" and robot.restores == 0


def _walk_and_turn(nav, vx=0.4, wz=-0.5):
    """the follower asks to walk on while turning (a corner of the route just ahead)"""
    real = nav.follower.update

    def update(pose, now):
        c = real(pose, now)
        return Command(vx=vx, vy=0.0, wz=wz, mode="walk", gait="walk", floor=c.floor, segment=c.segment,
                       progress=c.progress)
    nav.follower.update = update


def test_stopped_by_a_post_off_centre_the_robot_turns_away_from_it_not_towards_it():
    """2026-11-30, F1 door: the approach cut the corner, the robot faced the left door post 0.7 m ahead and stood
    still 20 s, though the route turned right, away from the post. It may now turn away on the spot (swept body
    checked); towards the post, or in front of something in the middle (a person), it still stands still."""
    from go2_depth import camera_guard

    floor = np.column_stack([np.repeat(np.linspace(0.3, 1.5, 30), 10), np.tile(np.linspace(-0.4, 0.4, 10), 30),
                             np.full(300, -0.30)])
    post = lambda y0: np.column_stack([np.full(40, 0.6), np.repeat(np.linspace(y0, y0 + 0.1, 8), 5),
                                       np.tile(np.linspace(-0.2, 0.0, 5), 8)])
    beside = np.column_stack([np.repeat(np.linspace(0.28, 0.36, 8), 5), np.full(40, -0.24),
                              np.tile(np.linspace(-0.2, 0.0, 5), 8)])    # by the nose on the right: a right turn
    # swings the front corner into it. Nearer than the guard's `near`: only the swept-body check sees it
    cases = [(post(0.1), -0.5, [0.0, 0.0, -0.5]),      # post on the left, route turns right: turn
             (post(0.1), 0.5, [0.0, 0.0, 0.0]),        # turning towards it: no
             (post(-0.05), -0.5, [0.0, 0.0, 0.0]),     # in the middle: no
             (np.vstack([post(0.1), beside]), -0.5, [0.0, 0.0, 0.0])]   # the swept body would hit: no
    for extra, wz, want in cases:
        robot = DepthGo2()
        robot.seen = (lambda e: lambda: np.vstack([floor, e]))(extra)
        nav, robot, gate = make(robot, depth_guard=camera_guard(), detour=False)
        _walk_and_turn(nav, wz=wz)
        out = run(nav, robot, seconds=0.5)[-1]
        assert out["obstacle"]["state"] == "stop" and out["obstacle"]["kind"] == "obstacle"
        assert out["sent"] == want, (wz, out)


def test_a_robot_held_by_an_obstacle_says_so_in_its_output():
    """2026-12-02: out["held"] marks forward motion held back by an obstacle (go2_voice.ObstacleCalls speaks it)"""
    from go2_depth import camera_guard

    floor = np.column_stack([np.repeat(np.linspace(0.3, 1.5, 30), 10), np.tile(np.linspace(-0.4, 0.4, 10), 30),
                             np.full(300, -0.30)])
    person = np.column_stack([np.full(40, 0.6), np.repeat(np.linspace(-0.05, 0.05, 8), 5),
                              np.tile(np.linspace(-0.2, 0.0, 5), 8)])
    for seen, held in ((np.vstack([floor, person]), True), (floor, False)):
        robot = DepthGo2()
        robot.seen = (lambda e: lambda: e)(seen)
        nav, robot, gate = make(robot, depth_guard=camera_guard(), detour=False)
        _walk_and_turn(nav, wz=0.0)
        out = run(nav, robot, seconds=0.5)[-1]
        assert out.get("held", False) is held, out


def test_on_stairs_the_depth_memory_is_not_used_and_a_held_robot_does_not_fault():
    """2026-11-30, first real stair climb: remembered step faces stopped the robot "0.22 m" ahead on the first step
    and the stall check then faulted it. Next to and on stairs the navigator asks for the newest depth frame only,
    and while a guard holds the robot back the follower's stall timer does not run."""
    from go2_depth import camera_guard

    floor = np.column_stack([np.repeat(np.linspace(0.3, 1.5, 30), 10), np.tile(np.linspace(-0.4, 0.4, 10), 30),
                             np.full(300, -0.30)])
    robot = DepthGo2()
    robot.seen = lambda: floor
    nav, robot, gate = make(robot, depth_guard=camera_guard(), detour=False)
    modes, held, asked = [], {"n": 0}, []

    def each(out):
        modes.append(out["mode"])
        if robot.memory_asked:                                  # what this step asked the camera for
            asked.append((out["mode"], robot.memory_asked.pop()))
            robot.memory_asked.clear()
        if out["mode"] == "stairs" and held["n"] < 100:          # a person on the stairs for 5 s: stop, no fault
            held["n"] += 1
            robot.seen = lambda: np.vstack([floor, np.column_stack([np.full(80, 0.6), np.repeat(
                np.linspace(-0.1, 0.1, 8), 10), np.tile(np.linspace(0.0, 0.9, 10), 8)])])   # tall: on the slope
        else:
            robot.seen = lambda: floor
    outs = run(nav, robot, each=each)
    assert "stairs" in modes and held["n"] == 100
    stops = sum(1 for o in outs if o["mode"] == "stairs" and (o.get("obstacle") or {}).get("state") == "stop")
    assert stops > 60                                           # the guard did hold it, longer than stall_s
    assert outs[-1]["mode"] == "done", outs[-1]["reason"]
    assert sum(1 for mode, _ in asked if mode == "stairs") > 50
    assert all(m is False for mode, m in asked if mode == "stairs")
    assert any(m is True for mode, m in asked if mode == "walk")


def test_builtin_avoidance_can_stay_off_for_good():
    """--builtin-avoid off (the default since 2026-11-30): switched off at start and read back, kept off on and
    after the stairs (never SwitchSet(True)); a failure is reported"""
    robot, log = bare_go2(avoid={"SwitchGet": (0, False)}, builtin_avoid="off")
    assert robot.builtin_avoid_off() == "" and log == [("SwitchSet", False), ("SwitchGet",)]
    del log[:]
    robot.set_gait("stairs")
    assert ("SwitchGet",) not in log and ("SwitchSet", False) in log
    del log[:]
    assert robot.set_gait("walk") == "" and ("SwitchSet", True) not in log and not robot.stairs_engaged
    robot, log = bare_go2(avoid={"SwitchGet": (0, True)}, builtin_avoid="off")     # still on after SwitchSet
    assert "避障 True" in robot.builtin_avoid_off() and robot.gait_failure
    robot, log = bare_go2(avoid={"SwitchSet": 3104}, builtin_avoid="off")
    assert "3104" in robot.builtin_avoid_off()


def test_on_stairs_a_lower_body_is_not_lying_down():
    """2026-11-30: climbing the first steps (pitch -19 deg) the Go2 reported a body height of 0.23 m and the 0.25 m
    "lying down" check stopped it. On stairs (and stairs_grace_s after) the limit is 0.15 m; lying (~0.07 m) and
    a low body on the flat still stop."""
    def state(h, t=10.0):
        return RobotState(t, (0, 0, 0), (0.0, math.radians(-19), 0.0), 100, 0, h, 80)

    stairs = Command(vx=0.3, mode="stairs", gait="stairs")
    walk = Command(vx=0.3, mode="walk", gait="walk")
    for cmd, h, moves in ((stairs, 0.22, True), (stairs, 0.10, False), (walk, 0.22, False)):
        gate = SafetyGate(allow_walk=True, allow_stairs=True)
        gate.arm()
        sent = gate.filter(cmd, state(h), 10.0)
        assert (sent[0] > 0) is moves, (cmd.mode, h, gate.reason)
        if not moves:
            assert "机身高" in gate.reason
    gate = SafetyGate(allow_walk=True, allow_stairs=True)       # just off the stairs: still the stairs limit
    gate.arm()
    gate.filter(stairs, state(0.30), 10.0)
    assert gate.filter(walk, state(0.22, 11.0), 11.0)[0] > 0
    late = 10.0 + gate.stairs_grace_s + 0.1
    assert gate.filter(walk, state(0.22, late), late)[0] == 0 and "机身高" in gate.reason


def test_go2_reports_what_arrives_from_the_lidar():
    """for the log: when the guard says the lidar is blind, was nothing sent, were clouds empty, or not placed?"""
    from go2_lidar import CloudBuffer
    from go2_multifloor_real import Go2Robot

    robot = Go2Robot.__new__(Go2Robot)
    robot.__dict__.update(lock=__import__("threading").Lock(), cloud_last=None, buffer=CloudBuffer())
    assert robot.lidar_arrivals() == {"age_s": None, "points": None, "placed": 0, "dropped": 0}
    robot.buffer.add_cloud(None, 1.0, np.zeros((5, 3)))     # no odometry yet: dropped
    robot.cloud_last = (__import__("time").monotonic(), 0)  # and the newest came empty
    info = robot.lidar_arrivals()
    assert info["dropped"] == 1 and info["points"] == 0 and 0 <= info["age_s"] < 1.0


def test_on_stairs_the_navigator_frees_the_height_of_3d_matches():
    """the navigator asks scan3d for free_z exactly while it follows a connector"""
    from go2_depth import camera_guard

    floor = np.column_stack([np.repeat(np.linspace(0.3, 1.5, 30), 10), np.tile(np.linspace(-0.4, 0.4, 10), 30),
                             np.full(300, -0.30)])
    class LidarGo2(DepthGo2):
        def scan(self, state=None, window=1.0):
            return floor, self.t

    robot = LidarGo2()
    robot.seen = lambda: floor
    nav, robot, gate = make(robot, depth_guard=camera_guard(), detour=False)
    asked = []
    nav.localizer.can_match3d = lambda: True

    def scan3d(points, body_height=0.30, free_z=False):
        f = nav.follower
        asked.append((f.segments[f.seg]["type"], free_z))
        from multifloor_localize import Match
        return Match(False, why="stand-in")
    nav.localizer.scan3d = scan3d
    run(nav, robot)
    on = {t for t, z in asked if z}
    off = {t for t, z in asked if not z}
    assert on == {"connector"} and "connector" not in off, (on, off)


def _stairs_scans(answer):
    """a navigator on the demo route whose 3D matches on the stairs are answer(nav) (a Match); off the stairs none"""
    from go2_depth import camera_guard
    from multifloor_localize import Match

    floor = np.column_stack([np.repeat(np.linspace(0.3, 1.5, 30), 10), np.tile(np.linspace(-0.4, 0.4, 10), 30),
                             np.full(300, -0.30)])

    class LidarGo2(DepthGo2):
        def scan(self, state=None, window=1.0):
            return floor, self.t

    robot = LidarGo2()
    robot.seen = lambda: floor
    nav, robot, gate = make(robot, depth_guard=camera_guard(), detour=False)
    nav.localizer.can_match3d = lambda: True

    def scan3d(points, body_height=0.30, free_z=False):
        if not free_z:
            return Match(False, why="stand-in")
        return answer(nav)
    nav.localizer.scan3d = scan3d
    return nav, robot, gate


def _good(nav):
    from multifloor_localize import Match
    p = nav.pose
    return Match(True, p.x, p.y, p.yaw, z=nav._stairs_height(p.x, p.y) + nav.body_height)


def _refused(nav):
    from multifloor_localize import Match
    return Match(False, nav.pose.x + 0.8, nav.pose.y, nav.pose.yaw, shift=0.8,
                 why="水平修正量 0.80 m 超过里程计可能的漂移 0.40 m")


def test_on_stairs_an_untrusted_pose_holds_the_robot_until_a_match_is_accepted():
    """2026-12-01: going down, every 3D match for 12 s asked to move the pose 0.25 -> 1.2 m and was refused; the
    robot went on (and turned) on a pose ~1.1 m behind it and rolled over. Now 3 such refusals in a row on the
    stairs: stand still (no step, no turn) until a match is accepted, then go on."""
    phase = {"bad": False, "scans": 0}

    def answer(nav):
        f = nav.follower
        if f.idx > 20 and phase["scans"] < 5:
            phase["scans"] += 1
            return _refused(nav)
        return _good(nav)

    nav, robot, gate = _stairs_scans(answer)
    outs = run(nav, robot)
    held = [o for o in outs if "定位不可信" in (o.get("reason") or "")]
    assert held and all(o["sent"] == [0.0, 0.0, 0.0] for o in held)
    assert nav.follower.finished and not nav.follower.fault and gate.armed, outs[-1].get("reason")
    assert nav.stairs_loc_since is None                                 # trusted again


def test_on_stairs_a_pose_that_stays_untrusted_disarms():
    def answer(nav):
        return _refused(nav) if nav.follower.idx > 20 else _good(nav)

    nav, robot, gate = _stairs_scans(answer)
    outs = run(nav, robot, seconds=200)
    assert not gate.armed and "楼梯上定位" in gate.tripped
    stopped = next(i for i, o in enumerate(outs) if "定位不可信" in (o.get("reason") or ""))
    assert outs[-1]["t"] - outs[stopped]["t"] > 15.0
    assert all(o["sent"] == [0.0, 0.0, 0.0] for o in outs[stopped:])


def test_refusals_that_are_not_about_the_size_of_the_correction_do_not_hold_the_robot():
    from multifloor_localize import Match

    def answer(nav):
        return Match(False, why="只有 30% 的点落在地图上")

    nav, robot, gate = _stairs_scans(answer)
    outs = run(nav, robot)
    assert nav.follower.finished and gate.armed
    assert not any("定位不可信" in (o.get("reason") or "") for o in outs)


def test_real_follower_turns_slowly_on_the_steps():
    """REAL_FOLLOWER limits the turn on the steps to 0.12 rad/s (2026-12-01: 0.3 rad/s going down rolled the Go2
    over); the demo route still finishes"""
    nav, robot, _ = make()
    wz_on_steps = []

    def each(out):
        f = nav.follower
        if f is not None and not f.finished and f.segments[f.seg]["type"] == "connector" and out.get("mode") == "stairs" \
                and f._on_steps(f.paths[f.seg]):
            wz_on_steps.append(abs(out["wanted"][2]))
    run(nav, robot, each=each)
    assert nav.follower.finished and wz_on_steps and max(wz_on_steps) <= 0.12 + 1e-9


def test_every_step_reports_the_robots_motion_state():
    """2026-12-01: the Go2 stood still on the stairs for 33 s under Move commands and the log could not tell its
    motion state; every step's output (one line of the service log) now carries error_code"""
    nav, robot, gate = make()
    robot.error = 1091
    out = nav.step()
    assert out["error_code"] == 1091
    robot.error = 100
    outs = run(nav, robot, seconds=5.0)
    assert outs and all(o["error_code"] == 100 for o in outs)


# ------------------------------------------------------------------ down the stairs backwards (--stairs-down backward)
def _block(x):
    """a person-sized lump of lidar points 0.6 m ahead (x > 0) or behind (x < 0), in the levelled body frame"""
    g = np.mgrid[-0.05:0.05:4j, -0.15:0.15:6j, -0.1:0.4:6j].reshape(3, -1).T
    return g + np.array([x, 0.0, 0.0])


def _ground():
    """level floor 1.5 m around the robot, 0.30 m below the lidar frame"""
    g = np.mgrid[-1.5:1.5:31j, -0.5:0.5:11j].reshape(2, -1).T
    return np.column_stack([g, np.full(len(g), -0.30)])


def test_backing_the_lidar_guard_looks_behind_and_the_depth_camera_is_left_out():
    from go2_depth import camera_guard

    class LidarGo2(DepthGo2):
        pts = np.zeros((0, 3))

        def scan(self, state=None, window=1.0):
            return self.pts, self.t

    robot = LidarGo2()
    nav, robot, _ = make(robot, depth_guard=camera_guard(), detour=False)
    nav.step()
    state = robot.read()
    for where, vx, want in ((-0.6, -0.15, "stop"), (0.6, -0.15, "clear"), (0.6, 0.3, "stop"), (-0.6, 0.3, "clear")):
        robot.pts = np.vstack([_ground(), _block(where)])
        lidar = nav._obstacle(state, robot.t, Command(vx=vx, mode="stairs"))
        assert nav.answers[0].state == want, (where, vx, nav.answers[0])
        sources = [a.source for a in nav.answers]
        assert sources == (["lidar"] if vx < 0 else ["lidar", "depth"])    # the camera (no frames) is not asked backing
        if vx < 0:
            assert lidar.state == want                                     # so its silence does not stop the robot


def _down_backwards(robot):
    gate = SafetyGate(allow_walk=True, allow_stairs=True)
    gate.arm()
    demo = build_demo()[0]
    nav = Navigator(robot, demo, ("F3", [1.3, 2.0], 0.0), ("F1", [1.5, 6.5]), gate, clock=lambda: robot.t,
                    stair_down_facing="backward", detour=False)
    return nav, gate


def test_down_two_flights_backwards():
    robot = FakeGo2()
    robot.z = 6.2
    nav, gate = _down_backwards(robot)
    outs = run(nav, robot)
    assert nav.follower.finished and not nav.follower.fault and gate.armed, outs[-1].get("reason")
    stairs = [o for o in outs if o.get("mode") == "stairs"]
    assert stairs and all(o["sent"][0] <= 0 for o in stairs) and min(o["sent"][0] for o in stairs) >= -0.15 - 1e-9
    assert all(o["sent"][0] >= 0 for o in outs if o.get("mode") == "walk")


def test_backing_down_stops_for_someone_behind_and_goes_on_when_they_leave():
    class LidarGo2(FakeGo2):
        blocked = False

        def scan(self, state=None, window=1.0):
            ground = _ground()
            return (np.vstack([ground, _block(-0.6)]) if self.blocked else ground), self.t

    robot = LidarGo2()
    robot.z = 6.2
    nav, gate = _down_backwards(robot)
    nav.relocalize = False
    outs = []
    while robot.t < 600 and not (nav.follower and nav.follower.segments[nav.follower.seg]["type"] == "connector"
                                  and nav.follower.idx > 30):
        outs.append(nav.step())
        robot.advance(0.05, nav)
    robot.blocked = True
    held = []
    for _ in range(100):                                     # 5 s with someone 0.6 m behind
        held.append(nav.step())
        robot.advance(0.05, nav)
    assert all(o["sent"][0] == 0.0 for o in held[2:]) and gate.armed
    robot.blocked = False
    outs = run(nav, robot)
    assert nav.follower.finished and not nav.follower.fault, outs[-1].get("reason")


class StuckOnStairsGo2(FakeGo2):
    """2026-12-02 on the real Go2: partway up a flight it stood still under Move commands (motion state 100, no
    stepping). Here: from progress 20 % of the first flight it ignores Move until recover() (StopMove +
    BalanceStand) was called; `heals` False: not even then"""

    def __init__(self, heals=True, **kw):
        super().__init__(**kw)
        self.heals, self.recovers, self.stuck = heals, 0, None

    def move(self, vx, vy, wz):
        super().move(vx, vy, wz)
        f = self.nav.follower
        on_flight = f.segments[f.seg]["type"] == "connector" and f.seg == 1
        if self.stuck is None and on_flight and f.idx > 0.2 * len(f.paths[f.seg]):
            self.stuck = True
        if self.stuck:
            self.cmd = (0.0, 0.0, 0.0)

    def recover(self):
        self.recovers += 1
        if self.heals:
            self.stuck = False
        return ""


@pytest.mark.parametrize("heals", [True, False])
def test_stuck_on_the_stairs_restands_once_then_faults(heals):
    robot = StuckOnStairsGo2(heals=heals)
    nav, robot, gate = make(robot)
    robot.nav = nav
    outs = run(nav, robot, seconds=900.0)
    assert robot.stuck is not None                              # it did get stuck
    assert robot.recovers == 1                                  # one re-stand, only once
    assert any(o["mode"] == "recover" and o["sent"] == [0.0, 0.0, 0.0] for o in outs)
    assert any("重新站稳" in n for n in nav.notes) or any("重新站稳" in str(o.get("message")) for o in outs)
    if heals:
        assert nav.follower.finished and not nav.follower.fault
    else:
        assert "停滞" in (nav.follower.fault or "") and not gate.armed


def test_recover_is_not_sent_unarmed():
    """a dry run never calls the robot's recover (it changes nothing that is not asked for)"""
    robot = StuckOnStairsGo2()
    nav, robot, gate = make(robot, armed=False, allow_walk=False)
    robot.nav = nav
    from multifloor_nav import Command as C
    nav._recover(C(mode="recover"))
    assert robot.recovers == 0


def test_go2_move_counts_failed_sends_and_recover_restands_on_the_short_client():
    robot, log = bare_go2()
    assert robot.move(0.3, 0.0, 0.1) == 0 and robot.move_sent == 1 and getattr(robot, "move_failed", 0) == 0
    robot, log = bare_go2(sport={"Move": 3102})
    robot.move(0.3, 0.0, 0.1)
    robot.move(0.3, 0.0, 0.1)
    assert robot.move_failed == 2 and "3102" in robot.move_last_failure
    robot, log = bare_go2()
    assert robot.recover() == "" and log == [("StopMove",), ("BalanceStand",)]
    robot, log = bare_go2(stopper={"BalanceStand": 3104})
    assert "BalanceStand 返回 3104" in robot.recover()


def test_stairs_zone_is_the_connector_and_a_metre_either_side():
    nav, robot, gate = make()
    f = nav.follower
    riser = nav.building.connectors[f.segments[1]["connector"]].riser
    assert nav._stairs_zone() is None                                        # the start, far from the stairs
    f.seg, f.idx = 0, len(f.paths[0]) - 5                                   # just before the first flight
    assert nav._stairs_zone() == pytest.approx(riser)
    f.seg, f.idx = 1, 10
    assert nav._stairs_zone() == pytest.approx(riser)
    f.seg, f.idx = 4, len(f.paths[4]) // 2                                  # the middle of F3 (F2 is 1.5 m: all zone)
    assert nav._stairs_zone() is None
    f.seg, f.idx = 4, 3                                                     # just off the second flight
    assert nav._stairs_zone() == pytest.approx(riser)


def _knocked_lidar(settle_s):
    """the demo climb; on the stairs the lidar stops for 3 s (knocked by a step), and for 1.8 s after it is back
    every 3D match measures the ground 0.5 m below the route (2026-12-02, real Go2: 0.35 m below, three in a row)"""
    from multifloor_localize import Match
    clock = {"start": None}

    def since():
        return None if clock["start"] is None else robot.t - clock["start"]

    def answer(nav):
        s = since()
        if s is not None and 3.0 <= s < 4.8:
            p = nav.pose
            return Match(True, p.x, p.y, p.yaw, z=nav._stairs_height(p.x, p.y) + nav.body_height - 0.5)
        return _good(nav)

    nav, robot, gate = _stairs_scans(answer)
    nav.lidar_settle_s = settle_s

    def arrivals():
        f = nav.follower
        if clock["start"] is None and f is not None and not f.finished and \
                f.segments[f.seg]["type"] == "connector" and f.idx > 20:
            clock["start"] = robot.t
        s = since()
        return {"age_s": round(s, 2) if s is not None and s < 3.0 else 0.05, "points": 900, "placed": 0, "dropped": 0}
    robot.lidar_arrivals = arrivals
    outs = run(nav, robot, seconds=300.0)
    return nav, gate, outs, clock


def test_after_a_lidar_dropout_its_first_clouds_are_not_matched():
    nav, gate, outs, clock = _knocked_lidar(0.0)                       # matched at once: the height check trips
    assert clock["start"] is not None
    assert "高度与路线不符" in (gate.tripped or "")
    nav, gate, outs, clock = _knocked_lidar(1.5)
    assert clock["start"] is not None and not gate.tripped and nav.finished()
    notes = [n for o in outs for n in o.get("notes", [])] + nav.take_notes()
    assert any("雷达中断" in n and "不用于定位" in n for n in notes) or nav.lidar_back_at > 0
