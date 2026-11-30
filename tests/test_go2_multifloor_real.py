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


def test_height_drift_is_removed_at_every_floor():
    nav, robot, _ = make(robot=FakeGo2(z_drift=0.08))                  # odometry gains 8 cm per metre climbed
    outs = run(nav, robot)
    assert nav.follower.finished
    removed = [o["z_drift_removed"] for o in outs if "z_drift_removed" in o]
    assert removed == pytest.approx([0.24, 0.24], abs=0.03)           # 3 m per storey, not 0.48 m at the top
    assert abs(outs[-1]["pose"][2] - 6.0) < 0.05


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
        robot.roll = math.radians(30)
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

    def depth_scan(self, state=None, window=None):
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


def bare_go2(sport=None, stopper=None, avoid=None, stairs_gait="default"):
    from go2_multifloor_real import Go2Robot

    robot = Go2Robot.__new__(Go2Robot)
    log = []
    robot.__dict__.update(sport=SdkCalls(log, sport), stopper=SdkCalls(log, stopper), avoid=SdkCalls(log, avoid),
                          stairs_gait=stairs_gait, avoid_was_on=None, stairs_engaged=False, stop_failure="",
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
