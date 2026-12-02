"""Lidar relocalization on a floor's wall grid, and the real-robot navigator using it against drifting odometry."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/local"))
from go2_multifloor_real import Navigator, RobotState, SafetyGate, horizontal_slice, rotation  # noqa: E402
from multifloor_localize import ScanMatcher  # noqa: E402,F811
from multifloor_demo import build_demo  # noqa: E402
from multifloor_localize import CloudMatcher, Localizer, ScanMatcher  # noqa: E402
from multifloor_nav import Pose, wrap  # noqa: E402


@pytest.fixture(scope="module")
def demo():
    return build_demo()[0]


def cast(floor, x, y, yaw, rays=180, max_range=10.0, noise=0.0, seed=0):
    """a horizontal scan from (x, y, yaw) by marching through the wall grid; points in the body frame"""
    rng = np.random.default_rng(seed)
    steps = np.arange(0.2, max_range, 0.02)
    pts = []
    for a in np.linspace(-math.pi, math.pi, rays, endpoint=False):
        px, py = x + steps * math.cos(yaw + a), y + steps * math.sin(yaw + a)
        i = np.rint((px - floor.origin[0]) / floor.resolution).astype(int)
        j = np.rint((py - floor.origin[1]) / floor.resolution).astype(int)
        inside = (i >= 0) & (i < floor.walls.shape[0]) & (j >= 0) & (j < floor.walls.shape[1])
        hit = np.flatnonzero(inside & floor.walls[np.clip(i, 0, floor.walls.shape[0] - 1), np.clip(j, 0, floor.walls.shape[1] - 1)])
        if len(hit):
            r = steps[hit[0]] + rng.normal(0, noise)
            pts.append([r * math.cos(a), r * math.sin(a)])
    return np.array(pts)


def test_demo_floors_have_wall_grids_that_differ_per_floor(demo):
    walls = [f.walls for f in demo.floors.values()]
    assert all(w is not None and w.any() for w in walls)
    assert (walls[0] != walls[1]).any() and (walls[1] != walls[2]).any()
    for f in demo.floors.values():
        assert not (f.walls & f.free).any()                       # nothing walkable inside a wall


@pytest.mark.parametrize("true, off", [((3.0, 6.0, 0.4), (0.3, -0.25, math.radians(8))),
                                        ((7.5, 4.0, -2.0), (-0.4, 0.2, math.radians(-12))),
                                        ((2.0, 2.0, 3.0), (0.0, 0.0, 0.0))])
def test_matcher_recovers_the_pose_from_a_wrong_guess(demo, true, off):
    floor = demo.floors["F1"]
    m = ScanMatcher(floor.walls, floor.origin, floor.resolution)
    scan = cast(floor, *true, noise=0.01)
    r = m.match(scan, Pose(true[0] + off[0], true[1] + off[1], 0.0, true[2] + off[2]))
    assert r.ok, r.why
    assert math.hypot(r.x - true[0], r.y - true[1]) < 0.06 and abs(wrap(r.yaw - true[2])) < math.radians(1.5)
    assert r.inliers > 0.9 and r.rms < 0.08


def test_matcher_refuses_instead_of_guessing(demo):
    f1, f3 = demo.floors["F1"], demo.floors["F3"]
    m = ScanMatcher(f1.walls, f1.origin, f1.resolution)
    scan = cast(f1, 3.0, 6.0, 0.4)
    assert not m.match(scan[:20], Pose(3.0, 6.0, 0.0, 0.4)).ok                    # too few points
    far = m.match(scan, Pose(6.0, 3.0, 0.0, 2.0))                                  # guess nowhere near
    assert not far.ok and far.why
    room = cast(f3, 1.5, 2.5, 0.0)                                                 # a scan of F3's closed room
    wrong_floor = m.match(room, Pose(1.5, 2.5, 0.0, 0.0))                          # matched against F1's walls
    assert not wrong_floor.ok
    rng = np.random.default_rng(1)
    assert not m.match(rng.uniform(-4, 4, (200, 2)), Pose(3.0, 6.0, 0.0, 0.4)).ok  # clutter that is not walls


def test_localizer_corrects_pose_and_height(demo):
    loc = Localizer(demo, "F1", [3.0, 6.0], 0.4)
    p = loc.update((10.0, 10.0, 0.3), 1.0)                         # arbitrary odometry frame
    assert (p.x, p.y, p.z) == pytest.approx((3.0, 6.0, 0.0)) and p.yaw == pytest.approx(0.4)
    # the robot is really 0.2 m further along x than its odometry says
    r = loc.scan(cast(demo.floors["F1"], 3.2, 6.0, 0.4), "F1")
    assert r.ok and loc.stats["accepted"] == 1
    p = loc.update((10.0, 10.0, 0.3), 1.0)
    assert (p.x, p.y) == pytest.approx((3.2, 6.0), abs=0.05)
    bad = loc.scan(np.zeros((0, 2)), "F1")
    assert not bad.ok and loc.stats["rejected"] == 1
    assert loc.update((10.0, 10.0, 0.3), 1.0).x == pytest.approx(p.x)          # a refused scan changes nothing
    loc.update((10.0, 10.0, 3.5), 1.0)
    assert loc.reached_floor("F2") == pytest.approx(0.2) and loc.update((10.0, 10.0, 3.5), 1.0).z == pytest.approx(3.0)
    assert not loc.can_match(None)


def stairwell(spacing=0.05):
    """a 3D point map: floor, a flight of 10 steps (0.15 x 0.28 m) up along +x, two side walls, an upper landing"""
    g = lambda a, b: np.arange(a, b + 1e-9, spacing)  # noqa: E731
    pts = [[x, y, 0.0] for x in g(-2, 0) for y in g(-1, 1)]
    for k in range(10):
        x0, z = k * 0.28, (k + 1) * 0.15
        pts += [[x0, y, zz] for y in g(-1, 1) for zz in g(z - 0.15, z)]                  # riser
        pts += [[x, y, z] for x in g(x0, x0 + 0.28) for y in g(-1, 1)]                    # tread
    pts += [[x, y, 1.5] for x in g(2.8, 4.5) for y in g(-1, 1)]
    pts += [[x, s, z] for x in g(-2, 4.5) for s in (-1.0, 1.0) for z in g(0, 3.0)]       # side walls
    pts += [[4.5, y, z] for y in g(-1, 1) for z in g(1.5, 3.0)]                          # end wall
    return np.array(pts)


def observe(cloud, x, y, z, yaw, reach=6.0, seed=0):
    """what a lidar at (x, y, z, yaw) sees of the map, in its levelled body frame, with 1 cm noise"""
    rng = np.random.default_rng(seed)
    near = cloud[np.linalg.norm(cloud - [x, y, z], axis=1) < reach]
    c, s = math.cos(yaw), math.sin(yaw)
    body = (near - [x, y, z]) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return body + rng.normal(0, 0.01, body.shape)


# includes a guess exactly one step up the flight (0.28 m on, 0.15 m higher), where the steps alone look the same:
# the floor below, the landing and the end wall tell it apart
@pytest.mark.parametrize("off", [(0.12, -0.08, 0.06, math.radians(4)), (-0.5, 0.1, 0.0, math.radians(-6)),
                                 (0.28, 0.0, 0.15, 0.0), (0.35, -0.2, 0.15, math.radians(8))])
def test_cloud_matcher_finds_x_y_z_and_yaw_on_the_stairs(off):
    cloud = stairwell()
    true = (1.2, 0.1, 0.75 + 0.4, 0.05)                         # halfway up the flight, base 0.4 m above the tread
    m = CloudMatcher(cloud)
    r = m.match(observe(cloud, *true), Pose(true[0] + off[0], true[1] + off[1], true[2] + off[2], true[3] + off[3]))
    assert r.ok, r.why
    assert math.hypot(r.x - true[0], r.y - true[1]) < 0.05 and abs(r.z - true[2]) < 0.03
    assert abs(wrap(r.yaw - true[3])) < math.radians(1.5)


def test_cloud_matcher_refuses_what_is_not_the_map():
    cloud = stairwell()
    m = CloudMatcher(cloud)
    rng = np.random.default_rng(2)
    assert not m.match(rng.uniform(-3, 3, (2000, 3)), Pose(1.2, 0.1, 1.15, 0.0)).ok      # clutter
    assert not m.match(observe(cloud, 1.2, 0.1, 1.15, 0.0)[:50], Pose(1.2, 0.1, 1.15, 0.0)).ok   # too few points


def test_localizer_uses_the_3d_map_for_position_and_height(demo):
    cloud = stairwell()

    from types import SimpleNamespace

    with_cloud = SimpleNamespace(floors=demo.floors, cloud=cloud)   # the demo floors with the stairwell as 3D map
    loc = Localizer(with_cloud, "F1", [1.1, 0.0], 0.0)
    assert loc.can_match3d() and not Localizer(demo, "F1", [1.1, 0.0], 0.0).can_match3d()
    loc.update((0.0, 0.0, 0.4), 0.0)                            # odometry: base 0.4 m above F1 (elevation 0)
    loc.update((0.0, 0.0, 1.08), 0.0)                           # it says 1.08 m: the base is really at 1.15
    r = loc.scan3d(observe(cloud, 1.2, 0.1, 1.15, 0.0), body_height=0.4)
    assert r.ok, r.why
    p = loc.update((0.0, 0.0, 1.08), 0.0)
    assert (p.x, p.y) == pytest.approx((1.2, 0.1), abs=0.05) and p.z == pytest.approx(1.15 - 0.4, abs=0.03)
    assert loc.stats["accepted3d"] == 1


def test_horizontal_slice_levels_the_cloud_and_drops_floor_and_ceiling():
    wall = np.array([[2.0, y, z] for y in (-0.5, 0.0, 0.5) for z in (-0.25, 0.0, 0.2, 0.8, 2.0)])   # z from the body
    floor_pts = np.array([[x, 0.0, -0.30] for x in (0.5, 1.0, 1.5)])
    cloud = np.vstack([wall, floor_pts])
    flat = horizontal_slice(cloud, 0.0, 0.0)
    assert len(flat) == 6 and np.allclose(flat[:, 0], 2.0)        # heights 0.30 and 0.50 above the floor only
    pitch = math.radians(8)
    tilted = cloud @ rotation(0.0, pitch)                           # the same world seen from a pitched body
    again = horizontal_slice(tilted, 0.0, pitch)
    assert len(again) == 6 and np.allclose(again[:, 0], 2.0, atol=1e-6)
    assert len(horizontal_slice(tilted, 0.0, 0.0)) != 6 or not np.allclose(horizontal_slice(tilted, 0.0, 0.0)[:, 0], 2.0, atol=1e-3)


class DriftingGo2:
    """true pose in the map + odometry that drifts in heading and distance; scan() ray-casts the true floor"""

    def __init__(self, building, yaw_per_m=math.radians(0.5), scale=0.03, lidar=True):
        self.b = building
        self.x, self.y, self.yaw, self.floor_z = 1.5, 6.5, 0.0, 0.0
        self.ox, self.oy, self.oz, self.oyaw = 40.0, -7.0, 0.31, 2.0
        self.yaw_per_m, self.scale, self.lidar = yaw_per_m, scale, lidar
        self.cmd, self.t, self.gaits, self.route_z = (0.0, 0.0, 0.0), 0.0, [], None
        self.commands_sent = 0

    def read(self):
        return RobotState(self.t, (self.ox, self.oy, self.oz), (0.0, 0.0, self.oyaw))

    def move(self, vx, vy, wz):
        self.cmd = (vx, vy, wz)
        self.commands_sent += 1

    def stop(self):
        self.cmd = (0.0, 0.0, 0.0)
        self.commands_sent += 1

    def set_gait(self, name):
        self.gaits.append(name)

    def scan(self, state=None, window=1.0):
        floor = self.b.floor_at(self.floor_z, 0.05)
        if floor is None or not self.lidar:
            return None
        xy = cast(self.b.floors[floor], self.x, self.y, self.yaw, rays=120)
        return np.column_stack([xy, np.zeros(len(xy))]), self.t     # at body height: 0.30 above the floor

    def advance(self, dt, nav):
        vx, _, wz = self.cmd
        d = vx * dt
        self.yaw = wrap(self.yaw + wz * dt)
        self.x, self.y = self.x + d * math.cos(self.yaw), self.y + d * math.sin(self.yaw)
        self.oyaw = wrap(self.oyaw + wz * dt + self.yaw_per_m * abs(d))
        self.ox += (1 + self.scale) * d * math.cos(self.oyaw)
        self.oy += (1 + self.scale) * d * math.sin(self.oyaw)
        f = nav.follower                                           # height: where the true position is on the route
        if f is None:
            self.t += dt
            return
        seg = f.paths[f.seg]
        z = float(seg[np.linalg.norm(seg[:, :2] - [self.x, self.y], axis=1).argmin(), 2])
        self.oz += z - self.floor_z
        self.floor_z = z
        self.t += dt


def navigate(robot, building, **kw):
    """the fake lidar is a 2D wall slice (the steps are walls in it): no obstacle guard here, see test_go2_lidar.py"""
    kw.setdefault("guard", False)
    gate = SafetyGate(allow_walk=True, allow_stairs=True)
    gate.arm()
    nav = Navigator(robot, building, ("F1", [1.5, 6.5], 0.0), ("F3", [1.3, 2.0]), gate, clock=lambda: robot.t, **kw)
    outs = []
    while robot.t < 700 and not nav.finished():
        outs.append(nav.step())
        robot.advance(0.05, nav)
    return nav, outs


def test_with_lidar_the_drifting_robot_really_reaches_the_goal(demo):
    robot = DriftingGo2(demo)
    nav, outs = navigate(robot, demo)
    assert nav.follower.finished and outs[-1]["floor"] == "F3"
    assert math.hypot(robot.x - 1.3, robot.y - 2.0) < 0.35          # the TRUE position, not the estimate
    stats = nav.localizer.stats
    assert stats["accepted"] > 50 and stats["accepted"] > 5 * stats["rejected"]
    assert not any("scan" in o for o in outs if o["floor"] is None)  # never matched on the stairs


def test_without_lidar_the_same_drift_ends_away_from_the_goal(demo):
    robot = DriftingGo2(demo, lidar=False)
    nav, outs = navigate(robot, demo)
    assert nav.localizer.stats["scans"] == 0
    # it believes it followed the route, but the true robot is somewhere else (or it faulted on the way)
    assert bool(nav.follower.fault) or math.hypot(robot.x - 1.3, robot.y - 2.0) > 0.5


def test_relocalization_can_be_switched_off(demo):
    robot = DriftingGo2(demo, yaw_per_m=0.0, scale=0.0)
    nav, outs = navigate(robot, demo, relocalize=False)
    assert nav.follower.finished and nav.localizer.stats["scans"] == 0


# ------------------------------------------------------------------------------------------- start search
def test_global_search_finds_the_start_anywhere_on_the_floor(demo):
    for floor, (x, y, yaw) in [("F1", (3.0, 6.0, 0.4)), ("F2", (7.5, 4.0, -2.0)), ("F3", (6.0, 6.0, -1.2))]:
        f = demo.floors[floor]
        m = ScanMatcher(f.walls, f.origin, f.resolution)
        cells = np.argwhere(f.free)
        cells = cells[(cells[:, 0] % 3 == 0) & (cells[:, 1] % 3 == 0)]
        r = m.search(cast(f, x, y, yaw, noise=0.01), np.asarray(f.origin) + cells * f.resolution)
        assert r.ok, r.why
        assert math.hypot(r.x - x, r.y - y) < 0.08 and abs(wrap(r.yaw - yaw)) < math.radians(2)


def test_global_search_refuses_a_symmetric_room():
    from multifloor_map import Floor

    free = np.zeros((81, 41), bool)
    free[3:-3, 3:-3] = True
    walls = np.zeros_like(free)
    walls[[0, -1], :] = walls[:, [0, -1]] = True                # a plain 8 x 4 m box: 180 degrees symmetric
    f = Floor("A", 1, 0.0, free, np.zeros(free.shape, np.float32), (0.0, 0.0), 0.1, walls=walls)
    m = ScanMatcher(f.walls, f.origin, f.resolution)
    cells = np.argwhere(f.free)
    r = m.search(cast(f, 2.0, 1.5, 0.3), np.asarray(f.origin) + cells[::9] * f.resolution)
    assert not r.ok and "不止一处" in r.why


def test_initialize_needs_repeated_agreement_and_honours_a_hint(demo):
    f = demo.floors["F1"]
    loc = Localizer(demo, "F1", confirm=3)
    assert loc.update((10.0, 10.0, 0.3), 1.0) is None and not loc.localized
    for k in range(3):
        m = loc.initialize(cast(f, 3.0, 6.0, 0.4))
        assert m.ok == (k == 2) and (k == 2 or "确认中" in m.why)
    p = loc.update((10.0, 10.0, 0.3), 1.0)
    assert loc.localized and math.hypot(p.x - 3.0, p.y - 6.0) < 0.08
    # a wrong hint (nothing within 1 m fits) is not overruled by a good match elsewhere
    hinted = Localizer(demo, "F1", confirm=1)
    hinted.update((0.0, 0.0, 0.3), 0.0)
    assert not hinted.initialize(cast(f, 3.0, 6.0, 0.4), hint=[10.0, 2.0], radius=1.0).ok
    assert hinted.initialize(cast(f, 3.0, 6.0, 0.4), hint=[3.5, 5.5], radius=1.0).ok


def test_navigator_finds_its_start_then_drives_and_gives_up_without_lidar_data(demo):
    robot = DriftingGo2(demo)
    gate = SafetyGate(allow_walk=True, allow_stairs=True)
    gate.arm()
    # from the corner it starts in, a 2 m circle is needed: the whole floor has a look-alike corner (refused)
    nav = Navigator(robot, demo, ("F1", [2.5, 5.5], 0.0), ("F3", [1.3, 2.0]), gate, clock=lambda: robot.t,
                    guard=False, search_radius=2.0)
    assert nav.route is None
    outs = []
    while robot.t < 700 and not nav.finished():
        outs.append(nav.step())
        robot.advance(0.05, nav)
    first = next(i for i, o in enumerate(outs) if o["mode"] != "localizing")
    assert first > 0 and all(o["sent"] == [0.0, 0.0, 0.0] for o in outs[:first])   # stands still until it knows
    assert nav.follower.finished and math.hypot(robot.x - 1.3, robot.y - 2.0) < 0.35
    blind = DriftingGo2(demo, lidar=False)
    nav = Navigator(blind, demo, ("F1", None, None), ("F3", [1.3, 2.0]), SafetyGate(allow_stairs=True), clock=lambda: blind.t,
                    guard=False, init_timeout=5.0)
    while blind.t < 10 and not nav.finished():
        nav.step()
        blind.advance(0.05, nav)
    assert nav.finished() and "未能确定起点" in nav.failed and blind.commands_sent == 0


def test_obstacle_guard_in_the_navigator_holds_and_resumes(demo):
    from go2_lidar import ObstacleGuard

    class Lidar3D(DriftingGo2):
        """a straight 3D lidar view: floor ahead and, while `blocked`, a box 0.4 m in front"""
        blocked = False

        def scan(self, state=None, window=1.0):
            gx, gy = np.meshgrid(np.arange(0.2, 2.0, 0.05), np.arange(-0.4, 0.41, 0.05))
            pts = [np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -0.3)])]   # the floor ahead
            if self.blocked:
                pts.append(np.column_stack([np.full(40, 0.4), np.linspace(-0.1, 0.1, 40), np.linspace(-0.3, 0.3, 40)]))
            return np.vstack(pts), self.t

    robot = Lidar3D(demo, yaw_per_m=0.0, scale=0.0)
    gate = SafetyGate(allow_walk=True, allow_stairs=True)
    gate.arm()
    nav = Navigator(robot, demo, ("F1", [1.5, 6.5], 0.0), ("F3", [1.3, 2.0]), gate, clock=lambda: robot.t,
                    relocalize=False, guard=ObstacleGuard(body_height=0.30), resume_s=1.0)
    for _ in range(20):
        nav.step()
        robot.advance(0.05, nav)
    assert robot.cmd[0] > 0
    robot.blocked = True
    out = nav.step()
    assert out["sent"] == [0.0, 0.0, 0.0] and out["obstacle"]["state"] == "stop" and "障碍" in out["reason"]
    assert gate.armed and not gate.tripped                       # an obstacle is not a protection trip
    robot.blocked = False
    robot.advance(0.5, nav)
    assert nav.step()["sent"][0] == 0.0                          # clear for less than resume_s: still waiting
    robot.advance(1.1, nav)
    assert nav.step()["sent"][0] > 0                             # clear for longer: walks on


def test_dry_run_reports_the_obstacle_but_sends_nothing(demo):
    from go2_lidar import ObstacleGuard

    robot = DriftingGo2(demo)
    gx, gy = np.meshgrid(np.arange(0.2, 2.0, 0.05), np.arange(-0.4, 0.41, 0.05))
    floor = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -0.3)])
    box = np.array([[0.4, 0.0, z] for z in np.linspace(-0.25, 0.2, 10)])
    robot.scan = lambda state=None, window=1.0: (np.vstack([floor, box]), robot.t)
    nav = Navigator(robot, demo, ("F1", [1.5, 6.5], 0.0), ("F3", [1.3, 2.0]), SafetyGate(allow_stairs=True),
                    clock=lambda: robot.t, relocalize=False, guard=ObstacleGuard(body_height=0.30))
    out = nav.step()
    assert out["obstacle"]["state"] == "stop" and out["sent"] == [0.0, 0.0, 0.0] and robot.commands_sent == 0


def test_two_answers_are_compared_where_the_robot_is_not_at_the_odometry_origin():
    """2026-11-30: after a long walk the odometry read x = 110 m. Two start answers 0.1 m and 2.6 degrees apart at the
    robot have translations (taken at the odometry origin) 5 m apart: compared that way they never agreed."""
    from multifloor_localize import OdomAligner

    odom, yaw = (110.0, -2.6, 0.3), -0.4
    a = OdomAligner(odom, yaw, (-1.97, -5.55), math.radians(-96.8), 0.0)
    b = OdomAligner(odom, yaw, (-1.87, -5.61), math.radians(-99.4), 0.0)
    assert math.hypot(a.tx - b.tx, a.ty - b.ty) > 4.0                 # what the old check compared
    d, t = a.apart(b, odom, yaw)
    assert d == pytest.approx(math.hypot(0.10, 0.06), abs=1e-6) and math.degrees(t) == pytest.approx(2.6, abs=1e-6)


def test_the_start_is_confirmed_far_from_the_odometry_origin(demo):
    """the start search's answers jitter by a few centimetres and degrees; three in a row that agree at the robot
    confirm it, however far the odometry has run"""
    from multifloor_localize import Match

    for odom in ((0.0, 0.0, 0.3), (110.0, -2.6, 0.3)):
        loc = Localizer(demo, "F1")
        loc.update(odom, -0.4)                                  # the navigator does this every step
        whys = []
        for k, (x, y, yaw) in enumerate([(3.00, 6.00, 0.40), (3.08, 5.95, 0.40 + math.radians(2.6)),
                                         (3.02, 6.03, 0.40 - math.radians(1.5))]):
            m = loc.apply_start((Match(True, x, y, yaw, rms=0.05, inliers=0.85, points=5000), []), (odom, -0.4))
            whys.append(m.why)
        assert m.ok, (odom, whys)
        assert whys[:2] == ["确认中（1/3）", "确认中（2/3）"]


def test_on_stairs_the_3d_residual_limit_is_looser_and_only_for_that_match(demo):
    """2026-11-30: on the stairs half the right 3D matches came with rms 0.061-0.065 m and were refused by the
    matcher's 0.06 m limit. With free_z the limit is stairs_max_rms (0.07 m) for that match; on the floor it stays."""
    from types import SimpleNamespace

    from multifloor_localize import Match

    class Rms:                                              # a matcher with a residual limit, like GicpMatcher
        max_rms = 0.06

        def __init__(self, rms):
            self.rms, self.limits = rms, []

        def match(self, points, guess):
            self.limits.append(self.max_rms)
            ok = self.rms <= self.max_rms
            return Match(ok, guess.x, guess.y, guess.yaw, shift=0.0, turn=0.0, rms=self.rms, inliers=0.85,
                         points=len(points), z=guess.z, why="" if ok else f"残差 {self.rms:.2f} m 过大")

    pts = np.zeros((500, 3))
    for free_z, rms, accepted in ((False, 0.065, False), (True, 0.065, True), (True, 0.075, False), (False, 0.05, True)):
        loc = Localizer(SimpleNamespace(floors=demo.floors, cloud=np.zeros((10, 3))), "F1", [1.0, 0.0], 0.0, recover=None)
        loc.cloud_matcher = matcher = Rms(rms)
        loc.update((0.0, 0.0, 0.3), 0.0)
        m = loc.scan3d(pts, body_height=0.3, free_z=free_z)
        assert m.ok is accepted, (free_z, rms, m.why)
        assert matcher.limits == [0.07 if free_z else 0.06]
        assert matcher.max_rms == 0.06                     # put back after the match


def test_on_stairs_the_horizontal_bound_and_the_matcher_shift_limit_are_looser(demo):
    """2026-12-01, going down: the legs slipped and the odometry under-counted ~1.1 m in 6 s; corrections of 0.25 ->
    1.2 m were refused by the drift bound (0.2 + 0.15/m) and the matcher's 1.0 m, and the robot rolled over on the
    stale pose. On stairs: stairs_drift (0.35 + 0.6/m) and the matcher may move the pose up to 1.6 m (put back after)."""
    from types import SimpleNamespace

    from multifloor_localize import Match

    class Ahead:                                            # finds the robot `dx` further along; a 1.0 m limit
        max_shift, max_rms = 1.0, 0.06

        def __init__(self, dx):
            self.dx, self.limits = dx, []

        def match(self, points, guess):
            self.limits.append(self.max_shift)
            ok = self.dx <= self.max_shift
            return Match(ok, guess.x + self.dx, guess.y, guess.yaw, shift=self.dx, turn=0.0, rms=0.04, inliers=0.85,
                         points=len(points), z=guess.z, why="" if ok else f"修正量过大（{self.dx:.2f} m，0°）")

    pts = np.zeros((500, 3))
    for free_z, dx, accepted in ((False, 0.4, False), (True, 0.4, True), (True, 1.2, False), (True, 1.7, False)):
        loc = Localizer(SimpleNamespace(floors=demo.floors, cloud=np.zeros((10, 3))), "F1", [1.0, 0.0], 0.0, recover=None)
        loc.cloud_matcher = matcher = Ahead(dx)
        loc.update((0.0, 0.0, 0.3), 0.0)
        loc.update((0.3, 0.0, 0.3), 0.0)                    # 0.3 m by odometry
        m = loc.scan3d(pts, body_height=0.3, free_z=free_z)
        assert m.ok is accepted, (free_z, dx, m.why)
        assert matcher.limits == [1.6 if free_z else 1.0] and matcher.max_shift == 1.0
    # 1.2 m passes the matcher on stairs, then the bound (0.35 + 0.6 * moved) once the odometry has moved 1.5 m
    loc = Localizer(SimpleNamespace(floors=demo.floors, cloud=np.zeros((10, 3))), "F1", [1.0, 0.0], 0.0, recover=None)
    loc.cloud_matcher = Ahead(1.2)
    loc.update((0.0, 0.0, 0.3), 0.0)
    loc.update((1.5, 0.0, 0.3), 0.0)
    assert loc.scan3d(pts, body_height=0.3, free_z=True).ok


def test_on_stairs_the_drift_bound_leaves_the_height_to_the_3d_match(demo):
    """2026-11-30: climbing, the Go2's odometry height stayed within 0.2-0.27 m while the robot rose 0.9 m. Each 3D
    match had to lift the pose more, the bound on the 3D shift refused it ("修正量 0.63 m 超过里程计可能的漂移"), and
    the height error grew towards the follower's 0.8 m fault. With free_z (on stairs) only the horizontal part is
    bounded; a horizontal jump is still refused."""
    from types import SimpleNamespace

    from multifloor_localize import Match

    class Lift:                                             # the 3D matcher: the base is `dz` higher, `dx` ahead
        def __init__(self, dz, dx=0.0):
            self.dz, self.dx = dz, dx

        def match(self, points, guess):
            x, z = guess.x + self.dx, guess.z + self.dz
            return Match(True, x, guess.y, guess.yaw, shift=math.hypot(self.dx, self.dz), turn=0.0, rms=0.04,
                         inliers=0.85, points=len(points), z=z)

    pts = np.zeros((500, 3))
    for free_z, matcher, accepted in ((False, Lift(0.6), False), (True, Lift(0.6), True), (True, Lift(0.6, 0.6), False)):
        loc = Localizer(SimpleNamespace(floors=demo.floors, cloud=np.zeros((10, 3))), "F1", [1.0, 0.0], 0.0, recover=None)
        loc.cloud_matcher = matcher
        loc.update((0.0, 0.0, 0.3), 0.0)
        loc.update((0.3, 0.0, 0.3), 0.0)                    # 0.3 m along by odometry, none of the climb
        before = loc.update((0.3, 0.0, 0.3), 0.0).z
        m = loc.scan3d(pts, body_height=0.3, free_z=free_z)
        assert m.ok is accepted, (free_z, matcher.dz, matcher.dx, m.why)
        z = loc.update((0.3, 0.0, 0.3), 0.0).z
        assert z == pytest.approx(before + (0.6 if accepted else 0.0), abs=1e-6)
        if not accepted:
            assert "超过里程计可能的漂移" in m.why and (("水平" in m.why) is free_z)
