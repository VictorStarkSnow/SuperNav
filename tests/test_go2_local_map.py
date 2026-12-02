"""Local obstacle map, detour planning and swept-area check (go2_local_map), the guard's arc option, and the
Navigator's detour rules (no detours near stairs)."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/local"))
from go2_lidar import ObstacleGuard  # noqa: E402
from go2_local_map import DROP, HOLE, OBSTACLE, LocalMap, View, plan_detour, sweep_hazard  # noqa: E402
from multifloor_map import Floor  # noqa: E402

H = 0.37                                     # the lidar frame above the ground
GUARD = ObstacleGuard(body_height=H)


def floor_pts(x0=0.4, x1=3.0, y0=-1.0, y1=1.0, step=0.05):
    gx, gy = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    return np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -H)])


def column(x, y, r=0.15, z0=0.12, z1=0.5, step=0.04):
    """a person / post: points on a square column around (x, y), heights above the ground z0..z1"""
    u = np.arange(-r, r + 1e-9, step)
    pts = [[x + a, y + b, z - H] for a in u for b in (-r, r) for z in np.arange(z0, z1, step)]
    pts += [[x + a, y + b, z - H] for b in u for a in (-r, r) for z in np.arange(z0, z1, step)]
    return np.array(pts)


def fresh(**kw):
    m = LocalMap(**kw)
    m.anchor("F1", (0.0, 0.0), 0.0, 0.0)
    return m


def kinds_near(m, now, x, y, radius=0.3):
    k = m.hazards(now)
    cells = np.argwhere(k > 0)
    cx, cy = m.centre(cells[:, 0], cells[:, 1])
    return set(k[k > 0][np.hypot(cx - x, cy - y) < radius].tolist())


def test_height_rules_follow_the_guard():
    m = fresh()
    pts = np.vstack([floor_pts(), column(1.5, 0.0),
                     column(1.5, 1.0, z0=0.7, z1=1.2),                    # above the body: passes under
                     [[2.0, -0.5, -H - 0.3]] * 4])                         # well below the ground: a drop
    m.update([View(pts, GUARD, None, drops=False)], (0.0, 0.0, 0.0), 0.0)
    assert kinds_near(m, 0.0, 1.5, 0.0) == {OBSTACLE}
    assert not kinds_near(m, 0.0, 1.5, 1.0) and not kinds_near(m, 0.0, 2.0, -0.5)   # no drops from this view
    assert not kinds_near(m, 0.0, 1.0, 0.5)                                         # the floor is not an obstacle
    m.update([View(pts, GUARD, None, drops=True)], (0.0, 0.0, 0.0), 1.0)
    assert DROP in kinds_near(m, 1.0, 2.0, -0.5)


def test_the_map_is_in_the_map_frame():
    m = fresh()
    m.update([View(column(1.0, 0.0), GUARD)], (2.0, 1.0, math.pi / 2), 0.0)       # facing +y: 1 m ahead = (2, 2)
    assert kinds_near(m, 0.0, 2.0, 2.0) == {OBSTACLE} and not kinds_near(m, 0.0, 3.0, 1.0)


def test_a_person_who_walked_away_is_cleared_by_the_rays_not_only_by_time():
    m = fresh(memory_s=30.0)
    pose = (0.0, 0.0, 0.0)
    m.update([View(np.vstack([floor_pts(), column(1.2, 0.0)]), GUARD, (0.28, 0.0, -0.05))], pose, 0.0)
    assert kinds_near(m, 0.0, 1.2, 0.0) == {OBSTACLE}
    wall = np.array([[2.5, y, z] for y in np.arange(-1, 1, 0.05) for z in np.arange(-0.3, 0.3, 0.05)])
    gone = np.vstack([floor_pts(x1=2.5), wall])                                          # the person has left
    m.update([View(gone, GUARD, None)], pose, 0.5)                                 # no rays: it stays (memory)
    assert kinds_near(m, 0.5, 1.2, 0.0) == {OBSTACLE}
    m.update([View(gone, GUARD, (0.28, 0.0, -0.05))], pose, 1.0)                   # rays through its place
    assert not kinds_near(m, 1.0, 1.2, 0.0)
    assert kinds_near(m, 1.0, 2.5, 0.0) == {OBSTACLE}                              # the wall the rays hit stays


def test_rays_do_not_clear_what_they_pass_under_and_memory_expires():
    m = fresh(memory_s=2.0)
    table = column(1.2, 0.0, z0=0.40, z1=0.52)                                     # a table top 0.40-0.52 m high
    m.update([View(np.vstack([floor_pts(), table]), GUARD, (0.28, 0.0, -0.05))], (0.0, 0.0, 0.0), 0.0)
    m.update([View(floor_pts(), GUARD, (0.28, 0.0, -0.05))], (0.0, 0.0, 0.0), 0.5)   # rays at < 0.32 m: below it
    assert kinds_near(m, 0.5, 1.2, 0.0) == {OBSTACLE}
    m.update([], (0.0, 0.0, 0.0), 3.0)                                             # not seen again for 3 s > 2 s
    assert not kinds_near(m, 3.0, 1.2, 0.0)


def test_holes_from_the_guard_are_cleared_by_ground():
    m = fresh()
    m.mark_hole((0.0, 0.0, 0.0), 0.6, 0.25, 0.1, 0.0)
    assert kinds_near(m, 0.0, 0.65, 0.0, 0.1) == {HOLE}
    m.update([View(floor_pts(), GUARD)], (0.0, 0.0, 0.0), 0.5)
    assert not kinds_near(m, 0.5, 0.65, 0.0, 0.1)


def test_inflation_and_soft_cost():
    m = fresh(inflate=0.35)
    m.update([View(column(1.5, 0.0, r=0.0), GUARD)], (0.0, 0.0, 0.0), 0.0)        # one cell
    lethal, cost, dist = m.costmap(0.0)
    a, b, _ = m.index(np.array([1.5, 1.5, 1.5, 1.5]), np.array([0.0, 0.3, 0.4, 0.7]))
    assert lethal[a, b].tolist() == [True, True, False, False]
    assert cost[a[2], b[2]] > cost[a[3], b[3]] == 0.0


def test_the_grid_follows_the_robot_and_keeps_what_it_saw():
    m = fresh()
    m.update([View(column(1.5, 0.0), GUARD)], (0.0, 0.0, 0.0), 0.0)
    for x in np.arange(0.0, 2.6, 0.1):
        m.anchor("F1", (0.0, 0.0), x, 0.0)
    assert m.i0 != -m.n // 2                                                       # it moved
    assert kinds_near(m, 0.0, 1.5, 0.0) == {OBSTACLE}
    m.anchor("F2", (0.0, 0.0), 2.5, 0.0)                                           # another floor: a new map
    assert not (m.hazards(0.0) > 0).any()


# ------------------------------------------------------------------------------------------- detour planning
def corridor_floor(width=2.4, length=10.0):
    nx, ny = int(length / 0.1) + 1, int(width / 0.1) + 1
    free = np.zeros((nx, ny), bool)
    free[3:-3, 3:-3] = True                       # 0.25 m (rounded up to 0.3) from the walls
    return Floor("F1", 1, 0.0, free, np.zeros(free.shape, np.float32), (0.0, 0.0), 0.1)


def route(y=1.2, x0=1.0, x1=9.0):
    xs = np.arange(x0, x1 + 1e-9, 0.05)
    return np.column_stack([xs, np.full(len(xs), y), np.zeros(len(xs))])


def mapped(points_world, now=0.0, pose=(4.0, 1.2, 0.0)):
    m = LocalMap()
    m.anchor("F1", (0.0, 0.0), pose[0], pose[1])
    body = np.asarray(points_world, float) - [pose[0], pose[1], 0.0]
    m.update([View(body, GUARD)], pose, now)
    return m


def test_detour_goes_around_a_box_and_rejoins_beyond_it():
    floor, path = corridor_floor(), route()
    box = column(5.0, 1.2, r=0.25, z0=0.12, z1=0.5)
    m = mapped(box)
    d = plan_detour(m, floor, path, 60, (4.0, 1.2, 0.0), 0.0)                      # idx 60: x = 4.0
    assert not isinstance(d, str), d
    way = np.asarray(d.points)[: d.rejoin + 1, :2]
    assert d.points[d.rejoin][0] > 5.25 + 0.35 and abs(d.points[d.rejoin][1] - 1.2) < 1e-9
    assert np.allclose(np.asarray(d.points)[d.rejoin:], path[d.base_index:])     # then the original route
    dense = np.vstack([np.linspace(p, q, 20) for p, q in zip(way[:-1], way[1:])])
    gap = np.hypot(dense[:, 0] - 5.0, dense[:, 1] - 1.2).min() - 0.25 * math.sqrt(2)
    assert gap > 0.35 - 0.1 - 0.0                                                  # inflation (minus a cell)
    assert m.path_clear(floor, way, 0.0, skip_near=0.3)


def test_no_detour_through_a_gap_narrower_than_the_margins():
    floor, path = corridor_floor(), route()
    sides = np.vstack([column(5.0, y, r=0.0) for y in np.r_[np.arange(0.0, 0.96, 0.05), np.arange(1.45, 2.41, 0.05)]])
    m = mapped(sides)
    why = plan_detour(m, floor, path, 60, (4.0, 1.2, 0.0), 0.0)
    assert isinstance(why, str) and "没有足够宽" in why


def test_the_detour_stays_inside_the_floor_map():
    floor, path = corridor_floor(width=1.6), route(y=0.8)                          # free y in [0.3, 1.3]
    m = mapped(column(5.0, 0.8, r=0.2))                                            # inflated: y in [0.25, 1.35]
    why = plan_detour(m, floor, path, 60, (4.0, 0.8, 0.0), 0.0)
    assert isinstance(why, str)                                                    # the local map alone is open


def test_nothing_on_the_route_means_no_detour():
    floor, path = corridor_floor(), route()
    m = mapped(column(5.0, 0.3, r=0.0))                                            # beside the route
    why = plan_detour(m, floor, path, 60, (4.0, 1.2, 0.0), 0.0)
    assert isinstance(why, str) and "没有被占" in why


# ------------------------------------------------------------------------------------------- swept area
def test_turning_on_the_spot_checks_the_swept_body():
    beside = np.array([[0.30, -0.24, 0.0]] * 6)                                    # right of the nose, 0.30 m high
    v = [View(beside, GUARD)]
    assert sweep_hazard(v, None, (0, 0, 0), 0.0, -0.6, 0.0)                         # turning right: the nose hits it
    assert not sweep_hazard(v, None, (0, 0, 0), 0.0, 0.6, 0.0)                      # turning left: away from it
    ahead = np.array([[0.48, 0.0, 0.0]] * 6)                                        # 0.13 m in front of the nose
    assert not sweep_hazard([View(ahead, GUARD)], None, (0, 0, 0), 0.0, 0.6, 0.0)
    ground = np.array([[0.30, -0.24, -H]] * 6)                                      # floor level: nothing
    assert not sweep_hazard([View(ground, GUARD)], None, (0, 0, 0), 0.0, -0.6, 0.0)
    side = np.array([[0.0, 0.30, 0.0]] * 6)
    assert sweep_hazard([View(side, GUARD)], None, (0, 0, 0), 0.25, 0.0, 0.0)       # stepping left into it


def test_sweep_remembers_what_the_lidar_no_longer_sees():
    m = fresh()
    m.update([View(column(-0.30, -0.25, r=0.0), GUARD)], (0.0, 0.0, 0.0), 0.0)     # behind-right of the body
    assert sweep_hazard([], m, (0.0, 0.0, 0.0), 0.0, 0.6, 0.0)                      # turning left swings the tail into it
    assert not sweep_hazard([], None, (0.0, 0.0, 0.0), 0.0, 0.6, 0.0)


# ------------------------------------------------------------------------------------------- the guard's arc option
def test_arc_check_only_adds_obstacles():
    rng = np.random.default_rng(3)
    g = ObstacleGuard(body_height=H, drop_check=False)
    for _ in range(40):
        pts = np.column_stack([rng.uniform(-0.5, 1.6, 60), rng.uniform(-1.0, 1.0, 60), rng.uniform(-0.3, 0.2, 60)])
        curv = rng.uniform(-1.5, 1.5)
        a, b = g.check(pts, curvature=curv), g.check(pts, curvature=curv, arc=True)
        rank = {"clear": 0, "slow": 1, "stop": 2}
        assert rank[b.state] >= rank[a.state] and (a.state == "clear" or b.distance <= a.distance + 1e-9)
    # an obstacle on the left of a left turn, outside the straight corridor
    post = np.array([[0.7, 0.4, z] for z in np.linspace(-0.2, 0.1, 8)])
    assert g.check(post, curvature=1.2).state == "clear" and g.check(post, curvature=1.2, arc=True).state != "clear"


# ------------------------------------------------------------------------------------------- navigator rules
def test_no_detour_near_the_stairs():
    from go2_multifloor_real import Navigator, RobotState, SafetyGate
    from multifloor_demo import build_demo

    demo = build_demo()[0]
    end = demo.plan(("F1", [1.5, 6.5]), ("F3", [1.3, 2.0]))["segments"][0]["path"][-1]
    start = [end[0] - 1.2, end[1]]

    class Robot:
        t = 0.0
        cmd = (0.0, 0.0, 0.0)

        def read(self):
            return RobotState(self.t, (start[0], start[1], 0.31), (0.0, 0.0, 0.0), 100, 0, 0.32)

        def move(self, vx, vy, wz):
            self.cmd = (vx, vy, wz)

        def stop(self):
            self.cmd = (0.0, 0.0, 0.0)

        def set_gait(self, name):
            pass

        def scan(self, state=None, window=1.0):
            # a person: tall enough to count above the stairs allowance the guard uses near the stairs
            return np.vstack([floor_pts(0.3, 2.0), column(0.5, 0.0, z1=1.4)]), self.t

    robot = Robot()
    gate = SafetyGate(allow_walk=True, allow_stairs=True)
    gate.arm()
    nav = Navigator(robot, demo, ("F1", start, 0.0), ("F3", [1.3, 2.0]), gate, clock=lambda: robot.t,
                    relocalize=False, guard=ObstacleGuard(body_height=H), body_height=H)
    assert nav.local is not None
    for _ in range(120):
        out = nav.step()
        robot.t += 0.05
    assert out["sent"][0] == 0.0 and out["obstacle"]["state"] == "stop"
    assert nav.detours == 0 and nav.detour is None and "blocked" not in out        # near the stairs: stop only
    off = Navigator(robot, demo, ("F1", start, 0.0), ("F3", [1.3, 2.0]), gate, clock=lambda: robot.t,
                    relocalize=False, guard=ObstacleGuard(body_height=H), body_height=H, detour=False)
    assert off.local is None


def test_sweep_on_stairs_ignores_the_steps_but_not_the_walls():
    """2026-12-02: on the landing and at the foot of the stairs every turn on the spot "would hit" the steps next to
    the robot (0.16 m risers above its own ground). With min_height (Navigator: 0.10 + 2 risers in the stairs zone)
    steps beside the nose do not stop a turn; a wall there still does."""
    gx, gy = np.meshgrid(np.arange(0.25, 0.6, 0.03), np.arange(-0.45, -0.2, 0.03))
    steps = np.concatenate([np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, z - H)]) for z in (0.16, 0.32)])
    v = [View(steps, GUARD)]
    assert sweep_hazard(v, None, (0, 0, 0), 0.0, -0.6, 0.0)                                  # as before: blocked
    assert not sweep_hazard(v, None, (0, 0, 0), 0.0, -0.6, 0.0, min_height=0.42)            # stairs zone: free
    wall = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.5 - H)])
    assert sweep_hazard([View(np.vstack([steps, wall]), GUARD)], None, (0, 0, 0), 0.0, -0.6, 0.0, min_height=0.42)
