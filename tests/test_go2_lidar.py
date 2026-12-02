"""Lidar processing for the Go2: the motion-compensated cloud buffer and the obstacle guard (no robot, no simulator)."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/local"))
from go2_lidar import CloudBuffer, Obstacle, ObstacleGuard, horizontal_slice, level, rotation, voxel_downsample  # noqa: E402


def wall_seen_from(x, y, yaw, wall_x=5.0):
    """points of the wall x = wall_x (y in -2..2, z in 0..1 in the world) in the body frame of a robot at x, y, yaw"""
    ys, zs = np.meshgrid(np.linspace(-2, 2, 41), np.linspace(0.0, 1.0, 11))
    world = np.column_stack([np.full(ys.size, wall_x), ys.ravel(), zs.ravel()])
    return (world - [x, y, 0.3]) @ rotation(0, 0, yaw)


def test_voxel_downsample_keeps_one_point_per_cell():
    pts = np.array([[0.01, 0.01, 0.01], [0.02, 0.02, 0.02], [0.5, 0.0, 0.0]])
    assert len(voxel_downsample(pts, 0.05)) == 2 and len(voxel_downsample(pts, 0.0)) == 3


def test_clouds_are_placed_with_the_odometry_at_their_own_stamp():
    buf = CloudBuffer(voxel=0.0)
    for k in range(11):                                         # driving +x at 1 m/s, robot clock 1000 + t
        t = k * 0.1
        buf.add_odometry(1000.0 + t, t + 0.004, (t, 0.0, 0.3), (0.0, 0.0, 0.0))
    # a cloud taken at t = 0.5 (robot at x 0.5) arrives 0.3 s later, when the robot is at x 0.8
    assert buf.add_cloud(1000.5, 0.8, wall_seen_from(0.5, 0.0, 0.0))
    assert buf.stats["robot_clock"] == 1 and buf.stats["clock_offset"] == pytest.approx(0.8 - 1000.5)
    pts, newest = buf.points((1.0, 0.0, 0.3), (0.0, 0.0, 0.0))
    assert newest == pytest.approx(0.8)
    assert np.allclose(pts[:, 0], 4.0, atol=1e-6)               # the wall is 4 m ahead of the robot now


def test_without_matching_stamps_the_arrival_time_is_used():
    buf = CloudBuffer(voxel=0.0)
    for k in range(11):
        t = k * 0.1
        buf.add_odometry(None, t, (t, 0.0, 0.3), (0.0, 0.0, 0.0))  # no robot stamps at all
    assert buf.add_cloud(None, 0.8, wall_seen_from(0.8, 0.0, 0.0))
    assert buf.add_cloud(5000.0, 0.9, wall_seen_from(0.9, 0.0, 0.0))  # a stamp on another clock: arrival time
    assert buf.stats["local_clock"] == 2 and buf.stats["robot_clock"] == 0
    assert not buf.add_cloud(None, 9.0, wall_seen_from(0.0, 0.0, 0.0))   # no odometry near that time
    assert buf.stats["dropped"] == 1


def test_turning_robot_sees_one_consistent_wall():
    buf = CloudBuffer(voxel=0.0)
    for k in range(21):                                         # turning on the spot at 0.5 rad/s
        t = k * 0.1
        buf.add_odometry(100.0 + t, t, (0.0, 0.0, 0.3), (0.0, 0.0, 0.5 * t))
    for k in range(0, 21, 5):
        t = k * 0.1
        buf.add_cloud(100.0 + t, t + 0.05, wall_seen_from(0.0, 0.0, 0.5 * t))
    pts, _ = buf.points((0.0, 0.0, 0.3), (0.0, 0.0, 1.0), window=5.0)   # expressed at yaw 1.0
    world = pts @ rotation(0, 0, 1.0).T
    assert np.allclose(world[:, 0], 5.0, atol=1e-6)            # five clouds, one wall: no smear
    only_new, _ = buf.points((0.0, 0.0, 0.3), (0.0, 0.0, 1.0), window=0.2)
    assert len(only_new) < len(pts)


def test_odometry_frame_clouds_and_window():
    buf = CloudBuffer(window=1.0, voxel=0.0)
    buf.add_odometry(None, 0.0, (0, 0, 0), (0, 0, 0))
    buf.add_cloud(None, 0.0, [[5.0, 1.0, 0.5]], frame="odom")
    buf.add_cloud(None, 2.0, [[6.0, 1.0, 0.5]], frame="odom")   # pushes the first one out of the window
    pts, _ = buf.points((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), window=10.0)
    assert pts.tolist() == [[5.0, 1.0, 0.5]]


def test_horizontal_slice_uses_the_body_height():
    pts = np.array([[2.0, 0.0, -0.05], [2.0, 0.0, 0.10]])      # 0.25 and 0.40 above a 0.30 / 0.30 m body
    assert len(horizontal_slice(pts, 0, 0, body_height=0.30)) == 1
    assert len(horizontal_slice(pts, 0, 0, body_height=0.45)) == 2


# ------------------------------------------------------------------------------------------- obstacle guard
def floor_ahead(height=0.30, n=4000, rng=np.random.default_rng(0), x1=3.0):
    """the floor in the levelled body frame: z = -height, from the robot to x1 ahead"""
    return np.column_stack([rng.uniform(0, x1, n), rng.uniform(-1, 1, n), np.full(n, -height)])


def box(x0, x1, y0, y1, z0, z1, step=0.04):
    g = np.mgrid[x0:x1 + 1e-9:step, y0:y1 + 1e-9:step, z0:z1 + 1e-9:step].reshape(3, -1).T
    return g


def test_flat_floor_is_clear_and_a_box_ahead_stops():
    g = ObstacleGuard(body_height=0.30)
    assert g.check(floor_ahead()).state == "clear"
    near = np.vstack([floor_ahead(), box(0.4, 0.5, -0.1, 0.1, -0.3, 0.3)])     # 0.6 m tall, 0.4 m ahead
    o = g.check(near)
    assert o.state == "stop" and o.distance == pytest.approx(0.4, abs=0.01)
    assert g.speed(o, 0.4) == 0.0 and g.speed(o, -0.2) == -0.2                # backing away is allowed
    far = np.vstack([floor_ahead(), box(1.0, 1.1, -0.1, 0.1, -0.3, 0.3)])
    o = g.check(far)
    assert o.state == "slow" and 0.0 < g.speed(o, 0.4) < 0.4


@pytest.mark.parametrize("name, pts", [
    ("beside", box(0.4, 0.5, 0.4, 0.6, -0.3, 0.3)),
    ("behind", box(-0.6, -0.4, -0.1, 0.1, -0.3, 0.3)),
    ("overhead", box(0.4, 0.6, -0.2, 0.2, 0.4, 0.6)),             # 0.7 m above the floor: the robot passes under
    ("threshold", box(0.4, 0.5, -0.3, 0.3, -0.3, -0.24)),         # 6 cm high door sill
])
def test_things_that_are_not_in_the_way(name, pts):
    assert ObstacleGuard(body_height=0.30).check(np.vstack([floor_ahead(), pts])).state == "clear"


def stairs(riser, tread, up=True, n=8, width=0.6, body_height=0.30):
    pts = []
    for k in range(1, n + 1):
        z = (k * riser if up else -k * riser) - body_height
        x0 = 0.3 + (k - 1) * tread
        pts.append(box(x0, x0 + tread, -width / 2, width / 2, z, z, 0.03))                  # tread
        pts.append(box(x0, x0, -width / 2, width / 2, min(z, z - riser if up else z + riser),
                       max(z, z - riser if up else z + riser), 0.03))                        # riser
    return np.vstack(pts)


@pytest.mark.parametrize("up", [True, False])
def test_stairs_are_ground_and_a_person_on_them_is_not(up):
    riser, tread = 0.17, 0.28
    grade = (riser / tread) * (1 if up else -1)
    g = ObstacleGuard(body_height=0.30)
    steps = np.vstack([floor_ahead()[:50] * [0.1, 1, 1], stairs(riser, tread, up)])
    assert g.check(steps, grade=grade, riser=riser).state == "clear"
    if up:
        assert g.check(steps).state != "clear"                  # without knowing they are stairs: obstacles
    z_person = (2 * riser if up else -2 * riser) - 0.30
    person = box(0.75, 0.85, -0.15, 0.15, z_person, z_person + 1.6)
    assert g.check(np.vstack([steps, person]), grade=grade, riser=riser).state in ("stop", "slow")


def test_an_edge_ahead_stops_the_robot():
    """a stairwell or a platform edge: the floor ends; past it the lidar sees nothing nearby (a deep drop) or the
    lower floor (a step down)"""
    g = ObstacleGuard(body_height=0.30)
    deep = floor_ahead(x1=0.7)                                  # edge 0.7 m ahead, nothing below in range
    o = g.check(deep)
    assert o.state == "stop" and o.kind == "hole" and 0.65 <= o.distance <= 0.75
    assert g.speed(o, 0.4) == 0.0
    assert g.check(floor_ahead(x1=0.95)).state == "clear"      # beyond where the lidar sees the floor densely
    step = np.vstack([floor_ahead(x1=0.6), box(0.6, 3.0, -0.5, 0.5, -0.50, -0.50, 0.05)])    # 0.2 m lower
    o = g.check(step)
    assert o.state == "stop" and o.kind == "drop"
    # on stairs and ramps edges are what the route walks to, and the floor below shows through the steps
    assert g.check(floor_ahead(x1=0.6), grade=-0.6, riser=0.17).state == "clear"
    assert g.check(step, grade=0.6, riser=0.17).kind != "drop"
    assert ObstacleGuard(drop_check=False).check(deep).state == "clear"


def test_points_right_in_front_of_the_base_are_the_robot_itself():
    """2026-12-02 at 0.6 m/s: the front legs and near-field noise under the lidar read as an obstacle at 0.27 m and
    a drop at 0.30 m, stopping the robot again and again; from `near` (0.40 m) on everything counts as before"""
    g = ObstacleGuard(body_height=0.30)
    legs = box(0.20, 0.32, -0.15, 0.15, -0.28, -0.12)            # 2-18 cm above the floor, 0.20-0.32 m ahead
    below = box(0.26, 0.34, -0.10, 0.10, -0.50, -0.50, 0.02)     # 0.2 m below the floor, 0.26-0.34 m ahead
    assert g.check(np.vstack([floor_ahead(), legs, below])).state == "clear"
    assert g.check(np.vstack([floor_ahead(), legs]), curvature=1.0, arc=True).state == "clear"
    o = g.check(np.vstack([floor_ahead(), box(0.42, 0.50, -0.1, 0.1, -0.3, 0.3)]))
    assert o.state == "stop" and o.kind == "obstacle"
    o = ObstacleGuard(body_height=0.30, hole_range=(0.0, 0.0)).check(     # the drop alone (no hole test)
        np.vstack([floor_ahead(x1=0.45), box(0.45, 3.0, -0.5, 0.5, -0.50, -0.50, 0.05)]))
    assert o.state == "stop" and o.kind == "drop" and o.distance < 0.5
    assert ObstacleGuard(body_height=0.30, near=0.05).check(np.vstack([floor_ahead(), legs])).state == "stop"


def test_edges_are_looked_for_along_the_turn():
    """walking past the side of a stairwell while turning away from it"""
    g = ObstacleGuard(body_height=0.30)
    floor = floor_ahead()
    left_void = (floor[:, 1] > 0.0) & (floor[:, 0] > 0.5)      # no floor ahead-left
    pts = floor[~left_void]
    assert g.check(pts).kind == "hole"                         # straight on: the edge of the void is in the way
    assert g.check(pts, curvature=-1.2).state == "clear"       # turning right, away from it
    assert g.check(pts, curvature=1.2).kind == "hole"          # turning left, into it


def test_arc_coordinates():
    from go2_lidar import arc_coordinates
    r = 2.0
    a = np.radians([10, 45])
    s, lat = arc_coordinates(r * np.sin(a), r - r * np.cos(a), 1 / r)        # points on a left arc
    assert np.allclose(s, r * a) and np.allclose(lat, 0, atol=1e-9)
    s, lat = arc_coordinates(r * np.sin(a), -(r - r * np.cos(a)), -1 / r)    # and on a right one
    assert np.allclose(s, r * a) and np.allclose(lat, 0, atol=1e-9)
    s, lat = arc_coordinates([1.0], [0.2], 0.0)
    assert s[0] == 1.0 and lat[0] == 0.2


def test_small_dips_and_noise_are_not_drops():
    g = ObstacleGuard(body_height=0.30)
    rng = np.random.default_rng(1)
    noisy = floor_ahead()
    noisy[:, 2] += rng.normal(0, 0.02, len(noisy))             # 2 cm noise
    ramp_down = np.vstack([floor_ahead(x1=0.6), box(0.6, 3.0, -0.4, 0.4, -0.36, -0.36, 0.05)])   # 6 cm lower
    assert g.check(noisy).state == "clear" and g.check(ramp_down).state == "clear"
    few = np.vstack([floor_ahead(), [[1.0, 0.0, -0.9], [1.0, 0.1, -0.9]]])   # two stray points below the floor
    assert g.check(few).state == "clear"


def test_no_lidar_or_old_lidar_is_blind():
    g = ObstacleGuard()
    assert g.check(None).state == "blind" and g.check(floor_ahead(), cloud_age=2.0).state == "blind"
    assert g.speed(g.check(None), 0.3) == 0.0


def test_level_undoes_roll_and_pitch():
    world = np.array([[1.0, 0.5, 0.2]])
    body = world @ rotation(0.1, -0.2)                         # what a tilted body sees
    assert np.allclose(level(body, 0.1, -0.2), world)


def test_packed_voxel_keys_give_the_same_points_as_the_row_unique():
    from go2_lidar import voxel_downsample, voxel_first_index

    rng = np.random.default_rng(3)
    pts = np.concatenate([rng.uniform(-8, 8, (5000, 3)), rng.normal(0, 0.05, (2000, 3)), [[-1e6, 0, 0]]])
    for size in (0.05, 0.1, 0.3):
        _, ref = np.unique(np.floor(pts / size).astype(np.int64), axis=0, return_index=True)
        assert np.array_equal(voxel_first_index(pts, size), np.sort(ref))     # incl. the out-of-range fallback
        assert np.array_equal(voxel_downsample(pts[:-1], size), pts[:-1][np.sort(np.unique(
            np.floor(pts[:-1] / size).astype(np.int64), axis=0, return_index=True)[1])])


def test_slowing_never_commands_less_than_the_go2_walks():
    """the Go2 stalls below ~0.2 m/s (measured on the robot): slowing keeps 0.2 m/s, never more than asked"""
    g = ObstacleGuard()
    near = Obstacle("slow", g.stop_distance + 0.01, 20, kind="obstacle", stop_at=g.stop_distance)
    assert g.speed(near, 0.4) == pytest.approx(0.2) and g.speed(near, 0.1) == 0.1
    assert g.speed(Obstacle("slow", g.slow_distance - 0.01, 20, stop_at=g.stop_distance), 0.4) > 0.3
    assert g.stop_distance >= 0.75                     # the D435i's front is ~0.50 m ahead of the base centre


def test_an_obstacle_reports_which_side_of_the_corridor_it_is_on():
    """the navigator may turn away from a door post on the spot, not from a person in the middle: it needs the side"""
    g = ObstacleGuard()
    post = lambda y0: np.column_stack([np.full(30, 0.6), np.repeat(np.linspace(y0, y0 + 0.08, 6), 5),
                                       np.tile(np.linspace(-0.15, 0.1, 5), 6)])
    floor = np.column_stack([np.repeat(np.linspace(0.3, 1.5, 30), 10), np.tile(np.linspace(-0.4, 0.4, 10), 30),
                             np.full(300, -0.30)])
    left, right, middle = (g.check(np.vstack([floor, post(y0)])) for y0 in (0.12, -0.2, -0.04))
    assert all(o.state == "stop" and o.kind == "obstacle" for o in (left, right, middle))
    assert 0.1 < left.lateral < 0.25 and -0.25 < right.lateral < -0.1 and abs(middle.lateral) < 0.05
