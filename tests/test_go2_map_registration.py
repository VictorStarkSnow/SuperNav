"""Offline 2D-vs-3D map registration evaluation (go2_map_registration): the L1 emulator, the drifting walk, and the
same Localizer tracking it with the 2D slice matcher and the 3D cloud matcher."""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/local"))
from go2_map_registration import (L1Emulator, default_directions, drifting_odometry, drop_blocks, read_pcd,  # noqa: E402
                                  run, stack, walk_from_trajectory)
from multifloor_localize import CloudMatcher  # noqa: E402
from multifloor_map import Floor  # noqa: E402
from multifloor_nav import Pose  # noqa: E402


def l_room(spacing=0.05):
    """an L-shaped room (10 x 6 m with a 4 x 3 m corner cut out), walls 2.5 m high, a pillar; a floor grid of it"""
    g = lambda a, b: np.arange(a, b + 1e-9, spacing)  # noqa: E731
    inside = lambda x, y: (x >= 0) & (x <= 10) & (y >= 0) & (y <= 6) & ~((x > 6) & (y > 3))  # noqa: E731
    pts = [[x, y, 0.0] for x in g(0, 10) for y in g(0, 6) if inside(x, y)]
    outline = [((0, 0), (10, 0)), ((10, 0), (10, 3)), ((10, 3), (6, 3)), ((6, 3), (6, 6)), ((6, 6), (0, 6)), ((0, 6), (0, 0))]
    for (x0, y0), (x1, y1) in outline:
        n = int(math.hypot(x1 - x0, y1 - y0) / spacing) + 1
        for t in np.linspace(0, 1, n):
            pts += [[x0 + t * (x1 - x0), y0 + t * (y1 - y0), z] for z in g(0, 2.5)]
    for a in np.linspace(0, 2 * math.pi, 24, endpoint=False):                    # pillar r 0.2 m at (3, 4.5)
        pts += [[3 + 0.2 * math.cos(a), 4.5 + 0.2 * math.sin(a), z] for z in g(0, 2.5)]
    cloud = np.array(pts)
    res, origin = 0.1, (-0.5, -0.5)
    shape = (111, 71)
    ij = np.rint((cloud[(cloud[:, 2] > 0.2) & (cloud[:, 2] < 1.0), :2] - origin) / res).astype(int)
    walls = np.zeros(shape, bool)
    walls[ij[:, 0], ij[:, 1]] = True
    cx, cy = origin[0] + np.arange(shape[0]) * res, origin[1] + np.arange(shape[1]) * res
    X, Y = np.meshgrid(cx, cy, indexing="ij")
    free = inside(X, Y) & ~walls
    floor = Floor("A", 1, 0.0, free, np.zeros(shape, np.float32), origin, res, walls=walls)
    return cloud, SimpleNamespace(floors={"A": floor}, cloud=cloud)


@pytest.fixture(scope="module")
def room():
    return l_room()


def test_emulated_returns_lie_on_the_map_and_respect_occlusion(room):
    cloud, _ = room
    emu = L1Emulator(cloud, default_directions(4000), noise=0.0, per_frame=1500)
    x, y, yaw, base = 1.5, 4.5, 0.0, 0.32                        # the pillar at (3, 4.5) is straight ahead
    pts = emu.frame(x, y, yaw, base)
    assert len(pts) > 500
    world = pts + [x, y, base]
    from scipy.spatial import cKDTree

    d, _ = cKDTree(cloud).query(world)
    assert np.median(d) < 0.05 and np.percentile(d, 95) < 0.10              # map points are 5 cm apart
    # nothing of the far wall directly behind the pillar
    behind = (np.abs(world[:, 1] - 4.5) < 0.05) & (world[:, 0] > 3.3) & (world[:, 2] > 0.2)
    assert behind.sum() == 0


def test_walk_faces_the_direction_of_travel_and_odometry_comes_up_short():
    t = np.arange(0, 20.01, 0.1)
    traj = np.column_stack([t, 0.5 * t, np.zeros_like(t), np.zeros_like(t)])        # 10 m along +x
    walk = walk_from_trajectory(traj)
    assert walk[:, 3] == pytest.approx(0.0, abs=1e-6)
    odo = drifting_odometry(walk, scale=0.81, yaw_bias_deg_min=0.0, noise=0.0)
    assert odo[-1, 0] == pytest.approx(0.81 * walk[-1, 1], rel=1e-3)
    turned = walk_from_trajectory(np.column_stack([t, np.zeros_like(t), 0.5 * t, np.zeros_like(t)]))
    assert turned[5, 3] == pytest.approx(math.pi / 2, abs=1e-6)


def test_stacking_with_true_odometry_keeps_a_wall_sharp():
    wall = np.column_stack([np.full(50, 5.0), np.linspace(-2, 2, 50), np.zeros(50)])     # world x = 5
    poses = np.array([[0.1 * i, 0.0, 0.0] for i in range(15)])                         # walking +x
    frames = [wall - [p[0], 0, 0] for p in poses]                                      # each in its body frame
    pts = stack(frames, poses, 14, 15)
    assert np.ptp(pts[:, 0]) == pytest.approx(0.0, abs=1e-9) and pts[0, 0] == pytest.approx(5.0 - 1.4)


def test_both_matchers_hold_the_drifting_walk_and_odometry_alone_does_not(room):
    cloud, building = room
    t = np.arange(0, 24.01, 0.1)                                   # 4 m along +x, a left turn, 3 m along +y
    xs, ys = np.interp(t, [0, 12, 24], [1.0, 5.0, 5.0]), np.interp(t, [0, 12, 24], [1.5, 1.5, 4.5])
    walk = walk_from_trajectory(np.column_stack([t, xs, ys, np.zeros_like(t)]))
    emu = L1Emulator(cloud, default_directions(4000), per_frame=800)
    frames = [emu.frame(x, y, yaw, 0.32, rng=np.random.default_rng(i)) for i, (_, x, y, yaw) in enumerate(walk)]
    odo = drifting_odometry(walk, scale=0.81, yaw_bias_deg_min=3.0, seed=1)
    res = run(building, walk, frames, {"2d": None, "3d": CloudMatcher(cloud)}, odometry=odo, floor="A",
              body_height=0.32, every=1.0, probe=3, probe_offsets=(0.5,))
    for name in ("2d", "3d"):
        s = res[name]["summary"]
        assert s["acceptance"] > 0.8, (name, s)
        assert s["err_max"] < 0.2, (name, s)
        assert s["probe"]["0.5m"]["n"] >= 3
    # odometry alone: 19 % of the ~6.4 m walked
    p = odo[-1]
    start = walk[0]
    c, s_ = math.cos(start[3] - odo[0, 2]), math.sin(start[3] - odo[0, 2])
    x = start[1] + c * p[0] - s_ * p[1]
    y = start[2] + s_ * p[0] + c * p[1]
    assert math.hypot(x - walk[-1, 1], y - walk[-1, 2]) > 0.8


def test_drop_blocks_removes_columns_near_the_walk(room):
    cloud, _ = room
    kept = drop_blocks(cloud, 3, size=1.0, seed=0, near=[[5.0, 3.0]])
    assert 0 < len(kept) < len(cloud)
    assert len(drop_blocks(cloud, 0)) == len(cloud)


def test_read_pcd_ascii_and_binary(tmp_path):
    pts = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], np.float32)
    head = "VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH 2\nHEIGHT 1\nPOINTS 2\n"
    (tmp_path / "a.pcd").write_text(head + "DATA ascii\n1 2 3\n4 5 6\n")
    (tmp_path / "b.pcd").write_bytes((head + "DATA binary\n").encode() + pts.tobytes())
    assert read_pcd(tmp_path / "a.pcd") == pytest.approx(pts)
    assert read_pcd(tmp_path / "b.pcd") == pytest.approx(pts)


def test_gicp_matcher_recovers_the_pose(room):
    pytest.importorskip("small_gicp")
    from go2_map_registration import GicpMatcher

    cloud, _ = room
    emu = L1Emulator(cloud, default_directions(4000), per_frame=1500)
    pts = np.concatenate([emu.frame(4.0, 1.5, 0.3, 0.32, rng=np.random.default_rng(i)) for i in range(5)])
    m = GicpMatcher(cloud).match(pts, Pose(4.3, 1.3, 0.32, 0.3 + math.radians(6)))
    assert m.ok, m.why
    assert math.hypot(m.x - 4.0, m.y - 1.5) < 0.05 and abs(m.yaw - 0.3) < math.radians(1)
