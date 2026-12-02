"""D435i depth obstacle guard without a camera: depth images ray-cast from the calibrated mounting pose."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/local"))
from go2_depth import DepthCamera, DepthObstacles, camera_guard, decode_u16, tagged, worse  # noqa: E402
from go2_lidar import Obstacle, level, rotation  # noqa: E402

BODY_H = 0.318                     # base above the floor in the calibration
STEP = 4                           # go2_d435i_stream --raw-step


def calibrated():
    """the mounting measured on the robot (2026-11-26), written out so that the test needs no data folder"""
    R = rotation(*np.radians([-1.64, 6.0, -1.06])) @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    return DepthCamera(426.3031, 426.3031, 428.9095, 245.5022, R, np.array([0.473, 0.024, 0.1098]))


def render(cam, boxes=(), floor=lambda x, y: -BODY_H * np.ones_like(x), pose=(0.0, 0.0, 0.0), max_m=6.0):
    """uint16 depth (decimated by STEP) seen by the camera with the robot at pose (x, y, yaw) in a world whose
    floor height is floor(x, y) (z of the robot base = 0) and that has axis-aligned boxes ((x0, y0, z0), (x1, y1,
    z1)) in world coordinates"""
    h, w = cam.height // STEP, cam.width // STEP
    v, u = np.mgrid[0:h, 0:w]
    u, v = (u + 0.5) * STEP - 0.5, (v + 0.5) * STEP - 0.5
    ray = np.stack([(u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy, np.ones_like(u)], -1).reshape(-1, 3)
    Rw = rotation(0, 0, pose[2])
    d = ray @ (Rw @ cam.R).T                                       # world direction per unit of optical depth
    o = Rw @ cam.t + np.array([pose[0], pose[1], 0.0])
    best = np.full(len(d), np.inf)
    # floor: march along the ray (it may step), first crossing
    s = np.linspace(0.05, max_m, 1200)
    p = o + s[None, :, None] * d[:, None, :]
    below = p[..., 2] <= floor(p[..., 0], p[..., 1])
    hit = below.any(1)
    best[hit] = s[below[hit].argmax(1)]
    for lo, hi in boxes:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            t0, t1 = (lo - o) / d, (hi - o) / d
        tmin = np.nanmax(np.minimum(t0, t1), 1)
        tmax = np.nanmin(np.maximum(t0, t1), 1)
        ok = (tmax >= tmin) & (tmin > 0)
        best = np.where(ok & (tmin < best), tmin, best)
    best[best > max_m] = 0
    return np.round(np.nan_to_num(best, posinf=0) * 1000).astype(np.uint16).reshape(h, w)


def obstacles_at(cam, frames, t0=0.0, dt=1 / 15):
    """DepthObstacles fed with (pose, depth) frames, odometry following the same poses"""
    dep = DepthObstacles(cam)
    t = t0
    for pose, depth in frames:
        dep.add_odometry(None, t, (pose[0], pose[1], 0.0), (0.0, 0.0, pose[2]))
        dep.add_odometry(None, t + dt / 2, (pose[0], pose[1], 0.0), (0.0, 0.0, pose[2]))
        assert dep.add_depth(t, depth)
        t += dt
    return dep, t


def check(dep, pose, now=None, guard=None):
    got = dep.points((pose[0], pose[1], 0.0), (0.0, 0.0, pose[2]))
    pts, newest = got
    guard = guard or camera_guard(body_height=BODY_H)
    return guard.check(level(pts, 0, 0), 0.0 if now is None else now - newest)


def test_projection_puts_the_floor_at_the_floor():
    cam = calibrated()
    pts = cam.points(render(cam))
    assert len(pts) > 5000
    assert abs(np.median(pts[:, 2]) + BODY_H) < 0.005 and np.abs(pts[:, 2] + BODY_H).max() < 0.02
    # the camera sees the floor only from ~1.07 m ahead of the base: why the guard needs a memory
    assert 0.95 < pts[:, 0].min() < 1.2


def test_flat_floor_is_clear_and_a_box_ahead_slows_then_stops():
    cam = calibrated()
    dep, _ = obstacles_at(cam, [((0, 0, 0), render(cam))])
    assert check(dep, (0, 0, 0)).state == "clear"
    box = ((0.95, -0.15, -BODY_H), (1.25, 0.15, -BODY_H + 0.30))
    dep, _ = obstacles_at(cam, [((0, 0, 0), render(cam, [box]))])
    o = check(dep, (0, 0, 0))
    assert o.state == "slow" and o.kind == "obstacle" and 0.9 < o.distance < 1.05
    # a box beside the corridor is not in the way
    side = ((0.9, 0.45, -BODY_H), (1.2, 0.75, -BODY_H + 0.3))
    dep, _ = obstacles_at(cam, [((0, 0, 0), render(cam, [side]))])
    assert check(dep, (0, 0, 0)).state == "clear"


def test_a_low_box_under_the_nose_is_remembered_while_the_robot_waits():
    cam = calibrated()
    box = ((1.0, -0.1, -BODY_H), (1.2, 0.1, -BODY_H + 0.12))      # 12 cm high, world frame
    frames = [((x, 0.0, 0.0), render(cam, [box], pose=(x, 0.0, 0.0))) for x in np.arange(0.0, 0.5, 0.025)]
    walked = (0.5, 0.0, 0.0)
    now_view = render(cam, [box], pose=walked)
    single, _ = obstacles_at(cam, [(walked, now_view)])
    assert check(single, walked).state == "clear"                  # the newest frame alone does not see it
    frames += [(walked, now_view)] * 120                           # 8 s standing still in front of it
    dep, _ = obstacles_at(cam, frames)
    o = check(dep, walked)
    assert o.state == "stop" and 0.45 < o.distance < 0.6


def test_what_went_away_is_forgotten_once_the_camera_sees_the_floor_there():
    cam = calibrated()
    person = ((1.0, -0.2, -BODY_H), (1.3, 0.2, -BODY_H + 0.9))
    gone = [((0, 0, 0), render(cam))]
    dep, _ = obstacles_at(cam, [((0, 0, 0), render(cam, [person]))] * 5 + gone * 2)
    before = len(dep.memory)
    # the floor seen behind it clears most of it at once; the rest falls on pixels that now have no depth (the
    # floor there is beyond the image's 6 m) and goes after blank_age
    dep, _ = obstacles_at(cam, [((0, 0, 0), render(cam, [person]))] * 5 + gone * 35)
    assert check(dep, (0, 0, 0)).state == "clear" and len(dep.memory) < before
    # a moment without depth there (glare, black cloth) does not clear it
    blank = render(cam)
    blank[:, blank.shape[1] // 3: 2 * blank.shape[1] // 3] = 0
    dep, _ = obstacles_at(cam, [((0, 0, 0), render(cam, [person]))] * 5 + [((0, 0, 0), blank)] * 2)
    assert check(dep, (0, 0, 0)).state == "slow"


def test_turning_carries_memory_with_the_odometry():
    cam = calibrated()
    box = ((1.0, -0.15, -BODY_H), (1.3, 0.15, -BODY_H + 0.3))
    frames = [((0, 0, 0), render(cam, [box]))]
    yaw = np.radians(70)                                           # the box is now far to the right, out of view
    frames.append(((0, 0, yaw), render(cam, [box], pose=(0, 0, yaw))))
    dep, _ = obstacles_at(cam, frames)
    pts, _ = dep.points((0, 0, 0), (0, 0, yaw))
    near = pts[(pts[:, 2] > -BODY_H + 0.1)]
    ang = np.degrees(np.arctan2(near[:, 1], near[:, 0]))
    assert len(near) > 10 and np.median(ang) < -55                 # remembered where it is: to the right
    assert check(dep, (0, 0, yaw)).state == "clear"                # not in the way of the new heading


def test_a_step_down_ahead_is_a_drop_and_stays_one_as_the_edge_comes_near():
    cam = calibrated()
    stairs_down = lambda x, y: np.where(x > 1.6, -BODY_H - 0.17, -BODY_H)  # noqa: E731
    seen = []
    frames = []
    for x in np.arange(0.0, 0.85, 0.05):            # walk towards the edge at 1.6 m
        frames.append(((x, 0.0, 0.0), render(cam, floor=stairs_down, pose=(x, 0.0, 0.0))))
        dep, _ = obstacles_at(cam, frames)
        seen.append((x, check(dep, (x, 0.0, 0.0))))
    hazards = [x for x, o in seen if o.kind == "drop"]
    # reported once it is inside the guard's 1.2 m (the lower floor shows ~0.25 m past the edge)
    assert hazards and hazards[0] < 0.71 and hazards == [x for x, _ in seen if x >= hazards[0]]
    last = seen[-1][1]                               # edge 0.8 m ahead: the lower floor is hidden by the edge now,
    assert last.kind == "drop" and last.distance < 1.1                  # but remembered


def test_no_depth_is_blind_and_old_depth_is_blind():
    guard = camera_guard(body_height=BODY_H)
    assert guard.check(None).state == "blind"
    cam = calibrated()
    dep, t = obstacles_at(cam, [((0, 0, 0), render(cam))])
    assert check(dep, (0, 0, 0), now=t + 1.0).state == "blind"


def test_worse_and_tags():
    clear, slow, stop = Obstacle("clear"), Obstacle("slow", 0.9), Obstacle("stop", 0.5)
    assert worse(clear, slow) is slow and worse(stop, slow) is stop and worse(None, slow) is slow
    assert worse(Obstacle("blind"), Obstacle("stop", 0.4)).state in ("blind", "stop")
    t = tagged(Obstacle("blind", message="雷达数据中断"), "depth")
    assert t.source == "depth" and t.message == "深度相机数据中断"
    assert tagged(Obstacle("stop", 0.4, message="前方 0.40 m 有障碍"), "depth").message.startswith("相机：")


def test_decode_raw_depth_reply():
    d = (np.arange(12, dtype="<u2") * 100).reshape(3, 4)
    got, seq, age = decode_u16(d.tobytes(), {"X-Width": "4", "X-Height": "3", "X-Seq": "7", "X-Age": "0.05"})
    assert (got == d).all() and seq == 7 and age == pytest.approx(0.05)


def test_calibration_file_matches_the_written_out_mounting():
    path = Path(__file__).resolve().parents[1] / "data/go2/d435i_extrinsic.json"
    if not path.exists():
        pytest.skip("no calibration file in this checkout")
    cam = DepthCamera.from_json(path)
    assert np.allclose(cam.R, calibrated().R, atol=2e-3) and np.allclose(cam.t, calibrated().t, atol=1e-3)


def test_without_memory_only_the_newest_frame_is_given():
    """on stairs the navigator asks for the newest frame only: remembered step faces stand in front of a climber"""
    from go2_depth import DepthObstacles

    d = DepthObstacles.__new__(DepthObstacles)
    d.lock = __import__("threading").Lock()
    d.frame = (5.0, np.array([[1.0, 0.0, 0.0]]))
    d.memory = np.array([[0.3, 0.0, 0.1], [0.4, 0.1, 0.1]])
    both, t = d.points((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    newest, t2 = d.points((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), memory=False)
    assert len(both) == 3 and newest.tolist() == [[1.0, 0.0, 0.0]] and t == t2 == 5.0
