"""MuJoCo multi-floor simulation smoke tests. Skipped without mujoco, the Go2 model or the exported policy."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "data/go2/multifloor"
if not (ASSETS / "scene.xml").exists() or not (ROOT / "data/go2/policy_rough.npz").exists():
    pytest.skip("run export_go2_policy.py --model rough and prepare_multifloor_sim.py first", allow_module_level=True)
sys.path.insert(0, str(ROOT / "scripts/local"))
import go2_multifloor_sim as sim  # noqa: E402


def test_height_scan_sees_flat_floor_steps_and_ignores_the_storey_above():
    m = mujoco.MjModel.from_xml_path(str(ASSETS / "scene.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    scan = sim.HeightScan(m)
    flat = scan(d, np.array([3.0, 6.5, 0.4]), 0.0)                  # open floor on F1, F2's slab is overhead
    assert flat.shape == (187,) and np.allclose(flat, 0.4 - 0.5, atol=1e-6)
    upstairs = scan(d, np.array([3.0, 6.5, 3.4]), 0.0)              # same spot one storey up
    assert np.allclose(upstairs, -0.1, atol=1e-6)
    steps = scan(d, np.array([8.6, 0.6, 0.4]), 0.0).reshape(11, 17)  # in front of flight A, facing +x
    assert np.allclose(steps[:, :12], -0.1, atol=1e-6)              # floor up to x = 8.9
    assert np.allclose(steps[5, 13:16], -0.1 - 0.15, atol=1e-6)     # first tread 9.0..9.3 is 15 cm higher
    assert np.all(np.diff(steps[5, 12:]) <= 1e-9)                   # rising ahead, never a pit
    assert np.allclose(steps, steps[5], atol=1e-6)                  # cells behind the lane walls copy the lane


def test_short_same_floor_run_reaches_the_goal(tmp_path):
    request = {"start": {"floor": "F2", "position": [6.5, 1.5]}, "goal": {"floor": "F2", "position": [8.0, 1.5]}}
    s = sim.run(request, tmp_path, seconds=30, policy="rough")
    assert s["status"] == "reached" and s["final_floor"] == "F2" and s["goal_error_m"] < 0.25
    assert abs(s["end"][2] - (3.0 + sim.STAND)) < 0.08               # walking on the second storey, not fallen
    assert json.loads((tmp_path / "state.json").read_text())["status"] == "completed"
    # by default the real robot's Navigator drove it, on leg odometry and the emulated lidar
    assert s["localization"].startswith("real Navigator") and s["relocalization"]["accepted"] > 0
    assert s["localization_error_m"]["max"] < 0.15 and s["cloud_buffer"]["robot_clock"] > 0
    assert (tmp_path / "navigator.jsonl").exists()
    truth = sim.run(request, tmp_path / "truth", seconds=30, policy="rough", localization="truth")
    assert truth["status"] == "reached" and "localization_error_m" not in truth


def test_leg_odometry_follows_the_robot_from_its_joints_feet_and_imu(tmp_path):
    request = {"start": {"floor": "F1", "position": [1.5, 6.5]}, "goal": {"floor": "F1", "position": [6.5, 6.5]}}
    s = sim.run(request, tmp_path, seconds=30, policy="moe", localization="truth")
    assert s["status"] == "reached"
    frames = json.loads((tmp_path / "trajectory.json").read_text())
    walked = np.subtract(frames[-1]["qpos"][:2], frames[0]["qpos"][:2])
    odo = np.subtract(frames[-1]["odometry"][:2], frames[0]["odometry"][:2])
    assert np.linalg.norm(odo) == pytest.approx(np.linalg.norm(walked), rel=0.08)   # a few percent off, not exact
    assert abs(frames[-1]["odometry"][2]) < 0.1                                    # flat floor: no height gained
    assert s["odometry"]["no_contact"] < 0.2 * s["odometry"]["steps"]


def test_obstacle_guard_stops_the_robot_in_front_of_what_the_lidar_sees(tmp_path):
    # the route ends going +y along x = 7 (from y 4 to 6); a box across it, from y 5.2 to 5.6, only the lidar sees
    request = {"start": {"floor": "F2", "position": [3.0, 6.0]}, "goal": {"floor": "F2", "position": [7.0, 6.0]}}
    s = sim.run(request, tmp_path, seconds=30, policy="moe", phantoms=[(7.0, 5.4, 3.0, 1.2, 0.4, 0.9)])
    assert s["status"] in ("timeout", "blocked", "fault") and s["obstacle_stop_steps"] > 0
    frames = json.loads((tmp_path / "trajectory.json").read_text())
    assert max(f["qpos"][1] for f in frames if f["qpos"][0] > 6.5) < 5.2 - 0.3     # the nose stays short of it
    assert s["localization_error_m"]["max"] < 0.2               # the box, not in the map, did not pull the pose


def _yaw(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_l1_lidar_agrees_with_single_rays():
    """mj_multiRay alone skips long boxes right next to the sensor (the lidar saw through floors); the emulated L1
    must agree with mj_ray, ray by ray"""
    m = mujoco.MjModel.from_xml_path(str(ASSETS / "scene.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    lidar = sim.L1Lidar(m, noise=0.0)
    for base, yaw in [((8.5, 4.8, 3.32), 0.64), ((9.8, 0.5, 0.7), 0.0), ((3.0, 6.5, 0.32), 2.0)]:
        R = _yaw(yaw)
        pts = lidar(d, np.array(base), R)
        origin = np.array(base) + R @ np.array(lidar.XYZ)
        gid = np.array([-1], np.int32)
        ref = np.array([mujoco.mj_ray(m, d, origin, R @ v, lidar.group, 1, -1, gid) for v in lidar.dirs_body])
        ref = ref[(ref > 0.1) & (ref < lidar.max_range)]
        assert len(pts) == len(ref)
        assert np.allclose(np.sort(np.linalg.norm(pts - np.array(lidar.XYZ), axis=1)), np.sort(ref), atol=1e-6)


def test_guard_stops_before_the_stairwell_edge_with_the_emulated_lidar():
    """walking at the opening of the stairwell on F2 (x 9..13.1, y 0..2.5), head on: stop with the edge 0.6-1.0 m
    ahead of the base; walking along the floor of F2 elsewhere finds no drop or hole (a wall, yes)"""
    from go2_lidar import ObstacleGuard, voxel_downsample

    m = mujoco.MjModel.from_xml_path(str(ASSETS / "scene.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    lidar, guard = sim.L1Lidar(m), ObstacleGuard(body_height=0.37)
    R = _yaw(-np.pi / 2)                                         # facing -y
    # the stairwell's low parapet (0.1-0.45 m) is an obstacle at the same place: with obstacles stopping at 0.75 m like
    # drops, either may be the first reason. Check the stop, then the drop/hole alone (obstacles off: max_height)
    for g, kinds in ((guard, ("hole", "drop", "obstacle")), (ObstacleGuard(body_height=0.37, max_height=0.0), ("hole", "drop"))):
        stopped_at = None
        for y in np.arange(4.0, 2.6, -0.02):
            pts = voxel_downsample(np.vstack([lidar(d, np.array([11.0, y, 3.37]), R) for _ in range(3)]), 0.05)
            o = g.check(pts)
            if o.state == "stop":
                stopped_at = y - 2.5
                assert o.kind in kinds
                break
        assert stopped_at is not None and 0.6 <= stopped_at <= 1.0
    # open floor of F2, facing +x, up to the wall at x ~5 (closer than ~0.45 m the base would be in reach of it: the
    # guard has long stopped the robot, and points nearer than its `near` are the robot itself)
    for x in np.arange(2.0, 4.75, 0.25):
        pts = voxel_downsample(np.vstack([lidar(d, np.array([x, 6.5, 3.37]), _yaw(0.0)) for _ in range(3)]), 0.05)
        assert guard.check(pts).kind not in ("hole", "drop")


def test_scene_cloud_is_the_building_surface():
    m = mujoco.MjModel.from_xml_path(str(ASSETS / "scene.xml"))
    cloud = sim.scene_cloud(m, spacing=0.1)
    near = cloud[np.hypot(cloud[:, 0] - 3.0, cloud[:, 1] - 6.5) < 0.3]
    assert np.isclose(near[:, 2], 0.0, atol=1e-6).any() and np.isclose(near[:, 2], 3.0, atol=1e-6).any()  # F1, F2
    assert len(sim.voxel_downsample(cloud, 0.1)) == len(cloud) if hasattr(sim, "voxel_downsample") else True


def test_blind_moe_policy_matches_its_layout_and_walks_a_short_route(tmp_path):
    weights = ROOT / "data/go2/policy_moe_cts.npz"
    if not weights.exists():
        pytest.skip("run export_go2_moe_policy.py first")
    from go2_moe_policy import DEFAULT, MoECtsPolicy

    policy = MoECtsPolicy(weights)
    assert policy.history.shape == (5, 45)
    target = policy(np.zeros(3), [0, 0, -1], np.array([5.0, 0.0, 0.0]), DEFAULT, np.zeros(12))
    assert target.shape == (12,) and np.isfinite(target).all()
    assert policy.history[-1, 6] == pytest.approx(2.0)               # command clipped to 1 m/s, scaled by 2
    assert np.allclose(policy.history[:-1], 0) and np.allclose(policy.history[-1, 3:6], [0, 0, -1])
    first = policy.action.copy()
    policy.reset()
    again = policy(np.zeros(3), [0, 0, -1], np.array([5.0, 0.0, 0.0]), DEFAULT, np.zeros(12))
    assert np.allclose(again, target) and np.allclose(policy.action, first)   # reset clears history and action
    request = {"start": {"floor": "F2", "position": [6.5, 1.5]}, "goal": {"floor": "F2", "position": [8.0, 1.5]}}
    s = sim.run(request, tmp_path, seconds=30, policy="moe")
    assert s["status"] == "reached" and "moe" in s["policy"] and s["goal_error_m"] < 0.25
    assert abs(s["end"][2] - (3.0 + sim.MoELocomotion.stand)) < 0.08


def test_sensors_read_the_official_imu_and_joints_with_noise_bias_and_latency():
    m = mujoco.MjModel.from_xml_path(str(ASSETS / "scene.xml"))
    d = mujoco.MjData(m)
    d.qpos[:3] = [3.0, 6.5, 0.4]
    q = np.array([0.97, 0.1, -0.15, 0.2])
    d.qpos[3:7] = q / np.linalg.norm(q)
    d.qpos[7:] = sim.DEFAULT
    d.qvel[:6] = [0.3, -0.2, 0.1, 0.5, -0.7, 0.9]
    mujoco.mj_forward(m, d)
    R = d.xmat[m.body("base_link").id].reshape(3, 3)
    ideal = sim.Sensors(m, ideal=True)
    ideal.sample(d)
    s = ideal.read()
    assert np.allclose(s["ang_vel"], d.qvel[3:6]) and np.allclose(s["gravity"], R.T @ [0, 0, -1])
    assert np.allclose(s["joint_pos"], d.qpos[7:]) and np.allclose(s["joint_vel"], d.qvel[6:])  # MuJoCo joint order
    assert ideal.action_delay == 0.0 and np.allclose(ideal.height_noise(5), 0)
    noisy = sim.Sensors(m, seed=3, latency=0.01, action_delay=(0.0, 0.02))
    first = d.qpos[7:].copy()
    noisy.sample(d)
    for _ in range(4):                                          # 4 more steps of 2 ms: still within the 10 ms latency
        d.qpos[7:] += 0.1
        mujoco.mj_forward(m, d)
        noisy.sample(d)
    r = noisy.read()
    assert np.all(np.abs(r["joint_pos"] - first) <= sim.NOISE["dof_pos"] + 1e-9)               # the old reading
    assert np.all(np.abs(r["ang_vel"] - d.qvel[3:6]) <= sim.NOISE["ang_vel"] + 4 * sim.BIAS["gyro"])
    assert np.linalg.norm(r["gravity"]) == pytest.approx(1.0) and not np.allclose(r["gravity"], R.T @ [0, 0, -1])
    delays = [noisy.action_delay for _ in range(200)]
    assert 0.0 <= min(delays) < 0.002 and 0.018 < max(delays) <= 0.02
