"""Follow a clearance-biased route with real torque-controlled locomotion."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path
import argparse, json, math, time, signal
import numpy as np
import mujoco
from g1_policy import G1Policy
from go2_planner import Planner

ROOT = Path(__file__).resolve().parents[2]


def write(path, data):
    t = path.with_suffix(".tmp")
    t.write_text(json.dumps(data))
    t.replace(path)


def run(route, out, seconds=480, live=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    statepath = out / "state.json"
    state = {
        "status": "loading",
        "stage": "physics",
        "message": "加载完整走廊动力学场景",
    }
    write(statepath, state)
    m = mujoco.MjModel.from_binary_path(str(ROOT / "data/g1/full.mjb"))
    d = mujoco.MjData(m)
    policy = G1Policy(m)
    planner = Planner(route.get("obstacles", []))
    path = np.array(route["path"])[:, [0, 2, 1]]
    path[:, 1] *= -1
    for i, ob in enumerate(route.get("obstacles", [])):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"obstacle_{i}")
        if gid < 0:
            raise ValueError("Model has no obstacle slots; rebuild full model")
        m.geom_pos[gid] = [ob["center"][0], -ob["center"][1], float(path[0, 2]) + 0.3]
        m.geom_size[gid] = [
            ob.get("size", [0.4, 0.4])[0] / 2,
            ob.get("size", [0.4, 0.4])[1] / 2,
            0.3,
        ]
        ob["base_height"] = float(path[0, 2])
    d.qpos[:3] = path[0] + [0, 0, 0.79]
    v = path[min(8, len(path) - 1), :2] - path[0, :2]
    yaw = math.atan2(v[1], v[0])
    d.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    policy.initialize(d)
    mujoco.mj_forward(m, d)
    idx = 0
    frames = []
    base = policy.base
    status = "timeout"
    started = time.time()
    max_tilt = 0
    wall_contacts = 0
    distance = 0
    last = d.qpos[:3].copy()
    last_progress = 0.0
    last_progress_pos = last.copy()
    cancelled = False

    def cancel(*_):
        nonlocal cancelled
        cancelled = True

    signal.signal(signal.SIGTERM, cancel)
    camera = None
    try:
        if live:
            from g1_live import LiveCamera

            camera = LiveCamera(out, route)
        for k in range(int(seconds / 0.002)):
            if cancelled:
                status = "cancelled"
                break
            rot = d.xmat[base].reshape(3, 3)
            tilt = float(np.arccos(np.clip(rot[2, 2], -1, 1)))
            max_tilt = max(max_tilt, tilt)
            if (
                not np.isfinite(d.qpos).all()
                or tilt > 1.0
                or d.qpos[2] < path[idx, 2] + 0.45
            ):
                status = "fallen"
                break
            if k % 10 == 0:
                near = np.linalg.norm(
                    path[idx : min(idx + 25, len(path)), :2] - d.qpos[:2], axis=1
                )
                idx += int(near.argmin())
                target_idx = idx
                while (
                    target_idx < len(path) - 1
                    and np.linalg.norm(path[target_idx, :2] - d.qpos[:2]) < 0.4
                ):
                    target_idx += 1
                while target_idx > idx + 1 and not planner.clear_line(
                    planner.cell([d.qpos[0], -d.qpos[1]]),
                    planner.cell([path[target_idx, 0], -path[target_idx, 1]]),
                ):
                    target_idx -= 1
                delta = path[target_idx, :2] - d.qpos[:2]
                heading = math.atan2(rot[1, 0], rot[0, 0])
                error = (math.atan2(delta[1], delta[0]) - heading + math.pi) % (
                    2 * math.pi
                ) - math.pi
                remaining = np.linalg.norm(path[-1, :2] - d.qpos[:2])
                near_end = idx > len(path) - 10
                # G1 is holonomic: combine lateral stepping with the policy's limited yaw rate.
                # Slowing forward speed alone falls into this policy's standing dead zone.
                cmd = (
                    np.array(
                        [
                            0.35 * math.cos(error),
                            np.clip(0.35 * math.sin(error), -0.3, 0.3),
                            np.clip(error * 1.2, -0.2, 0.2),
                        ]
                    )
                    if d.time > 1
                    else np.zeros(3)
                )
                policy.update(d, cmd)
            d.ctrl[:] = policy.torque(m, d)
            mujoco.mj_step(m, d)
            if k % 50 == 0:
                distance += float(np.linalg.norm(d.qpos[:2] - last[:2]))
                last = d.qpos[:3].copy()
                contacts = []
                obstacle_contact = False
                for c in d.contact:
                    names = [
                        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                        for g in (c.geom1, c.geom2)
                    ]
                    contacts.extend(
                        side
                        for side in ("left", "right")
                        if any(
                            n.startswith(side + "_ankle_roll_link_collision")
                            for n in names
                        )
                    )
                    if any(n.startswith("obstacle_") for n in names):
                        obstacle_contact = True
                wall_contacts += int(obstacle_contact)
                frames.append(
                    {
                        "t": float(d.time),
                        "qpos": d.qpos.tolist(),
                        "tilt": tilt,
                        "contacts": list(set(contacts)),
                        "ncon": int(d.ncon),
                        "torque": d.ctrl.tolist(),
                        "command": cmd.tolist(),
                        "path_index": idx,
                    }
                )
                if camera:
                    camera.capture(frames[-1], lambda: cancelled)
            if k % 500 == 0:
                state.update(
                    status="running",
                    sim_seconds=float(d.time),
                    position=[float(d.qpos[0]), float(d.qpos[2]), float(-d.qpos[1])],
                    progress=idx / max(1, len(path) - 1),
                    message="关节动力学导航中",
                )
                write(statepath, state)
            if d.time - last_progress > 10:
                if np.linalg.norm(d.qpos[:2] - last_progress_pos[:2]) < 0.15:
                    status = "blocked"
                    break
                last_progress = d.time
                last_progress_pos = d.qpos[:3].copy()
            if (
                idx >= len(path) - 6
                and d.time > 2
                and np.linalg.norm(path[-1, :2] - d.qpos[:2]) < 0.2
            ):
                status = "reached"
                break
    finally:
        if camera:
            camera.close()
    summary = {
        "status": status,
        "sim_seconds": float(d.time),
        "wall_seconds": time.time() - started,
        "path_length_m": distance,
        "displacement_m": float(np.linalg.norm(d.qpos[:2] - path[0, :2])),
        "goal_error_m": float(np.linalg.norm(d.qpos[:2] - path[-1, :2])),
        "max_tilt_deg": math.degrees(max_tilt),
        "frames": len(frames),
        "render_fps": 10,
        "physics_hz": 500,
        "policy_hz": 50,
        "base_teleports_after_init": 0,
        "robot_self_collisions": True,
        "obstacle_contact_frames": wall_contacts,
        "start": path[0].tolist(),
        "end": d.qpos[:3].tolist(),
        "plan": route,
        "policy": "official unitree_rl_lab G1 velocity/v0",
        "robot": "g1",
        "joint_names": [m.joint(i).name for i in range(1, m.njnt)],
        "torque_limits": m.actuator_ctrlrange[:, 1].tolist(),
        "scene": {"goal": path[-1].tolist()},
        "sensor_mode": "MuJoCo physics; pending Habitat-GS composition",
    }
    if live:
        summary["live_camera"] = {
            "enabled": True,
            "mount": "torso_link",
            "offset_m": [0.16, 0, 0.25],
            "width": 640,
            "height": 360,
            "vfov": 55,
            "simulation_hz": 10,
            "synchronous": True,
            "navigation_uses_images": False,
        }
    write(out / "trajectory.json", frames)
    write(out / "summary.json", summary)
    write(statepath, dict(state, status=status, stage="physics", message=status))
    print(
        json.dumps({k: v for k, v in summary.items() if k not in ("plan",)}), flush=True
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--route", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=480)
    a = p.parse_args()
    r = run(json.loads(a.route.read_text()), a.out, a.seconds)
    if r["status"] != "reached":
        raise SystemExit(1)
