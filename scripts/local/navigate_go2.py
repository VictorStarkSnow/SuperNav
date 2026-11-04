"""Follow a clearance-biased route with real torque-controlled locomotion."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path
import argparse, json, math, time, signal
import numpy as np
import mujoco
from run_go2 import Policy, ORDER, DEFAULT
from go2_planner import Planner

ROOT = Path(__file__).resolve().parents[2]


def write(path, data):
    t = path.with_suffix(".tmp")
    t.write_text(json.dumps(data))
    t.replace(path)


def run(route, out, seconds=240):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    statepath = out / "state.json"
    state = {
        "status": "loading",
        "stage": "physics",
        "message": "加载完整走廊动力学场景",
    }
    write(statepath, state)
    m = mujoco.MjModel.from_binary_path(str(ROOT / "data/go2/full.mjb"))
    # Match training's enabled_self_collisions=False; retain all robot-world contacts.
    dynamic = (m.geom_bodyid > 0) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
    m.geom_contype[dynamic] = 2
    m.geom_conaffinity[dynamic] = 1
    d = mujoco.MjData(m)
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
    d.qpos[:3] = path[0] + [0, 0, 0.4]
    v = path[min(8, len(path) - 1), :2] - path[0, :2]
    yaw = math.atan2(v[1], v[0])
    d.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    d.qpos[7:] = DEFAULT
    mujoco.mj_forward(m, d)
    policy = Policy()
    action = np.zeros(12)
    target = DEFAULT.copy()
    idx = 0
    frames = []
    base = m.body("base_link").id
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
            or d.qpos[2] < path[idx, 2] + 0.1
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
            # This public policy can settle into a standing attractor below ~0.35 m/s.
            # Keep a walking command until entering the explicit goal tolerance.
            speed = 0.45
            speed *= max(0, math.cos(error)) ** 3
            if abs(error) > 0.8:
                speed = 0
            cmd = (
                np.array([speed, 0, np.clip(error * 2, -0.8, 0.8)])
                if d.time > 1
                else np.zeros(3)
            )
            obs = np.concatenate(
                [
                    rot.T @ d.qvel[:3],
                    d.qvel[3:6],
                    rot.T @ [0, 0, -1],
                    cmd,
                    (d.qpos[7:] - DEFAULT)[ORDER],
                    d.qvel[6:][ORDER],
                    action,
                ]
            ).astype(np.float32)
            action = policy(obs)
            target = DEFAULT.copy()
            target[ORDER] += 0.25 * action
        raw = 25 * (target - d.qpos[7:]) - 0.5 * d.qvel[6:]
        lower = np.clip(-23.5 * (1 + d.qvel[6:] / 30), -23.5, 0)
        upper = np.clip(23.5 * (1 - d.qvel[6:] / 30), 0, 23.5)
        d.ctrl[:] = np.clip(raw, lower, upper)[m.actuator_trnid[:, 0] - 1]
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
                contacts.extend(n for n in names if n in ("FL", "FR", "RL", "RR"))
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
        "robot_self_collisions": False,
        "obstacle_contact_frames": wall_contacts,
        "start": path[0].tolist(),
        "end": d.qpos[:3].tolist(),
        "plan": route,
        "policy": "isaac-go2-ros2 flat_model_6800",
        "scene": {"goal": path[-1].tolist()},
        "sensor_mode": "MuJoCo physics; pending Habitat-GS composition",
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
    p.add_argument("--seconds", type=float, default=240)
    a = p.parse_args()
    r = run(json.loads(a.route.read_text()), a.out, a.seconds)
    if r["status"] != "reached":
        raise SystemExit(1)
