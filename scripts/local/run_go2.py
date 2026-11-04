"""Torque-driven Go2 rollout. The free base is initialized once, never teleported."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path
import argparse, json, time
import numpy as np
import mujoco
import imageio.v2 as imageio

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "data/go2"
# Isaac Lab breadth-first joint order -> MuJoCo qpos joint order.
# The actuator order differs again; resolve it from actuator_trnid below.
ORDER = np.array([0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11])
DEFAULT = np.array([0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5])


class Policy:
    def __init__(self):
        self.w = np.load(ASSETS / "policy.npz")

    def __call__(self, x):
        for i in (0, 2, 4, 6):
            x = self.w[f"actor.{i}.weight"] @ x + self.w[f"actor.{i}.bias"]
            if i != 6:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--flat", action="store_true")
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--video", action="store_true")
    p.add_argument("--out", default="latest")
    a = p.parse_args()
    out = ASSETS / a.out
    out.mkdir(exist_ok=True)
    scene = json.loads((ASSETS / "scene.json").read_text())
    print("Loading model", flush=True)
    m = mujoco.MjModel.from_xml_path(
        str(ASSETS / ("flat.xml" if a.flat else "corridor.xml"))
    )
    d = mujoco.MjData(m)
    start = np.zeros(3) if a.flat else np.array(scene["start"])
    yaw = 0 if a.flat else scene["heading"]
    goal = start[:2] + np.array([np.cos(yaw), np.sin(yaw)]) * 5
    d.qpos[:3] = start + [0, 0, 0.4]
    d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    d.qpos[7:] = DEFAULT
    mujoco.mj_forward(m, d)
    policy = Policy()
    action = np.zeros(12)
    target = DEFAULT.copy()
    states = []
    frames = []
    renderer = mujoco.Renderer(m, 480, 720) if a.video else None
    writer = (
        imageio.get_writer(out / "rollout.mp4", fps=25, codec="libx264", quality=7)
        if a.video
        else None
    )
    cam = mujoco.MjvCamera()
    cam.distance = 3
    cam.azimuth = 135
    cam.elevation = -25
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0
    base = m.body("base_link").id
    max_tilt = 0
    status = "timeout"
    begin = time.time()
    foot_contacts = set()
    touches = []
    print("Running", m.ngeom, "geoms", flush=True)
    for k in range(int(a.seconds / m.opt.timestep)):
        rot = d.xmat[base].reshape(3, 3)
        tilt = float(np.arccos(np.clip(rot[2, 2], -1, 1)))
        max_tilt = max(max_tilt, tilt)
        if tilt > 1.0 or d.qpos[2] < start[2] + 0.12 or not np.isfinite(d.qpos).all():
            status = "fallen"
            break
        if k % 10 == 0:
            delta = goal - d.qpos[:2]
            heading = np.arctan2(rot[1, 0], rot[0, 0])
            err = (np.arctan2(delta[1], delta[0]) - heading + np.pi) % (
                2 * np.pi
            ) - np.pi
            speed = min(0.45, float(np.linalg.norm(delta)) * 0.7)
            cmd = (
                np.array(
                    [speed * max(0, np.cos(err)), 0, np.clip(err * 1.5, -0.6, 0.6)]
                )
                if d.time > 1
                else np.zeros(3)
            )
            if np.linalg.norm(delta) < 0.18:
                cmd[:] = 0
            obs = np.concatenate(
                [
                    rot.T @ d.qvel[:3],
                    d.qvel[3:6],
                    rot.T @ np.array([0, 0, -1]),
                    cmd,
                    (d.qpos[7:] - DEFAULT)[ORDER],
                    d.qvel[6:][ORDER],
                    action,
                ]
            ).astype(np.float32)
            action = policy(obs)
            target = DEFAULT.copy()
            target[ORDER] += 0.25 * action
        # DC motor torque-speed envelope matching Isaac Lab's Go2 actuator.
        raw = 25 * (target - d.qpos[7:]) - 0.5 * d.qvel[6:]
        lower = np.clip(-23.5 * (1 + d.qvel[6:] / 30), -23.5, 0)
        upper = np.clip(23.5 * (1 - d.qvel[6:] / 30), 0, 23.5)
        d.ctrl[:] = np.clip(raw, lower, upper)[m.actuator_trnid[:, 0] - 1]
        mujoco.mj_step(m, d)
        if k % 20 == 0:
            contact = []
            for c in d.contact:
                for gid in (c.geom1, c.geom2):
                    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                    if name in ("FL", "FR", "RL", "RR"):
                        contact.append(name)
                        foot_contacts.add(name)
            states.append(
                {
                    "t": float(d.time),
                    "qpos": d.qpos.tolist(),
                    "velocity": d.qvel[:6].tolist(),
                    "torque": d.ctrl.tolist(),
                    "tilt": tilt,
                    "contacts": contact,
                    "ncon": int(d.ncon),
                }
            )
            if renderer:
                cam.lookat[:] = d.qpos[:3]
                renderer.update_scene(d, camera=cam, scene_option=opt)
                frame = renderer.render()
                writer.append_data(frame)
                if k == 1000:
                    imageio.imwrite(out / "preview.jpg", frame)
        if d.time > 2 and np.linalg.norm(goal - d.qpos[:2]) < 0.18:
            status = "reached"
            break
    if writer:
        writer.close()
        renderer.close()
    distance = float(np.linalg.norm(d.qpos[:2] - start[:2]))
    summary = {
        "status": status,
        "sim_seconds": float(d.time),
        "wall_seconds": time.time() - begin,
        "displacement_m": distance,
        "goal_error_m": float(np.linalg.norm(goal - d.qpos[:2])),
        "max_tilt_deg": float(np.degrees(max_tilt)),
        "start": start.tolist(),
        "end": d.qpos[:3].tolist(),
        "frames": len(states),
        "physics_hz": 500,
        "policy_hz": 50,
        "render_fps": 25,
        "policy": "isaac-go2-ros2 flat_model_6800; community Isaac Lab policy",
        "robot": "unitreerobotics/unitree_mujoco Go2",
        "scene": "flat smoke test" if a.flat else scene,
        "base_teleports_after_init": 0,
        "foot_contact_frames": {
            name: sum(name in s["contacts"] for s in states)
            for name in ("FL", "FR", "RL", "RR")
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "trajectory.json").write_text(json.dumps(states))
    print(json.dumps(summary, indent=2), flush=True)
    if status == "fallen":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
