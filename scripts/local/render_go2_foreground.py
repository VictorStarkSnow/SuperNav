"""Render physical robot poses and registered camera/depth for GS composition."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path
import argparse, json, math
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[2]


def render(out, limit=None, robot="go2"):
    out = Path(out)
    frames = json.loads((out / "trajectory.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    folder = out / "foreground"
    folder.mkdir(exist_ok=True)
    m = mujoco.MjModel.from_xml_path(str(ROOT / f"data/{robot}/robot.xml"))
    d = mujoco.MjData(m)
    for i, ob in enumerate(summary["plan"].get("obstacles", [])):
        gid = m.geom(f"obstacle_{i}").id
        m.geom_pos[gid] = [ob["center"][0], -ob["center"][1], ob["base_height"] + 0.3]
        m.geom_size[gid] = [*[x / 2 for x in ob.get("size", [0.4, 0.4])], 0.3]
    renderer = mujoco.Renderer(m, 360, 640)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0
    base = m.body("pelvis" if robot == "g1" else "base_link").id
    for i, frame in enumerate(frames[:limit]):
        d.qpos[:] = frame["qpos"]
        mujoco.mj_forward(m, d)
        rot = d.xmat[base].reshape(3, 3)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        forward = np.array([math.cos(yaw), math.sin(yaw), 0])
        left = np.array([-forward[1], forward[0], 0])
        distance = 1.7 if robot == "g1" else 1.05
        eye = (
            d.qpos[:3]
            - forward * distance
            + left * 0.3
            + [0, 0, 0.55 if robot == "g1" else 0.65]
        )
        target = d.qpos[:3] + forward * 0.15 + [0, 0, -0.1 if robot == "g1" else 0.05]
        direction = target - eye
        direction /= np.linalg.norm(direction)
        right = np.cross(direction, [0, 0, 1])
        right /= np.linalg.norm(right)
        up = np.cross(right, direction)
        rotation = np.column_stack([right, up, -direction])
        m.cam_pos[0] = eye
        mujoco.mju_mat2Quat(m.cam_quat[0], rotation.ravel())
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, camera=0, scene_option=opt)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().copy()
        renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering()
        seg = renderer.render()
        mask = seg[:, :, 0] >= 0
        renderer.disable_segmentation_rendering()
        np.savez_compressed(
            folder / f"{i:05d}.npz",
            rgb=rgb,
            depth=depth.astype(np.float16),
            mask=mask,
            position=eye,
            rotation=rotation,
        )
        if i % 50 == 0:
            print("foreground", i, len(frames), flush=True)
    renderer.close()
    (out / "camera.json").write_text(
        json.dumps(
            {
                "width": 640,
                "height": 360,
                "vfov": 55,
                "hfov": math.degrees(
                    2 * math.atan(640 / 360 * math.tan(math.radians(55) / 2))
                ),
                "fps": summary["render_fps"],
                "frames": min(len(frames), limit or len(frames)),
                "frame_pose_alignment": "one exact recorded MuJoCo qpos and camera pose per video frame",
                "camera": "right/up/back axes; Habitat position and rotation = T @ MuJoCo, T=[[1,0,0],[0,0,1],[0,-1,0]]",
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--robot", choices=["go2", "g1"], default="go2")
    a = p.parse_args()
    render(a.out, a.limit, a.robot)
