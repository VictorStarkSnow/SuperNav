"""Use registered mesh depth to occlude MuJoCo geometry in real Habitat-GS RGB."""

from supernav.local_runtime import environment_python
from pathlib import Path
import argparse, json, math
import numpy as np
import habitat_sim as hs
import magnum as mn
import quaternion
from PIL import Image

# imageio is supplied from the Go2 environment only for the ffmpeg subprocess encoder.
import subprocess, sys
from supernav.backends.habitat.simulator.configuration import make_simulator

ROOT = Path(__file__).resolve().parents[2]


def render(out):
    out = Path(out)
    meta = json.loads((out / "camera.json").read_text())
    assets = ROOT / "data/scanner/zoulang"
    cfg = hs.SimulatorConfiguration()
    cfg.scene_id = str(assets / "zoulang.stage_config.json")
    cfg.gpu_device_id = 1
    cfg.enable_physics = False
    agent = hs.agent.AgentConfiguration()
    specs = []
    for name, kind in [("rgb", hs.SensorType.COLOR), ("depth", hs.SensorType.DEPTH)]:
        s = hs.CameraSensorSpec()
        s.uuid = name
        s.sensor_type = kind
        s.resolution = [meta["height"], meta["width"]]
        s.position = mn.Vector3(0)
        s.hfov = mn.Deg(meta["hfov"])
        s.near = 0.01
        s.far = 100
        specs.append(s)
    agent.sensor_specifications = specs
    ffmpeg = subprocess.check_output(
        [
            environment_python("supernav-go2"),
            "-c",
            "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())",
        ],
        text=True,
    ).strip()
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{meta['width']}x{meta['height']}",
        "-r",
        str(meta["fps"]),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out / "rollout.mp4"),
    ]
    encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    transform = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    stats = []
    try:
        with make_simulator(
            hs.Configuration(cfg, [agent]), gaussian_asset=assets / "scene.gs.ply"
        ) as sim:
            for i in range(meta["frames"]):
                f = np.load(out / "foreground" / f"{i:05d}.npz")
                state = hs.AgentState()
                state.position = transform @ f["position"]
                state.rotation = quaternion.from_rotation_matrix(
                    transform @ f["rotation"]
                )
                sim.get_agent(0).set_state(state)
                obs = sim.get_sensor_observations()
                background = obs["rgb"][:, :, :3].copy()
                scene_depth = obs["depth"]
                robot_depth = f["depth"].astype(np.float32)
                valid = f["mask"]
                visible = valid & (
                    (scene_depth <= 0) | (robot_depth <= scene_depth + 0.01)
                )
                background[visible] = f["rgb"][visible]
                encoder.stdin.write(background.tobytes())
                stats.append(
                    {
                        "frame": i,
                        "foreground_pixels": int(valid.sum()),
                        "visible_pixels": int(visible.sum()),
                        "occluded_pixels": int((valid & ~visible).sum()),
                        "mesh_depth_coverage": float(np.mean(scene_depth > 0)),
                    }
                )
                if i in (0, min(30, meta["frames"] - 1), meta["frames"] - 1):
                    Image.fromarray(background).save(out / f"composite-{i:05d}.jpg")
                    if i == min(30, meta["frames"] - 1):
                        Image.fromarray(background).save(out / "preview.jpg")
                if i % 50 == 0:
                    print("gaussian", i, meta["frames"], flush=True)
    finally:
        encoder.stdin.close()
        code = encoder.wait()
    if code:
        raise RuntimeError("Video encoder failed")
    report = {
        "renderer": "Habitat-GS RGB + registered measured mesh depth + MuJoCo robot/obstacle RGB and metric depth",
        "intrinsics": meta,
        "frames": stats,
        "occluded_pixels": sum(s["occluded_pixels"] for s in stats),
        "shadow_compositing": False,
    }
    (out / "composition.json").write_text(json.dumps(report))
    summary = json.loads((out / "summary.json").read_text())
    summary["sensor_mode"] = (
        "Habitat-GS RGB + depth-tested MuJoCo " + summary.get("robot", "go2").upper()
    )
    summary["render_fps"] = meta["fps"]
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    render(a.out)
