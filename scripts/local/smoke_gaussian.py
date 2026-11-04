"""Render a synthetic Gaussian target to verify native CUDA splatting on SM120."""

import json
from pathlib import Path
import numpy as np
from PIL import Image
import habitat_sim
import magnum as mn

root = Path(__file__).resolve().parents[2]
out = root / "data/reproduction/habitat"
out.mkdir(parents=True, exist_ok=True)
props = (
    ["x", "y", "z", "nx", "ny", "nz"]
    + [f"f_dc_{i}" for i in range(3)]
    + [f"f_rest_{i}" for i in range(45)]
    + ["opacity"]
    + [f"scale_{i}" for i in range(3)]
    + [f"rot_{i}" for i in range(4)]
)
pts = []
for y in np.linspace(-1, 1, 25):
    for x in np.linspace(-1, 1, 25):
        rgb = np.array([0.95, 0.25 + 0.5 * (x + 1) / 2, 0.15 + 0.4 * (y + 1) / 2])
        pts.append(
            [
                x,
                y,
                -3,
                0,
                0,
                1,
                *((rgb - 0.5) / 0.28209479177387814),
                *([0] * 45),
                4,
                *([np.log(0.045)] * 3),
                1,
                0,
                0,
                0,
            ]
        )
scene = root / "data/habitat-smoke/synthetic.gs.ply"
with scene.open("wb") as f:
    f.write(
        (
            "ply\nformat binary_little_endian 1.0\nelement vertex "
            + str(len(pts))
            + "\n"
            + "".join("property float " + p + "\n" for p in props)
            + "end_header\n"
        ).encode()
    )
    f.write(np.asarray(pts, dtype="<f4").tobytes())
cfg = habitat_sim.SimulatorConfiguration()
cfg.scene_id = "NONE"
cfg.gpu_device_id = 1
cfg.enable_physics = False
agent = habitat_sim.agent.AgentConfiguration()
sensors = []
for name, kind in [
    ("rgb", habitat_sim.SensorType.COLOR),
    ("depth", habitat_sim.SensorType.DEPTH),
]:
    s = habitat_sim.CameraSensorSpec()
    s.uuid = name
    s.sensor_type = kind
    s.resolution = [256, 256]
    s.position = mn.Vector3(0, 0, 0)
    sensors.append(s)
agent.sensor_specifications = sensors
with habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent])) as sim:
    helper = habitat_sim.RenderInstanceHelper(sim, use_xyzw_orientations=False)
    helper.add_instance(asset_filepath=str(scene), semantic_id=0, scale=mn.Vector3(1))
    helper.set_world_poses(
        np.array([[0, 0, 0]], dtype=np.float32),
        np.array([[1, 0, 0, 0]], dtype=np.float32),
    )
    state = habitat_sim.AgentState()
    state.position = mn.Vector3(0, 0, 0)
    sim.get_agent(0).set_state(state)
    obs = sim.get_sensor_observations()
    Image.fromarray(obs["rgb"][:, :, :3]).save(out / "gaussian-rgb.png")
    np.save(out / "gaussian-depth.npy", obs["depth"])
    assert obs["rgb"][:, :, :3].std() > 1, "Gaussian RGB blank"
    assert (
        np.isfinite(obs["depth"]).all() and (obs["depth"] > 0).any()
    ), "Gaussian depth invalid"
    report = {
        "cuda_enabled": habitat_sim.cuda_enabled,
        "gaussians": len(pts),
        "rgb_std": float(obs["rgb"][:, :, :3].std()),
        "positive_depth_pixels": int((obs["depth"] > 0).sum()),
        "scope": "Synthetic CUDA Gaussian rasterizer smoke test; not a navigation benchmark",
    }
    (out / "gaussian-smoke.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
