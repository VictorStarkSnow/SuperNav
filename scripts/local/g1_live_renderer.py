"""Resident Habitat-GS renderer: atomic latest frame publication with acknowledgements."""

import base64
import json
import math
from pathlib import Path
import sys
import time
import habitat_sim as hs
import magnum as mn
import numpy as np
import quaternion
from PIL import Image
from supernav.backends.habitat.simulator.configuration import make_simulator

ROOT = Path(__file__).resolve().parents[2]


def main(out):
    assets = ROOT / "data/scanner/zoulang"
    cfg = hs.SimulatorConfiguration()
    cfg.scene_id = str(assets / "zoulang.stage_config.json")
    cfg.gpu_device_id = 1
    cfg.enable_physics = False
    agent = hs.agent.AgentConfiguration()
    specs = []
    for name, kind in [("rgb", hs.SensorType.COLOR), ("depth", hs.SensorType.DEPTH)]:
        spec = hs.CameraSensorSpec()
        spec.uuid = name
        spec.sensor_type = kind
        spec.resolution = [360, 640]
        spec.position = mn.Vector3(0)
        spec.hfov = mn.Deg(
            math.degrees(2 * math.atan(640 / 360 * math.tan(math.radians(55) / 2)))
        )
        spec.near = 0.01
        spec.far = 100
        specs.append(spec)
    agent.sensor_specifications = specs
    transform = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    with make_simulator(
        hs.Configuration(cfg, [agent]), gaussian_asset=assets / "scene.gs.ply"
    ) as sim:
        for line in sys.stdin:
            request = json.loads(line)
            started = time.monotonic()
            with np.load(out / "live-input.npz") as foreground:
                state = hs.AgentState()
                state.position = transform @ foreground["position"]
                state.rotation = quaternion.from_rotation_matrix(
                    transform @ foreground["rotation"]
                )
                sim.get_agent(0).set_state(state)
                obs = sim.get_sensor_observations()
                rgb = obs["rgb"][:, :, :3].copy()
                visible = foreground["mask"] & (
                    (obs["depth"] <= 0) | (foreground["depth"] <= obs["depth"] + 0.01)
                )
                rgb[visible] = foreground["rgb"][visible]
            Image.fromarray(rgb).save(out / "live.tmp.jpg", quality=85)
            (out / "live.tmp.jpg").replace(out / "live.jpg")
            request.update(
                image="data:image/jpeg;base64,"
                + base64.b64encode((out / "live.jpg").read_bytes()).decode(),
                render_seconds=time.monotonic() - started,
                camera="virtual torso camera",
                width=640,
                height=360,
                vfov=55,
                simulation_fps=10,
                published_at=time.time(),
                renderer="Habitat-GS + depth-tested MuJoCo",
                coordinate_system="MuJoCo Z-up; camera columns right/up/back",
            )
            with (out / "live-timing.jsonl").open("a") as timing:
                timing.write(
                    json.dumps(
                        {k: v for k, v in request.items() if k not in ("image", "qpos")}
                    )
                    + "\n"
                )
            (out / "live.tmp.json").write_text(json.dumps(request))
            (out / "live.tmp.json").replace(out / "live.json")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
