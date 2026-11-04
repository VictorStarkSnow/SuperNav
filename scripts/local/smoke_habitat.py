"""Exercise native GPU rendering, depth, NavMesh and motion on public test data."""

import json
from pathlib import Path
import numpy as np
from PIL import Image
import habitat_sim
import magnum as mn

root = Path(__file__).resolve().parents[2]
out = root / "data/reproduction/habitat"
out.mkdir(parents=True, exist_ok=True)
cfg = habitat_sim.SimulatorConfiguration()
cfg.scene_id = str(root / "data/habitat-smoke/van-gogh-room.glb")
cfg.gpu_device_id = 1
cfg.enable_physics = False
agent = habitat_sim.agent.AgentConfiguration()
sensors = []
for name, kind in [
    ("rgb", habitat_sim.SensorType.COLOR),
    ("depth", habitat_sim.SensorType.DEPTH),
]:
    spec = habitat_sim.CameraSensorSpec()
    spec.uuid = name
    spec.sensor_type = kind
    spec.resolution = [480, 640]
    spec.position = mn.Vector3(0, 1.25, 0)
    sensors.append(spec)
agent.sensor_specifications = sensors
with habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent])) as sim:
    assert sim.pathfinder.load_nav_mesh(
        str(root / "data/habitat-smoke/van-gogh-room.navmesh")
    )
    sim.pathfinder.seed(42)
    island = max(range(sim.pathfinder.num_islands), key=sim.pathfinder.island_area)
    start = sim.pathfinder.get_random_navigable_point(island_index=island)
    target = sim.pathfinder.get_random_navigable_point(island_index=island)
    state = habitat_sim.AgentState()
    state.position = start
    sim.get_agent(0).set_state(state)
    obs = sim.get_sensor_observations()
    Image.fromarray(obs["rgb"][:, :, :3]).save(out / "rgb-before.png")
    assert obs["rgb"][:, :, :3].std() > 1
    assert np.isfinite(obs["depth"]).all() and (obs["depth"] > 0).any()
    np.save(out / "depth.npy", obs["depth"])
    depth = np.clip(obs["depth"] / 10, 0, 1)
    Image.fromarray((depth * 255).astype("uint8")).save(out / "depth.png")
    path = habitat_sim.ShortestPath()
    path.requested_start = start
    path.requested_end = target
    assert sim.pathfinder.find_path(path)
    trace = [np.asarray(start).tolist()]
    follower = sim.make_greedy_follower(0, goal_radius=0.2)
    actions = follower.find_path(target)
    for action in actions:
        if action is None:
            break
        obs = sim.step(action)
        trace.append(np.asarray(sim.get_agent(0).get_state().position).tolist())
    Image.fromarray(obs["rgb"][:, :, :3]).save(out / "rgb-after.png")
    distance = float(np.linalg.norm(np.array(trace[-1]) - target))
    assert len(trace) > 1 and distance < 0.25, (len(trace), distance)
    report = {
        "habitat_version": habitat_sim.__version__,
        "cuda_enabled": habitat_sim.cuda_enabled,
        "bullet_enabled": habitat_sim.built_with_bullet,
        "gpu": 1,
        "scene": cfg.scene_id,
        "navmesh_loaded": True,
        "rgb_std": float(obs["rgb"][:, :, :3].std()),
        "depth_shape": list(obs["depth"].shape),
        "path_geodesic_m": float(path.geodesic_distance),
        "target": np.asarray(target).tolist(),
        "final_distance_m": distance,
        "trajectory": trace,
        "steps": len(trace) - 1,
        "scope": "SDK smoke test, not model-driven navigation or benchmark score",
    }
    (out / "sdk-smoke.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
