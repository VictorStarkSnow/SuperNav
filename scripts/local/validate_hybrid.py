"""Exercise real hybrid observations, pose synchronization and navigation."""

import json, math
from pathlib import Path
import numpy as np
import quaternion
from PIL import Image
import habitat_sim as hs
import magnum as mn
from supernav.backends.habitat.simulator.configuration import make_simulator

out = Path(__file__).resolve().parents[2] / "data/scanner/zoulang"
reference = json.loads((out / "validation.json").read_text())
cfg = hs.SimulatorConfiguration()
cfg.scene_id = str(out / "zoulang.stage_config.json")
cfg.gpu_device_id = 1
cfg.enable_physics = True
cfg.physics_config_file = str(out / "physics_config.json")
a = hs.agent.AgentConfiguration()
specs = []
for name, kind in [("rgb", hs.SensorType.COLOR), ("depth", hs.SensorType.DEPTH)]:
    s = hs.CameraSensorSpec()
    s.uuid = name
    s.sensor_type = kind
    s.resolution = [480, 640]
    s.position = mn.Vector3(0, 1.2, 0)
    specs.append(s)
a.sensor_specifications = specs
a.action_space["look_up"] = hs.agent.ActionSpec(
    "look_up", hs.agent.ActuationSpec(amount=10.0, constraint=60.0)
)
report = {"views": []}
with make_simulator(
    hs.Configuration(cfg, [a]), gaussian_asset=out / "scene.gs.ply"
) as sim:
    assert sim.pathfinder.load_nav_mesh(str(out / "zoulang.navmesh"))
    state = hs.AgentState()
    state.position = reference["start"]
    for i, yaw in enumerate([0, math.pi / 2, math.pi, 3 * math.pi / 2]):
        state.rotation = [0, math.sin(yaw / 2), 0, math.cos(yaw / 2)]
        sim.get_agent(0).set_state(state)
        if i == 3:
            sim.get_agent(0).act("look_up")
        baseline = hs.Simulator.get_sensor_observations(sim)
        obs = sim.get_sensor_observations()
        assert np.array_equal(baseline["depth"], obs["depth"])
        assert np.mean(np.abs(obs["rgb"].astype(float) - baseline["rgb"])) > 1
        meshstate = sim.get_agent(0).get_state()
        gsstate = sim.gaussian_rgb_simulator.get_agent(0).get_state()
        assert np.allclose(
            meshstate.sensor_states["rgb"].position,
            gsstate.sensor_states["rgb"].position,
        )
        assert (
            abs(
                np.dot(
                    quaternion.as_float_array(meshstate.sensor_states["rgb"].rotation),
                    quaternion.as_float_array(gsstate.sensor_states["rgb"].rotation),
                )
            )
            > 1 - 1e-6
        )
        Image.fromarray(obs["rgb"][:, :, :3]).save(out / f"hybrid-rgb-{i}.png")
        Image.fromarray(baseline["rgb"][:, :, :3]).save(
            out / f"hybrid-mesh-rgb-{i}.png"
        )
        Image.fromarray((np.clip(obs["depth"] / 8, 0, 1) * 255).astype("uint8")).save(
            out / f"hybrid-depth-{i}.png"
        )
        report["views"].append(
            {
                "yaw": yaw,
                "depth_identical": True,
                "rgb_std": float(obs["rgb"][:, :, :3].std()),
            }
        )
    observations = sim.get_sensor_observations(agent_ids=[0])
    assert "depth" in observations[0]
    sim.get_agent(0).set_state(state)
    follower = sim.make_greedy_follower(0, goal_radius=0.2)
    steps = 0
    for action in follower.find_path(reference["goal"]):
        if action is None:
            break
        sim.step(action)
        steps += 1
    error = float(
        np.linalg.norm(sim.get_agent(0).get_state().position - reference["goal"])
    )
    assert error < 0.25
    # The Gaussian companion must not interfere with Bullet contact or NavMesh filtering.
    mgr = sim.get_object_template_manager()
    objects = sim.get_rigid_object_manager()
    template = mgr.get_template_by_handle(mgr.get_template_handles("cubeSolid")[0])
    template.scale = [0.1, 0.1, 0.1]
    template.mass = 1
    mgr.register_template(template, "hybrid_test_cube")
    cube = objects.add_object_by_template_handle("hybrid_test_cube")
    start = np.asarray(reference["start"])
    cube.translation = start + np.array([0, 0.8, 0])
    for _ in range(360):
        sim.step_physics(1 / 120)
    assert cube.contact_test() and np.linalg.norm(cube.linear_velocity) < 0.1
    assert -0.15 < cube.translation[1] - start[1] < 0.3
    cube.translation = reference["wall_contact"]["point"]
    assert cube.contact_test()
    objects.remove_object_by_id(cube.object_id)
    direction = np.asarray(reference["wall_contact"]["point"]) - start
    direction[1] = 0
    direction /= np.linalg.norm(direction)
    proposed = start + direction * 5
    assert (
        np.linalg.norm(sim.pathfinder.try_step_no_sliding(start, proposed) - proposed)
        > 0.2
    )
    report.update(
        sensor_sources=sim.sensor_sources,
        steps=steps,
        final_error_m=error,
        physics=str(sim.get_physics_simulation_library()),
        floor_drop_contact=True,
        wall_contact=True,
        navmesh_wall_blocked=True,
    )
(out / "hybrid-validation.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report))
