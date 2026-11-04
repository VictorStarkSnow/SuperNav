"""Validate scanner assets using real Habitat rendering, Recast and Bullet."""

import argparse, json, math
from pathlib import Path
import numpy as np
from PIL import Image
import habitat_sim as hs
import magnum as mn

ap = argparse.ArgumentParser()
ap.add_argument("--assets", type=Path, required=True)
args = ap.parse_args()
out = args.assets
report = {}
assert hs.built_with_bullet, "Habitat must be rebuilt with Bullet"
cfg = hs.SimulatorConfiguration()
cfg.scene_id = str(out / "zoulang.stage_config.json")
cfg.gpu_device_id = 1
cfg.enable_physics = True
cfg.physics_config_file = str(out / "physics_config.json")
agent = hs.agent.AgentConfiguration()
agent.radius = 0.2
agent.height = 1.2
sensors = []
for name, kind in [("rgb", hs.SensorType.COLOR), ("depth", hs.SensorType.DEPTH)]:
    s = hs.CameraSensorSpec()
    s.uuid = name
    s.sensor_type = kind
    s.resolution = [480, 640]
    s.position = mn.Vector3(0, 1.2, 0)
    sensors.append(s)
agent.sensor_specifications = sensors
with hs.Simulator(hs.Configuration(cfg, [agent])) as sim:
    print("PHYSICS", sim.get_physics_simulation_library(), flush=True)
    nav = hs.NavMeshSettings()
    nav.set_defaults()
    nav.agent_radius = 0.2
    nav.agent_height = 1.2
    nav.cell_size = 0.04
    nav.cell_height = 0.02
    nav.agent_max_climb = 0.15
    nav.agent_max_slope = 15
    assert sim.recompute_navmesh(sim.pathfinder, nav), "No walkable surface"
    sim.pathfinder.save_nav_mesh(str(out / "zoulang.navmesh"))
    sim.pathfinder.seed(7)
    traj = np.loadtxt(out / "body_trajectory_habitat.txt")[:, 1:4]
    samples = []
    for p in traj[::30]:
        q = p.copy()
        q[1] = 0
        q = np.array(sim.pathfinder.snap_point(q))
        if (
            np.isfinite(q).all()
            and abs(q[1]) < 0.35
            and np.linalg.norm((q - p)[[0, 2]]) < 0.5
        ):
            samples.append(q)
    assert len(samples) > 10, len(samples)
    # Select the floor island most frequently visited by measured trajectory.
    ids = [sim.pathfinder.get_island(p) for p in samples]
    island = max(set(ids), key=ids.count)
    floor = [p for p, i in zip(samples, ids) if i == island]
    start = floor[len(floor) // 3]
    goal = max(floor, key=lambda p: np.linalg.norm(p - start))
    path = hs.ShortestPath()
    path.requested_start = start
    path.requested_end = goal
    assert sim.pathfinder.find_path(path)
    state = hs.AgentState()
    state.position = start
    # Face the next point on the actual path.
    delta = np.asarray(path.points[1]) - start
    yaw = math.atan2(-delta[0], -delta[2])
    state.rotation = [0, math.sin(yaw / 2), 0, math.cos(yaw / 2)]
    sim.get_agent(0).set_state(state)
    obs = sim.get_sensor_observations()
    Image.fromarray(obs["rgb"][:, :, :3]).save(out / "habitat-rgb.png")
    Image.fromarray((np.clip(obs["depth"] / 8, 0, 1) * 255).astype("uint8")).save(
        out / "habitat-depth.png"
    )
    assert float(obs["rgb"][:, :, :3].std()) > 5 and (obs["depth"] > 0).mean() > 0.3
    mgr = sim.get_object_template_manager()
    objects = sim.get_rigid_object_manager()
    handle = mgr.get_template_handles("cubeSolid")[0]
    template = mgr.get_template_by_handle(handle)
    template.scale = [0.1, 0.1, 0.1]
    template.mass = 1
    mgr.register_template(template, "scanner_test_cube")
    drops = []
    for p in floor[:: max(1, len(floor) // 12)][:12]:
        cube = objects.add_object_by_template_handle("scanner_test_cube")
        cube.translation = p + np.array([0, 0.8, 0])
        for _ in range(360):
            sim.step_physics(1 / 120)
        final = np.array(cube.translation)
        contact = cube.contact_test()
        drops.append(
            dict(
                start=p.tolist(),
                final=final.tolist(),
                contact=bool(contact),
                speed=float(np.linalg.norm(cube.linear_velocity)),
            )
        )
        assert (
            -0.15 < final[1] - p[1] < 0.3
            and contact
            and np.linalg.norm(cube.linear_velocity) < 0.1
        ), drops[-1]
        objects.remove_object_by_id(cube.object_id)
    wall = None
    for angle in np.linspace(0, 2 * np.pi, 32, endpoint=False):
        direction = np.array([math.cos(angle), 0, math.sin(angle)])
        ray = hs.geo.Ray(
            mn.Vector3(start + np.array([0, 0.7, 0])), mn.Vector3(direction)
        )
        hits = sim.cast_ray(ray, max_distance=5)
        if not hits.has_hits():
            continue
        hit = hits.hits[0]
        if abs(hit.normal[1]) > 0.2 or hit.ray_distance < 0.3:
            continue
        cube = objects.add_object_by_template_handle("scanner_test_cube")
        cube.translation = hit.point
        assert cube.contact_test(), "Wall collider did not register penetration"
        wall = {
            "point": list(hit.point),
            "normal": list(hit.normal),
            "penetration_detected": True,
        }
        objects.remove_object_by_id(cube.object_id)
        break
    assert wall, "No tested wall"
    # Verify the navmesh constrains a long attempted motion through the wall.
    direction = np.asarray(wall["point"]) - start
    direction[1] = 0
    direction /= np.linalg.norm(direction)
    proposed = start + direction * 5
    clipped = np.array(sim.pathfinder.try_step_no_sliding(start, proposed))
    blocked = np.linalg.norm(clipped - proposed) > 0.2
    assert blocked
    follower = sim.make_greedy_follower(0, goal_radius=0.2)
    trace = [start.tolist()]
    for i, action in enumerate(follower.find_path(goal)):
        if action is None:
            break
        assert i < 2000
        sim.step(action)
        trace.append(np.array(sim.get_agent(0).get_state().position).tolist())
    final_error = float(np.linalg.norm(np.array(trace[-1]) - goal))
    assert final_error < 0.25, final_error
    report = dict(
        scene=cfg.scene_id,
        bullet_enabled=hs.built_with_bullet,
        physics_library=str(sim.get_physics_simulation_library()),
        gravity=list(sim.get_gravity()),
        navmesh_area_m2=sim.pathfinder.navigable_area,
        navmesh_islands=sim.pathfinder.num_islands,
        floor_island=island,
        floor_island_area_m2=sim.pathfinder.island_area(island),
        navmesh_agent_radius_m=0.2,
        navmesh_agent_height_m=1.2,
        start=start.tolist(),
        goal=goal.tolist(),
        path_geodesic_m=path.geodesic_distance,
        route_steps=len(trace) - 1,
        final_distance_m=final_error,
        trajectory=trace,
        drop_tests=drops,
        wall_contact=wall,
        navmesh_wall_motion_blocked=bool(blocked),
        rgb_std=float(obs["rgb"][:, :, :3].std()),
        depth_coverage=float((obs["depth"] > 0).mean()),
        scope="Measured mesh / Bullet rigid body contact / NavMesh navigation; no articulated robot or VLM benchmark",
    )
    (out / "validation.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ["trajectory", "drop_tests"]},
            indent=2,
        ),
        flush=True,
    )
