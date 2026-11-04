"""Build and validate a canonical scanner scene before atomic web registration."""

from __future__ import annotations
import argparse, json, math, os
from pathlib import Path
import numpy as np


def build(assets: Path, name: str):
    import habitat_sim as hs
    import magnum as mn
    from PIL import Image
    from supernav.backends.habitat.simulator.configuration import make_simulator

    if not hs.built_with_bullet:
        raise ValueError("Habitat 缺少 Bullet 碰撞支持")
    cfg = hs.SimulatorConfiguration()
    cfg.scene_id = str(assets / "scene.stage_config.json")
    cfg.gpu_device_id = int(os.environ.get("HAB_GPU_DEVICE_ID", "1"))
    cfg.enable_physics = True
    cfg.physics_config_file = str(assets / "physics_config.json")
    agent = hs.agent.AgentConfiguration()
    agent.radius = 0.2
    agent.height = 1.2
    specs = []
    for key, kind in [
        ("color_sensor", hs.SensorType.COLOR),
        ("depth_sensor", hs.SensorType.DEPTH),
    ]:
        s = hs.CameraSensorSpec()
        s.uuid = key
        s.sensor_type = kind
        s.resolution = [480, 640]
        s.position = mn.Vector3(0, 1.2, 0)
        specs.append(s)
    agent.sensor_specifications = specs
    trajectory = np.atleast_2d(np.loadtxt(assets / "body_trajectory_habitat.txt"))[
        :, 1:4
    ]
    with make_simulator(
        hs.Configuration(cfg, [agent]), gaussian_asset=assets / "scene.gs.ply"
    ) as sim:
        nav = hs.NavMeshSettings()
        nav.set_defaults()
        nav.agent_radius = 0.2
        nav.agent_height = 1.2
        nav.cell_size = 0.04
        nav.cell_height = 0.02
        nav.agent_max_climb = 0.15
        nav.agent_max_slope = 15
        if not sim.recompute_navmesh(sim.pathfinder, nav):
            raise ValueError("Mesh 未生成可行走区域")
        points = []
        for p in trajectory[:: max(1, len(trajectory) // 200)]:
            q = p.copy()
            q[1] = 0
            q = np.asarray(sim.pathfinder.snap_point(q))
            if (
                np.isfinite(q).all()
                and abs(q[1]) < 0.35
                and np.linalg.norm((q - p)[[0, 2]]) < 0.5
            ):
                points.append(q)
        if len(points) < 3:
            raise ValueError("SLAM 轨迹附近缺少可靠地面，无法建立导航起点")
        islands = [sim.pathfinder.get_island(p) for p in points]
        island = max(set(islands), key=islands.count)
        floor = [p for p, i in zip(points, islands) if i == island]
        if len(floor) < 3:
            raise ValueError("NavMesh 与测量轨迹覆盖不足或地面不连通")
        start = floor[len(floor) // 3]
        routes = []
        for goal in floor:
            path = hs.ShortestPath()
            path.requested_start = start
            path.requested_end = goal
            if sim.pathfinder.find_path(path) and 1 < path.geodesic_distance < 50:
                routes.append((path.geodesic_distance, goal, list(path.points)))
        if not routes:
            raise ValueError("没有长度 1–50 米的连通导航测试路线")
        distance, goal, path = max(routes, key=lambda x: x[0])
        state = hs.AgentState()
        state.position = start
        delta = np.asarray(path[1]) - start
        yaw = math.atan2(-delta[0], -delta[2])
        state.rotation = [0, math.sin(yaw / 2), 0, math.cos(yaw / 2)]
        sim.get_agent(0).set_state(state)
        baseline = hs.Simulator.get_sensor_observations(sim)
        obs = sim.get_sensor_observations()
        if not np.array_equal(baseline["depth_sensor"], obs["depth_sensor"]):
            raise ValueError("混合渲染覆盖了 Mesh 深度")
        if (obs["depth_sensor"] > 0).mean() < 0.3:
            raise ValueError("Mesh 深度覆盖不足 30%")
        if obs["color_sensor"][:, :, :3].std() < 2:
            raise ValueError("高斯 RGB 为空或近乎纯色")
        Image.fromarray(obs["color_sensor"][:, :, :3]).save(assets / "preview-rgb.png")
        Image.fromarray(
            (np.clip(obs["depth_sensor"] / 8, 0, 1) * 255).astype("uint8")
        ).save(assets / "preview-depth.png")
        mgr = sim.get_object_template_manager()
        objects = sim.get_rigid_object_manager()
        template = mgr.get_template_by_handle(mgr.get_template_handles("cubeSolid")[0])
        template.scale = [0.1, 0.1, 0.1]
        template.mass = 1
        mgr.register_template(template, "scanner_probe")
        drops = []
        for p in floor[:: max(1, len(floor) // 3)][:3]:
            cube = objects.add_object_by_template_handle("scanner_probe")
            cube.translation = p + np.array([0, 0.8, 0])
            for _ in range(360):
                sim.step_physics(1 / 120)
            ok = bool(
                cube.contact_test()
                and np.linalg.norm(cube.linear_velocity) < 0.1
                and -0.15 < cube.translation[1] - p[1] < 0.3
            )
            drops.append(ok)
            objects.remove_object_by_id(cube.object_id)
        if not all(drops):
            raise ValueError("地面落体接触验证失败：碰撞网格可能缺失地面")
        follower = sim.make_greedy_follower(0, goal_radius=0.2)
        steps = 0
        for action in follower.find_path(goal):
            if action is None:
                break
            if steps >= 720:
                raise ValueError("导航验证超过 720 步")
            sim.step(action)
            steps += 1
        error = float(np.linalg.norm(sim.get_agent(0).get_state().position - goal))
        if error > 0.25:
            raise ValueError(f"导航未到达终点，误差 {error:.3f} m")
        sim.pathfinder.save_nav_mesh(str(assets / "scene.navmesh"))
        verts = np.asarray(sim.pathfinder.build_navmesh_vertices())
        faces = np.asarray(sim.pathfinder.build_navmesh_vertex_indices()).reshape(-1, 3)
        faces = faces[np.all(abs(verts[faces, 1]) < 0.5, axis=1)]
        if not len(faces):
            raise ValueError("地面布局为空")
        used = verts[np.unique(faces)]
        occupancy = json.loads((assets / "occupancy.json").read_text())
        report = {
            "start": start.tolist(),
            "goal": goal.tolist(),
            "path_geodesic_m": float(distance),
            "route_steps": steps,
            "final_distance_m": error,
            "floor_drop_tests": drops,
            "depth_identical": True,
            "depth_coverage": float((obs["depth_sensor"] > 0).mean()),
            "navmesh_area_m2": float(sim.pathfinder.navigable_area),
            "navmesh_islands": sim.pathfinder.num_islands,
            "physics": "Bullet",
            "sensor_sources": sim.sensor_sources,
            "scope": "Static scene; NavMesh agent, no articulated robot",
        }
        (assets / "validation.json").write_text(json.dumps(report, indent=2))
        layout = {
            "scene": name + " · SLAM 布局估计",
            "navmesh": {"vertices": verts.tolist(), "triangles": faces.tolist()},
            **occupancy,
            "bounds": [
                [float(used[:, 0].min() - 1), float(used[:, 2].min() - 1)],
                [float(used[:, 0].max() + 1), float(used[:, 2].max() + 1)],
            ],
            "slam_trajectory": trajectory[:: max(1, len(trajectory) // 1000)].tolist(),
            "start": start.tolist(),
            "limitations": "实测场景仍可能有孔洞和玻璃误差。仅绿色连通区域允许导航；不是建筑 CAD。",
        }
        (assets / "layout.json").write_text(json.dumps(layout, ensure_ascii=False))
    dataset = assets / "scene.scene_dataset_config.json"
    dataset.write_text(
        json.dumps(
            {
                "stages": {"paths": {".json": ["scene.stage_config.json"]}},
                "navmesh_instances": {cfg.scene_id: "scene.navmesh"},
            }
        )
    )
    payload = {
        "scene": cfg.scene_id,
        "scene_dataset_config_file": str(dataset),
        "enable_physics": True,
        "default_agent_navmesh": False,
        "start_position": start.tolist(),
        "gaussian_rgb_asset": str(assets / "scene.gs.ply"),
        "sensor": {
            "width": 640,
            "height": 480,
            "sensor_height": 1.2,
            "color_sensor": True,
            "depth_sensor": True,
            "semantic_sensor": False,
        },
    }
    (assets / "supernav-init.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    build(args.assets, args.name)
