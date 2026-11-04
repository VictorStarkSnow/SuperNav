"""Fixed-scene planning and real Habitat execution, isolated from the HTTP process."""

from __future__ import annotations
import argparse, json, math, os, signal, time
from pathlib import Path
import numpy as np


def pathfinder(assets):
    import habitat_sim as hs

    pf = hs.PathFinder()
    if not pf.load_nav_mesh(
        str(
            assets
            / (
                "scene.navmesh"
                if (assets / "scene.navmesh").exists()
                else "zoulang.navmesh"
            )
        )
    ):
        raise ValueError("场景可行走区域加载失败")
    return hs, pf


def plan(assets, goal):
    hs, pf = pathfinder(assets)
    reference = json.loads((assets / "validation.json").read_text())
    start = np.array(reference["start"], dtype=float)
    query = np.array([goal[0], start[1], goal[1]], dtype=float)
    snapped = np.array(pf.snap_point(query))
    if (
        not np.isfinite(snapped).all()
        or np.linalg.norm(snapped[[0, 2]] - query[[0, 2]]) > 0.2
        or abs(snapped[1] - start[1]) > 0.5
    ):
        raise ValueError("终点不在可行走区域内，请点击绿色地面区域（最多吸附 20 cm）")
    route = hs.ShortestPath()
    route.requested_start = start
    route.requested_end = snapped
    if not pf.find_path(route):
        raise ValueError("起点与终点不连通，请选择同一条可通行走廊")
    if route.geodesic_distance < 0.25:
        raise ValueError("终点距起点太近，请选择至少 25 cm 外的位置")
    return {
        "start": start.tolist(),
        "goal": snapped.tolist(),
        "clicked": [float(v) for v in query],
        "path": [list(p) for p in route.points],
        "distance_m": float(route.geodesic_distance),
        "snap_distance_m": float(np.linalg.norm(snapped[[0, 2]] - query[[0, 2]])),
    }


def write_state(path, state):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False))
    temp.replace(path)


def run(assets, request, state_path):
    from supernav.backends.habitat.adapter import HabitatAdapter

    root = Path(__file__).resolve().parents[3]
    visuals = root / "data/reproduction/habitat/bridge-visuals"
    live = root / "data/nav_artifacts/live"
    os.environ["SUPERNAV_LIVE_DIR"] = str(live)
    payload = json.loads((assets / "supernav-init.json").read_text())
    mode = (
        "高斯 RGB · Mesh 深度/碰撞 · NavMesh"
        if payload.get("gaussian_rgb_asset")
        else "Mesh · NavMesh"
    )
    os.environ["SUPERNAV_LIVE_CONTEXT"] = json.dumps(
        {
            "instruction": "用户在 SLAM 估计布局上选择终点，执行几何导航；无语言模型决策。",
            "agent": "网页选点 · " + mode,
            "task_id": request["run_id"],
        }
    )
    adapter = HabitatAdapter()
    sid = None
    state = {"run_id": request["run_id"], "status": "starting"}
    write_state(state_path, state)

    def call(action, payload=None):
        response = adapter.handle_request(
            {"action": action, "session_id": sid, "payload": payload or {}}
        )
        if not response.get("ok"):
            raise RuntimeError(str(response.get("error")))
        return response["result"]

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        route = plan(assets, request["goal"])
        payload["start_position"] = route["start"]
        init = call("init_scene", payload)
        sid = init["session_id"]
        state.update(
            status="running", session_id=sid, plan=route, steps=0, sensor_mode=mode
        )
        write_state(state_path, state)
        call("get_panorama", {"output_dir": str(visuals)})
        result = None
        for chunk in range(60):
            result = call(
                "navigate_step",
                {
                    "goal": route["goal"],
                    "goal_radius": 0.2,
                    "max_steps": 12,
                    "until_reached": False,
                    "include_visuals": True,
                    "output_dir": str(visuals),
                },
            )
            state.update(
                steps=result.get("metrics", {}).get("step_count"),
                nav_status=result.get("nav_status"),
            )
            write_state(state_path, state)
            if chunk % 5 == 4:
                call("get_panorama", {"output_dir": str(visuals)})
            if result.get("nav_status") == "reached":
                break
            if result.get("nav_status") in ("unreachable", "blocked", "failed"):
                raise RuntimeError("导航受阻：" + result["nav_status"])
        else:
            raise RuntimeError("导航达到 720 步限制，已停止")
        call("get_panorama", {"output_dir": str(visuals)})
        state.update(status="completed", message="已到达终点", result=result)
    except KeyboardInterrupt:
        state.update(status="cancelled", message="仿真已停止")
    except Exception as exc:
        state.update(status="failed", message=str(exc))
    finally:
        try:
            if sid:
                call("close_session")
        finally:
            adapter.close_all()
        if sid:
            source = live / f"{sid}.json"
            if source.exists():
                data = json.loads(source.read_text())
                doc = {
                    k: data.get(k)
                    for k in ["session_id", "scene", "status", "started_at", "ended_at"]
                }
                doc.update(
                    trajectory_points=data.get("trajectory", []),
                    end_pose=data.get("pose"),
                    trajectory=[
                        {"step_count": data.get("step"), "pose": data.get("pose")}
                    ],
                    provenance={
                        "kind": "user-selected goal, real Habitat execution; no LLM",
                        "frame_pose_alignment": "sampled trajectory, not frame-synchronized",
                    },
                )
                (visuals / f"{sid}.trajectory.json").write_text(
                    json.dumps(doc, ensure_ascii=False)
                )
        write_state(state_path, state)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "layout", "run"])
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--goal", nargs=2, type=float)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--state", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        run(args.assets, json.loads(args.request.read_text()), args.state)
        return
    try:
        if args.action == "plan":
            result = plan(args.assets, args.goal)
        else:
            _, pf = pathfinder(args.assets)
            result = {
                "vertices": np.asarray(pf.build_navmesh_vertices()).tolist(),
                "triangles": np.asarray(pf.build_navmesh_vertex_indices())
                .reshape(-1, 3)
                .tolist(),
            }
        print(json.dumps({"ok": True, "result": result}))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
