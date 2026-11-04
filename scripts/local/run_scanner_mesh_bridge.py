"""Run the prepared scanner scene through SuperNav and publish real playback."""

import json, os, socket, subprocess, sys, time
from pathlib import Path
from supernav.backends.habitat.bridge_client import BridgeClient

root = Path(__file__).resolve().parents[2]
assets = root / "data/scanner/zoulang"
ref = json.loads((assets / "validation.json").read_text())
stage = str(assets / "zoulang.stage_config.json")
dataset = {
    "stages": {"paths": {".json": ["zoulang.stage_config.json"]}},
    "navmesh_instances": {stage: "zoulang.navmesh"},
}
(assets / "zoulang.scene_dataset_config.json").write_text(json.dumps(dataset, indent=2))
payload = {
    "scene": stage,
    "scene_dataset_config_file": str(assets / "zoulang.scene_dataset_config.json"),
    "enable_physics": True,
    "default_agent_navmesh": False,
    "start_position": ref["start"],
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
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
env = dict(
    os.environ,
    HAB_GPU_DEVICE_ID="1",
    SUPERNAV_LIVE_DIR=str(root / "data/nav_artifacts/live"),
    SUPERNAV_LIVE_CONTEXT=json.dumps(
        {
            "instruction": "走廊实测网格：重力对齐、Bullet 碰撞与导航验证（无语言模型）",
            "agent": "scanner mesh validation",
            "task_id": "zoulang-mesh-physics",
        }
    ),
    NO_PROXY="127.0.0.1,localhost",
    no_proxy="127.0.0.1,localhost",
)
report = {}
with (root / "logs/zoulang-bridge.log").open("w") as log:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "supernav",
            "habitat-bridge",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=root,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    client = BridgeClient(port=port)
    try:
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError("Bridge exited")
            if client.healthz():
                break
            time.sleep(0.5)
        else:
            raise TimeoutError("Bridge startup")
        report["init"] = client.call("init_scene", payload, timeout=120)
        client.session_id = report["init"]["session_id"]
        report["navigate"] = client.call(
            "navigate_step",
            {
                "goal": ref["goal"],
                "goal_radius": 0.2,
                "max_steps": 400,
                "until_reached": True,
                "include_visuals": True,
                "output_dir": str(root / "data/reproduction/habitat/bridge-visuals"),
            },
            timeout=240,
        )
        report["close"] = client.call("close_session")
        client.session_id = None
        (assets / "supernav-bridge-validation.json").write_text(
            json.dumps(report, indent=2)
        )

        assert report["navigate"]["nav_status"] == "reached", report["navigate"].get(
            "nav_status"
        )
        sid = report["init"]["session_id"]
        source = root / "data/nav_artifacts/live" / f"{sid}.json"
        live = json.loads(source.read_text())
        doc = {
            k: live.get(k)
            for k in ["session_id", "scene", "status", "started_at", "ended_at"]
        }
        doc.update(
            trajectory_points=live.get("trajectory", []),
            end_pose=live.get("pose"),
            trajectory=[{"step_count": live.get("step"), "pose": live.get("pose")}],
            provenance={
                "source": str(source),
                "kind": "real SuperNav/Habitat mesh navigation",
                "frame_pose_alignment": "sampled trajectory, not frame-synchronized",
            },
        )
        doc["events"] = [
            {
                "tool": e.get("action"),
                "event": e.get("phase"),
                "ts": e.get("timestamp"),
                "step_count": e.get("step"),
            }
            for e in live.get("events", [])
        ]
        (
            root / "data/reproduction/habitat/bridge-visuals" / f"{sid}.trajectory.json"
        ).write_text(json.dumps(doc, ensure_ascii=False, indent=2))
        print(
            json.dumps(
                {
                    "session": sid,
                    "nav_status": report["navigate"]["nav_status"],
                    "steps": report["navigate"]["metrics"]["step_count"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    finally:
        if client.session_id:
            try:
                client.call("close_session", timeout=5)
            except Exception:
                pass
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
