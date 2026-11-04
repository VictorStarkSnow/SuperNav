"""Start the installed SuperNav bridge, render/move/capture, then cleanly close."""

import json, os, socket, subprocess, sys, time, urllib.request
from pathlib import Path
from supernav.backends.habitat.bridge_client import BridgeClient

root = Path(__file__).resolve().parents[2]
out = root / "data/reproduction/habitat"
out.mkdir(parents=True, exist_ok=True)
reference = json.loads((out / "sdk-smoke.json").read_text())
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
env = dict(
    os.environ,
    HAB_GPU_DEVICE_ID="1",
    SUPERNAV_LIVE_DIR=str(root / "data/nav_artifacts/live"),
    SUPERNAV_LIVE_CONTEXT=json.dumps(
        {
            "instruction": "Public scene simulator smoke test: render, navigate and close. No language model is running.",
            "agent": "SDK validation",
            "task_id": "habitat-install-smoke",
        }
    ),
    NO_PROXY="127.0.0.1,localhost",
    no_proxy="127.0.0.1,localhost",
)
report = {}
with (root / "logs/habitat-bridge.log").open("w") as log:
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
                raise RuntimeError("Bridge exited; see logs/habitat-bridge.log")
            if client.healthz():
                break
            time.sleep(0.5)
        else:
            raise TimeoutError("Bridge startup")
        report["init"] = client.call(
            "init_scene",
            {
                "scene": reference["scene"],
                "enable_physics": False,
                "default_agent_navmesh": False,
                "start_position": reference["trajectory"][0],
                "sensor": {
                    "width": 640,
                    "height": 480,
                    "sensor_height": 1.25,
                    "color_sensor": True,
                    "depth_sensor": True,
                    "semantic_sensor": False,
                },
            },
            timeout=120,
        )
        client.session_id = report["init"]["session_id"]
        report["capture"] = client.call(
            "step_and_capture",
            {
                "action": "turn_left",
                "degrees": 30,
                "output_dir": str(out / "bridge-visuals"),
            },
        )
        report["navigate"] = client.call(
            "navigate_step",
            {
                "goal": reference["target"],
                "goal_radius": 0.2,
                "max_steps": 80,
                "until_reached": True,
                "include_visuals": True,
                "output_dir": str(out / "bridge-visuals"),
            },
            timeout=120,
        )
        report["close"] = client.call("close_session")
        client.session_id = None
        (out / "bridge-smoke.json").write_text(json.dumps(report, indent=2))
        print(
            json.dumps(
                {
                    "ok": True,
                    "session_id": report["init"]["session_id"],
                    "actions": list(report),
                    "output": str(out / "bridge-smoke.json"),
                }
            )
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
