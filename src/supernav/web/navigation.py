"""Opt-in fixed-scene web control; clients never provide paths or executable names."""

from __future__ import annotations
import json, math, os, signal, subprocess, threading, uuid
from pathlib import Path


class NavigationController:
    def __init__(self, assets, python):
        self.assets = Path(assets).resolve()
        self.python = str(python)
        self.layout = json.loads((self.assets / "layout.json").read_text())
        init_path = self.assets / "supernav-init.json"
        init = json.loads(init_path.read_text()) if init_path.exists() else {}
        self.scene_path = init.get("scene")
        self.layout["sensor_mode"] = (
            "高斯 RGB · Mesh 深度/碰撞 · NavMesh"
            if init.get("gaussian_rgb_asset")
            else "Mesh RGB/深度/碰撞 · NavMesh"
        )
        self.lock = threading.RLock()
        self.process = None
        self.state_path = None
        self.log = None
        self.root = Path(__file__).resolve().parents[3]
        self.current = {"status": "idle"}

    def goal(self, payload):
        point = payload.get("goal")
        if (
            not isinstance(point, list)
            or len(point) != 2
            or any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                for v in point
            )
        ):
            raise ValueError("终点必须为有限的 [x, z] 坐标")
        low, high = self.layout["bounds"]
        if any(v < low[i] or v > high[i] for i, v in enumerate(point)):
            raise ValueError("终点超出场景范围")
        return point

    def plan(self, payload):
        goal = self.goal(payload)
        command = [
            self.python,
            "-m",
            "supernav.web.navigation_worker",
            "plan",
            "--assets",
            str(self.assets),
            "--goal",
            *[str(v) for v in goal],
        ]
        proc = subprocess.run(
            command, cwd=self.root, capture_output=True, text=True, timeout=25
        )
        if proc.returncode:
            raise RuntimeError("导航规划服务失败；请检查场景配置")
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        if not data.get("ok"):
            raise ValueError(data.get("error", "不可达终点"))
        return data["result"]

    def status(self):
        with self.lock:
            if self.state_path and self.state_path.is_file():
                self.current = json.loads(self.state_path.read_text())
            if self.process and self.process.poll() is not None:
                if self.current["status"] in ("starting", "running"):
                    self.current.update(
                        status="failed", message="仿真进程提前结束，请查看运行日志"
                    )
                if self.log:
                    self.log.close()
                    self.log = None
            return dict(self.current)

    def start(self, payload):
        with self.lock:
            if self.process and self.process.poll() is None:
                raise FileExistsError("已有仿真运行中，请先停止")
            route = self.plan(payload)
            run_id = uuid.uuid4().hex
            directory = self.assets / "web_runs" / run_id
            directory.mkdir(parents=True)
            request = directory / "request.json"
            self.state_path = directory / "state.json"
            request.write_text(
                json.dumps({"run_id": run_id, "goal": self.goal(payload)})
            )
            self.current = {"run_id": run_id, "status": "starting", "plan": route}
            self.state_path.write_text(json.dumps(self.current))
            self.log = (directory / "worker.log").open("w")
            env = dict(os.environ, HAB_GPU_DEVICE_ID="1")
            self.process = subprocess.Popen(
                [
                    self.python,
                    "-m",
                    "supernav.web.navigation_worker",
                    "run",
                    "--assets",
                    str(self.assets),
                    "--request",
                    str(request),
                    "--state",
                    str(self.state_path),
                ],
                cwd=self.root,
                env=env,
                stdout=self.log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            return dict(self.current)

    def cancel(self):
        with self.lock:
            if self.process and self.process.poll() is None:
                os.killpg(self.process.pid, signal.SIGTERM)
                try:
                    self.process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait(timeout=5)
                self.current = self.status()
                if self.current["status"] not in ("completed", "failed"):
                    self.current.update(status="cancelled", message="仿真已停止")
                    self.state_path.write_text(json.dumps(self.current))
            return self.status()

    def close(self):
        self.cancel()
