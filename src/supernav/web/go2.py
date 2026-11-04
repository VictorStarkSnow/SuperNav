"""Fixed Go2 assets, bounded requests, separate process group and replay publication."""

from supernav.local_runtime import environment_python
from pathlib import Path
import json, math, os, signal, subprocess, threading, uuid


class Go2Controller:
    def __init__(self, robot="go2"):
        if robot not in ("go2", "g1"):
            raise ValueError("Unsupported robot")
        self.robot = robot
        self.label = "G1" if robot == "g1" else "Go2"
        self.root = Path(__file__).resolve().parents[3]
        self.python = environment_python(f"supernav-{robot}")
        self.worker = self.root / f"scripts/local/{robot}_worker.py"
        self.lock = threading.RLock()
        self.process = None
        self.log = None
        self.state_path = None
        self.current = {"status": "idle"}
        self.layout = json.loads(
            subprocess.check_output(
                [self.python, str(self.worker), "layout"], cwd=self.root, text=True
            )
        )

    def payload(self, data):
        if not isinstance(data, dict):
            raise ValueError("请求必须为 JSON 对象")

        def point(p):
            if (
                not isinstance(p, list)
                or len(p) != 2
                or any(
                    isinstance(v, bool)
                    or not isinstance(v, (float, int))
                    or not math.isfinite(v)
                    for v in p
                )
            ):
                raise ValueError("坐标必须为有限 [x,z]")
            if any(
                v < self.layout["bounds"][0][i] or v > self.layout["bounds"][1][i]
                for i, v in enumerate(p)
            ):
                raise ValueError("坐标超出场景")
            return p

        goal = point(data.get("goal"))
        obs = data.get("obstacles", [])
        if not isinstance(obs, list) or len(obs) > 4:
            raise ValueError("最多放置 4 个障碍物")
        obstacles = []
        for ob in obs:
            if not isinstance(ob, dict):
                raise ValueError("障碍物格式错误")
            center = point(ob.get("center"))
            if math.dist(center, self.layout["start"][::2]) < 0.8:
                raise ValueError("障碍物距离起点至少 0.8 m")
            obstacles.append({"center": center, "size": [0.4, 0.4]})
        return {"goal": goal, "obstacles": obstacles}

    def plan(self, data):
        import tempfile

        payload = self.payload(data)
        with tempfile.TemporaryDirectory(prefix="go2-plan-") as tmp:
            request = Path(tmp) / "request.json"
            request.write_text(json.dumps(payload))
            p = subprocess.run(
                [self.python, str(self.worker), "plan", "--request", str(request)],
                cwd=self.root,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if p.returncode:
                message = p.stderr.strip().splitlines()[-1].removeprefix("ValueError: ")
                raise ValueError(
                    message
                    if "ValueError:" in p.stderr
                    else f"{self.label} 规划失败，请检查日志"
                )
            return json.loads(p.stdout)

    def status(self):
        with self.lock:
            if self.state_path and self.state_path.exists():
                self.current = json.loads(self.state_path.read_text())
            if self.process and self.process.poll() is not None:
                if self.current["status"] not in ("completed", "failed", "cancelled"):
                    self.current.update(
                        status="failed", message=f"{self.label} 工作进程提前结束"
                    )
                if self.log:
                    self.log.close()
                    self.log = None
            result = dict(self.current)
            if self.state_path:
                result["run_id"] = self.state_path.parent.name
            return result

    def recordings(self):
        import re

        items = []
        for path in (self.root / f"data/{self.robot}/runs").glob("*/summary.json"):
            if (
                not re.fullmatch(r"[a-f0-9]{32}", path.parent.name)
                or not (path.parent / "rollout.mp4").is_file()
            ):
                continue
            # A render is publishable only after its composition report exists.
            if not (path.parent / "composition.json").is_file():
                continue
            data = json.loads(path.read_text())
            items.append(
                {
                    "run_id": path.parent.name,
                    "timestamp": path.stat().st_mtime,
                    "distance_m": data.get(
                        "path_length_m", data.get("displacement_m", 0)
                    ),
                    "seconds": data["sim_seconds"],
                    "obstacles": len(data.get("plan", {}).get("obstacles", [])),
                    "status": data["status"],
                }
            )
        return sorted(items, key=lambda item: item["timestamp"], reverse=True)

    def start(self, data):
        with self.lock:
            if self.process and self.process.poll() is None:
                raise FileExistsError(
                    f"{self.label} 正在仿真或合成，请先停止或等待完成"
                )
            if not (self.root / f"data/{self.robot}/full.mjb").is_file():
                raise ValueError(f"{self.label} 全场景模型尚在构建，请稍后再运行")
            payload = self.payload(data)
            plan = self.plan(payload)
            uid = uuid.uuid4().hex
            out = self.root / f"data/{self.robot}/runs" / uid
            out.mkdir(parents=True)
            request = out / "request.json"
            request.write_text(json.dumps(payload))
            self.state_path = out / "state.json"
            self.current = {"status": "starting", "run_id": uid, "plan": plan}
            self.state_path.write_text(json.dumps(self.current))
            self.log = (out / "worker.log").open("w")
            self.process = subprocess.Popen(
                [
                    self.python,
                    str(self.worker),
                    "run",
                    "--request",
                    str(request),
                    "--out",
                    str(out),
                ],
                cwd=self.root,
                env=dict(os.environ, OPENBLAS_NUM_THREADS="1", MUJOCO_GL="egl"),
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
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait(timeout=5)
                self.current = {
                    "status": "cancelled",
                    "message": f"已停止 {self.label}；此前完成的回放仍保留",
                }
                self.state_path.write_text(json.dumps(self.current))
            return self.status()

    def close(self):
        self.cancel()
