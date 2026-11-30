"""Multi-floor navigation for the web viewer: bounded requests, a separate worker process, replay publication."""

from supernav.local_runtime import environment_python
from pathlib import Path
import json, math, os, re, signal, subprocess, tempfile, threading, uuid

FILES = {"rollout.mp4", "route.png", "summary.json", "trajectory.json", "plan.json"}
JSON = "application/json; charset=utf-8"
_LOAD = []


def server_load():
    """this server's compute load (scripts/local/system_load.py, shared with the robot-side service)"""
    if not _LOAD:
        import importlib.util

        path = Path(__file__).resolve().parents[3] / "scripts/local/system_load.py"
        spec = importlib.util.spec_from_file_location("supernav_system_load", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _LOAD.append(module.SystemLoad())
    return _LOAD[0].sample()


GO2_REAL_ACTIONS = {"site", "start", "plan", "go", "stop", "arm", "disarm", "clear"}
GO2_REAL_READS = {"layout", "state", "route", "camera.jpg"}


def proxy_go2_real(base, method, path, query="", body=None, timeout=None):
    """Forward one /api/go2real/ request to the real-robot service (scripts/local/go2_multifloor_service.py).
    -> (status code, body bytes, content type): JSON, or image/jpeg for camera.jpg. The page's polls pass through unchanged, so they still count as its heartbeat
    there: when this server or the page goes away, the service stops the robot by itself."""
    import urllib.error, urllib.request

    name = path.rsplit("/", 1)[-1]
    if not base:
        return 404, json.dumps({"error": "未连接真机服务：启动网页服务时加 --go2-real http://<机器人地址>:8792"},
                               ensure_ascii=False).encode(), JSON
    if (method == "GET" and name not in GO2_REAL_READS) or (method == "POST" and name not in GO2_REAL_ACTIONS):
        return 404, b'{"error": "Not found"}', JSON
    query = "observer=1" if query == "observer=1" else ""
    request = urllib.request.Request(base.rstrip("/") + path + ("?" + query if query else ""), data=body,
                                     method=method, headers={"Content-Type": "application/json"} if body else {})
    try:
        with urllib.request.urlopen(request, timeout=timeout or (2.0 if method == "GET" else 15.0)) as response:
            kind = response.headers.get("Content-Type", JSON)
            return response.status, response.read(), "image/jpeg" if kind.startswith("image/jpeg") else JSON
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), JSON
    except (OSError, ValueError) as exc:
        return 502, json.dumps({"error": f"真机服务无响应（{base}）：{exc}"}, ensure_ascii=False).encode(), JSON


class MultiFloorController:
    def __init__(self, root=None, python=None):
        self.root = Path(root) if root else Path(__file__).resolve().parents[3]
        self.python = python or environment_python("supernav-go2")
        self.worker = self.root / "scripts/local/multifloor_worker.py"
        self.runs = self.root / "data/go2/multifloor/runs"
        self.lock = threading.RLock()
        self.process = None
        self.log = None
        self.state_path = None
        self.current = {"status": "idle"}
        self.layout = self.reload()

    def reload(self):
        self.layout = json.loads(
            subprocess.check_output([self.python, str(self.worker), "layout"], cwd=self.root, text=True))
        return self.layout

    def payload(self, data):
        if not isinstance(data, dict):
            raise ValueError("请求必须为 JSON 对象")
        scene = data.get("scene", "demo")
        if not isinstance(scene, str) or scene not in self.layout:
            raise ValueError("场景不存在")
        floors = {f["id"]: f for f in self.layout[scene]["floors"]}

        def place(value, what):
            if not isinstance(value, dict) or value.get("floor") not in floors:
                raise ValueError(f"{what}楼层不存在")
            p, f = value.get("position"), floors[value["floor"]]
            if (not isinstance(p, list) or len(p) != 2
                    or any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) for v in p)):
                raise ValueError(f"{what}坐标必须为有限 [x, y]")
            for i, v in enumerate(p):
                if not f["origin"][i] <= v <= f["origin"][i] + f["shape"][i] * f["resolution"]:
                    raise ValueError(f"{what}坐标超出场景")
            return {"floor": value["floor"], "position": [float(p[0]), float(p[1])]}

        policy = data.get("policy")
        if policy not in (None, "moe", "rough"):
            raise ValueError("未知的行走策略")
        localization = data.get("localization", "sensors")
        if localization not in ("sensors", "truth"):
            raise ValueError("未知的定位方式")
        return {"scene": scene, "start": place(data.get("start"), "起点"), "goal": place(data.get("goal"), "终点"),
                "localization": localization, "policy": policy}

    def plan(self, data):
        payload = self.payload(data)
        with tempfile.TemporaryDirectory(prefix="multifloor-plan-") as tmp:
            request = Path(tmp) / "request.json"
            request.write_text(json.dumps(payload))
            p = subprocess.run([self.python, str(self.worker), "plan", "--request", str(request)],
                               cwd=self.root, capture_output=True, text=True, timeout=60)
        if p.returncode:
            lines = [line for line in p.stderr.strip().splitlines() if line.startswith("ValueError: ")]
            raise ValueError(lines[-1].removeprefix("ValueError: ") if lines else "规划失败，请检查日志")
        return json.loads(p.stdout)

    def status(self):
        with self.lock:
            if self.state_path and self.state_path.exists():
                try:
                    self.current = json.loads(self.state_path.read_text())
                except json.JSONDecodeError:
                    pass
            if self.process and self.process.poll() is not None:
                if self.current.get("status") not in ("completed", "failed", "cancelled"):
                    self.current.update(status="failed", message="工作进程提前结束")
                if self.log:
                    self.log.close()
                    self.log = None
            result = dict(self.current)
            if self.state_path:
                result["run_id"] = self.state_path.parent.name
            return result

    def recordings(self):
        items = []
        for path in self.runs.glob("*/summary.json"):
            if not re.fullmatch(r"[a-f0-9]{32}", path.parent.name) or not (path.parent / "rollout.mp4").is_file():
                continue
            data = json.loads(path.read_text())
            request = path.parent / "request.json"
            items.append({"run_id": path.parent.name, "timestamp": path.stat().st_mtime, "status": data["status"],
                          "floors": data.get("floors", []), "seconds": data["sim_seconds"],
                          "distance_m": data.get("path_length_m", 0), "localization": data.get("localization", ""), "policy": data.get("policy", ""),
                          "scene": json.loads(request.read_text()).get("scene", "demo") if request.is_file() else "demo"})
        return sorted(items, key=lambda item: item["timestamp"], reverse=True)

    def start(self, data):
        with self.lock:
            if self.process and self.process.poll() is None:
                raise FileExistsError("多楼层仿真正在运行，请先停止或等待完成")
            payload = self.payload(data)
            if not self.layout[payload["scene"]]["simulated"]:
                raise ValueError("该场景只有地图，没有动力学仿真场景")
            plan = self.plan(payload)
            uid = uuid.uuid4().hex
            out = self.runs / uid
            out.mkdir(parents=True)
            request = out / "request.json"
            request.write_text(json.dumps(payload))
            self.state_path = out / "state.json"
            self.current = {"status": "starting", "run_id": uid, "plan": plan}
            self.state_path.write_text(json.dumps(self.current))
            self.log = (out / "worker.log").open("w")
            self.process = subprocess.Popen(
                [self.python, str(self.worker), "run", "--request", str(request), "--out", str(out)],
                cwd=self.root, env=dict(os.environ, OPENBLAS_NUM_THREADS="1", MUJOCO_GL="egl"),
                stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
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
                self.current = {"status": "cancelled", "message": "已停止；此前完成的回放仍保留"}
                self.state_path.write_text(json.dumps(self.current))
            return self.status()

    def file(self, run_id, name):
        """path of a published file of one run, or None"""
        if not re.fullmatch(r"[a-f0-9]{32}", run_id) or name not in FILES:
            return None
        path = self.runs / run_id / name
        return path if path.is_file() else None

    def close(self):
        self.cancel()
