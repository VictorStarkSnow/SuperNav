"""Resolve only atomically published scanner scene IDs, never user-supplied paths."""

import json, re, threading
from pathlib import Path
from .navigation import NavigationController


class NavigationRegistry:
    def __init__(self, root, python, default=None):
        self.root = Path(root)
        self.python = python
        self.default = default
        self.controllers = {}
        self.lock = threading.RLock()

    def get(self, scene):
        if not scene:
            return self.default
        if not re.fullmatch(r"[a-f0-9]{12}", scene):
            raise ValueError("无效场景 ID")
        record = self.root / f"{scene}.json"
        if not record.is_file():
            raise ValueError("此场景尚未通过仿真验证")
        data = json.loads(record.read_text())
        if data.get("status") != "ready" or data.get("job_id") != scene:
            raise ValueError("场景尚未就绪")
        assets = Path(data["assets"]).resolve()
        if not assets.is_relative_to(self.root.parent.resolve()):
            raise ValueError("场景目录不在注册资产范围内")
        with self.lock:
            # A newly published generation must not orphan the stop/status handle
            # of a route still executing on this scene's previous generation.
            for controller in self.controllers.values():
                if (
                    getattr(controller, "scanner_scene_id", None) == scene
                    and controller.process
                    and controller.process.poll() is None
                ):
                    return controller
            key = str(assets)
            if key not in self.controllers:
                self.controllers[key] = NavigationController(assets, self.python)
                self.controllers[key].scanner_scene_id = scene
            return self.controllers[key]

    def start(self, controller, payload):
        with self.lock:
            all_controllers = list(self.controllers.values()) + (
                [self.default] if self.default else []
            )
            if any(c.process and c.process.poll() is None for c in all_controllers):
                raise FileExistsError("已有场景正在仿真，请先完成或停止")
            return controller.start(payload)

    def close(self):
        for controller in self.controllers.values():
            controller.close()
