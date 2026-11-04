"""Synchronous on-board camera client; one persistent GS process per episode."""

from supernav.local_runtime import environment_python
import json
import math
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[2]


class LiveCamera:
    def __init__(self, out, route):
        self.out = Path(out)
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / "data/g1/robot.xml"))
        self.data = mujoco.MjData(self.model)
        for i, ob in enumerate(route.get("obstacles", [])):
            gid = self.model.geom(f"obstacle_{i}").id
            self.model.geom_pos[gid] = [
                ob["center"][0],
                -ob["center"][1],
                ob["base_height"] + 0.3,
            ]
        self.renderer = mujoco.Renderer(self.model, 360, 640)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[3] = 0
        self.torso = self.model.body("torso_link").id
        self.log = (self.out / "live-renderer.log").open("w")
        self.process = subprocess.Popen(
            [
                environment_python("habitat-gs"),
                str(ROOT / "scripts/local/g1_live_renderer.py"),
                str(self.out),
            ],
            stdin=subprocess.PIPE,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
        )
        self.sequence = 0

    def capture(self, frame, cancelled=lambda: False):
        self.data.qpos[:] = frame["qpos"]
        mujoco.mj_forward(self.model, self.data)
        torso_rotation = self.data.xmat[self.torso].reshape(3, 3)
        # Virtual chest camera: +X forward, +Y left, +Z up in torso frame.
        eye = self.data.xpos[self.torso] + torso_rotation @ np.array([0.16, 0, 0.25])
        rotation = torso_rotation @ np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
        self.model.cam_pos[0] = eye
        mujoco.mju_mat2Quat(self.model.cam_quat[0], rotation.ravel())
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=0, scene_option=self.option)
        rgb = self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        self.renderer.enable_segmentation_rendering()
        mask = self.renderer.render()[:, :, 0] >= 0
        self.renderer.disable_segmentation_rendering()
        np.savez(
            self.out / "live-input.npz",
            rgb=rgb,
            depth=depth,
            mask=mask,
            position=eye,
            rotation=rotation,
        )
        request = dict(
            sequence=self.sequence,
            sim_time=frame["t"],
            position=eye.tolist(),
            rotation=rotation.tolist(),
            qpos=frame["qpos"],
        )
        self.process.stdin.write((json.dumps(request) + "\n").encode())
        self.process.stdin.flush()
        deadline = time.monotonic() + (180 if self.sequence == 0 else 30)
        while True:
            if cancelled():
                return
            if self.process.poll() is not None:
                raise RuntimeError("高斯实时渲染进程退出，请查看 live-renderer.log")
            ack = self.out / "live.json"
            if (
                ack.exists()
                and json.loads(ack.read_text())["sequence"] == self.sequence
            ):
                break
            if time.monotonic() > deadline:
                raise TimeoutError("等待高斯相机帧超时")
            time.sleep(0.01)
        self.sequence += 1

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.renderer.close()
        self.log.close()
