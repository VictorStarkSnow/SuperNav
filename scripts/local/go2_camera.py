"""The Go2's front camera as the visual localizer sees it: raw intrinsics and distortion, the undistorted "virtual"
pinhole camera the network and the visual map both use, and where the camera sits on the body.

    raw JPEG (VideoClient, 1920x1080) --undistort + centre crop--> virtual camera (384x288, 4:3, pinhole, K_v)
    camera pose in the map (R world->camera, eye) <--> body pose (x, y, yaw): the camera is `forward` m ahead of
    the body centre, looking `yaw_offset` rad left of the body's heading, `height` m above the floor, pitched up by
    `pitch` rad

All of it lives in data/go2/camera/go2_camera.json (written by the calibration, see docs). numpy + OpenCV only.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Go2Camera:
    raw_size: tuple = (1920, 1080)
    raw_K: list = field(default_factory=lambda: [[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
    dist: list = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])   # OpenCV k1 k2 p1 p2 k3
    size: tuple = (384, 288)                     # virtual camera (what XFeat and the visual map see)
    focal: float = 0.0                           # virtual focal length in px (0: same vertical view as the raw camera)
    height: float = 0.30                         # above the floor (m)
    pitch: float = 0.0                           # rad, + looks up
    forward: float = 0.30                        # ahead of the body centre (m)
    yaw_offset: float = 0.0                      # rad, camera heading - body heading
    source: str = "default"

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        for k in ("raw_size", "size"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=1, ensure_ascii=False))

    def to_dict(self):
        d = asdict(self)
        d["raw_size"], d["size"] = list(self.raw_size), list(self.size)
        return d

    @property
    def K(self):
        """virtual camera intrinsics"""
        W, H = self.size
        f = self.focal or float(self.raw_K[1][1]) * H / self.raw_size[1]
        return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])

    def maps(self):
        """cv2.remap maps raw -> virtual (computed once, kept)"""
        if getattr(self, "_maps", None) is None:
            import cv2

            W, H = self.size
            self._maps = cv2.initUndistortRectifyMap(np.array(self.raw_K, float), np.array(self.dist, float), None,
                                                     self.K, (W, H), cv2.CV_16SC2)
        return self._maps

    def virtual(self, raw):
        """raw picture (any channels) -> the virtual camera's picture"""
        import cv2

        if raw.shape[1] != self.raw_size[0] or raw.shape[0] != self.raw_size[1]:
            raw = cv2.resize(raw, tuple(self.raw_size), interpolation=cv2.INTER_AREA)
        m1, m2 = self.maps()
        return cv2.remap(raw, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    # ----------------------------------------------------------------------- poses
    @staticmethod
    def heading(R):
        """yaw and pitch (rad) of the optical axis of a world->camera rotation"""
        f = np.asarray(R, float)[2]
        return math.atan2(f[1], f[0]), math.asin(max(-1.0, min(1.0, f[2])))

    def body_from_camera(self, R, eye):
        """(x, y, yaw) of the body for a camera pose"""
        yaw_c, _ = self.heading(R)
        yaw = yaw_c - self.yaw_offset
        x = eye[0] - self.forward * math.cos(yaw)
        y = eye[1] - self.forward * math.sin(yaw)
        return x, y, math.atan2(math.sin(yaw), math.cos(yaw))

    def camera_from_body(self, x, y, yaw):
        """(x, y, yaw) of the camera for a body pose (what the visual map's poses are indexed by)"""
        return x + self.forward * math.cos(yaw), y + self.forward * math.sin(yaw), yaw + self.yaw_offset
