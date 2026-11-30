"""Render a site's 3D Gaussian splatting scan (the scanner's own `*_epoch_N.ply`) at any pinhole camera: colour,
depth along the optical axis, and accumulated opacity. Server side only (gsplat + CUDA), for building the visual
database the Go2 matches its front camera against.

    GaussianScene(ply).render(R, eye, K, W, H) -> rgb (H,W,3 uint8), depth (H,W float32 m), alpha (H,W float32)
        R    world -> camera rotation, OpenCV axes (x right, y down, z forward)
        eye  camera centre in the map (metres, Z up: the frame of the scan and of the site map)

The scanner's PLY holds degree-0 colour only (f_dc_*), so colour does not depend on the viewing direction.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814
GSPLAT = "/scratch/users/jingyu/builds/gsplat-1.6.0-sm120"    # a gsplat checkout with its CUDA extension built


def read_ply(path):
    """{property: float32 array} of a binary little-endian PLY's vertex element (float properties only)"""
    with open(path, "rb") as f:
        names, n = [], 0
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[2])
            elif line.startswith("property"):
                kind, name = line.split()[1:3]
                if kind != "float":
                    raise ValueError(f"PLY 属性 {name} 不是 float")
                names.append(name)
            elif line == "end_header":
                break
        data = np.fromfile(f, dtype="<f4", count=n * len(names)).reshape(n, len(names))
    return {k: data[:, i] for i, k in enumerate(names)}


class GaussianScene:
    def __init__(self, ply, device="cuda", gsplat=GSPLAT):
        if gsplat and gsplat not in sys.path:
            sys.path.insert(0, gsplat)
        import torch

        self.torch = torch
        self.device = torch.device(device)
        v = read_ply(ply)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(self.device)
        self.means = t(np.stack([v["x"], v["y"], v["z"]], 1))
        q = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1)          # w x y z
        self.quats = t(q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12))
        self.scales = t(np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1)))
        self.opacity = t(1.0 / (1.0 + np.exp(-v["opacity"])))
        self.colors = t(np.clip(0.5 + SH_C0 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1), 0.0, 1.0))
        self.count = len(v["x"])

    def render(self, R, eye, K, W, H, near=0.05, far=60.0):
        from gsplat import rasterization

        torch = self.torch
        viewmat = np.eye(4)
        viewmat[:3, :3] = R
        viewmat[:3, 3] = -np.asarray(R, float) @ np.asarray(eye, float)
        with torch.no_grad():
            out, alpha, _ = rasterization(self.means, self.quats, self.scales, self.opacity, self.colors,
                                          torch.tensor(viewmat, dtype=torch.float32, device=self.device)[None],
                                          torch.tensor(np.asarray(K, float), dtype=torch.float32, device=self.device)[None],
                                          int(W), int(H), near_plane=near, far_plane=far, render_mode="RGB+ED",
                                          packed=False)
        out = out[0].cpu().numpy()
        alpha = alpha[0, ..., 0].cpu().numpy()
        rgb = (np.clip(out[..., :3], 0, 1) * 255).astype(np.uint8)
        return rgb, out[..., 3].astype(np.float32), alpha.astype(np.float32)


def look(yaw, pitch=0.0):
    """world -> camera rotation (OpenCV axes) of a level camera looking along `yaw` (rad from +x), pitched up by
    `pitch` (rad): the same as r1_loc_lite.look_w2c"""
    f = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    return np.stack([r, np.cross(f, r), f])


if __name__ == "__main__":                       # quick look: python go2_gs_render.py scene.ply x y z yaw_deg out.png
    import cv2

    ply, x, y, z, yaw, out = sys.argv[1], *map(float, sys.argv[2:6]), sys.argv[6]
    K = np.array([[300.0, 0, 320], [0, 300.0, 240], [0, 0, 1]])
    rgb, depth, alpha = GaussianScene(ply).render(look(math.radians(yaw)), [x, y, z], K, 640, 480)
    cv2.imwrite(out, rgb[..., ::-1])
    print("depth median", float(np.median(depth[alpha > 0.5])), "alpha>0.5", float((alpha > 0.5).mean()))
