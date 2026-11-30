"""XFeat keypoints for the R1 on-board localizer (RK3576): the network on the NPU, everything else numpy + OpenCV.

The network is exported by ``r1_xfeat_prepare.py`` with a fixed input of 384x288 (XFeat needs multiples of 32)
and three raw outputs; this module reproduces XFeat's own ``detectAndCompute`` after the network:

    picture (any size, RGB uint8) --resize--> 384x288 --network--> feats (64, 36, 48), logits (65, 36, 48), rel (1, 36, 48)
    logits --softmax, 8x8 depth-to-space--> heatmap 288x384 --5x5 NMS, > 0.05--> candidates
    score = heatmap (nearest) * reliability (bilinear); best ``n`` kept
    descriptor = bicubic sample of the L2-normalised dense features, L2-normalised again
    keypoints scaled back to the input picture's pixels

``XFeatNet(...)(rgb)`` returns ``(keypoints (n, 2) float32 x y, descriptors (n, 64) float32 unit length)``, the same
contract as the lite localizer's ``local=`` extractor (``LocalLocalizer(db, local=XFeatNet.from_file(...))``).

Backends: ``*.rknn`` with rknn-toolkit-lite2 on the board's NPU, ``*.onnx`` with onnxruntime on any CPU, and
``XFeatNet.torch(weights)`` with the original PyTorch code (server-side reference only).
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

NET_W, NET_H = 384, 288
CELL = 8
DESC_DIM = 64


# ---------------------------------------------------------------------------------------------------------------
# grid_sample(align_corners=False, padding zeros) with XFeat's coordinate convention, in numpy


def _sample_coords(pos, full_w, full_h, map_w, map_h):
    """XFeat normalises a full-resolution position by (W-1, H-1) and grid_sample maps [-1, 1] onto pixel edges."""
    u = pos[:, 0] / (full_w - 1) * map_w - 0.5
    v = pos[:, 1] / (full_h - 1) * map_h - 0.5
    return u, v


def _gather(m, y, x):
    """m (C, h, w); zero outside the map. y, x integer arrays of the same shape -> (C, *shape)"""
    _, h, w = m.shape
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    out = m[:, np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]
    return out * inside


def sample_nearest(m, pos, full_w, full_h):
    u, v = _sample_coords(pos, full_w, full_h, m.shape[2], m.shape[1])
    return _gather(m, np.rint(v).astype(np.int64), np.rint(u).astype(np.int64))


def sample_bilinear(m, pos, full_w, full_h):
    u, v = _sample_coords(pos, full_w, full_h, m.shape[2], m.shape[1])
    x0, y0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    fx, fy = (u - x0).astype(np.float32), (v - y0).astype(np.float32)
    return (
        _gather(m, y0, x0) * ((1 - fx) * (1 - fy))
        + _gather(m, y0, x0 + 1) * (fx * (1 - fy))
        + _gather(m, y0 + 1, x0) * ((1 - fx) * fy)
        + _gather(m, y0 + 1, x0 + 1) * (fx * fy)
    )


def _cubic_weights(t, a=-0.75):
    """PyTorch's bicubic convolution weights for the 4 taps at offsets -1, 0, 1, 2"""
    def near(x):
        return ((a + 2) * x - (a + 3)) * x * x + 1

    def far(x):
        return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a

    return far(t + 1), near(t), near(1 - t), far(2 - t)


def sample_bicubic(m, pos, full_w, full_h):
    u, v = _sample_coords(pos, full_w, full_h, m.shape[2], m.shape[1])
    x0, y0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    wx = _cubic_weights((u - x0).astype(np.float32))
    wy = _cubic_weights((v - y0).astype(np.float32))
    out = 0.0
    for j, wyj in enumerate(wy):
        row = 0.0
        for i, wxi in enumerate(wx):
            row = row + _gather(m, y0 + j - 1, x0 + i - 1) * wxi
        out = out + row * wyj
    return out


# ---------------------------------------------------------------------------------------------------------------


def keypoints_from_outputs(feats, logits, rel, n=1024, threshold=0.05, scale=(1.0, 1.0)):
    """The three network outputs of one picture -> keypoints (m, 2) in the input picture's pixels, unit descriptors.

    feats (64, h, w), logits (65, h, w), rel (1, h, w) with h, w = NET_H / 8, NET_W / 8; scale = (sx, sy) from
    network pixels to the caller's picture."""
    feats = np.asarray(feats, np.float32).reshape(DESC_DIM, NET_H // CELL, NET_W // CELL)
    logits = np.asarray(logits, np.float32).reshape(CELL * CELL + 1, NET_H // CELL, NET_W // CELL)
    rel = np.asarray(rel, np.float32).reshape(1, NET_H // CELL, NET_W // CELL)
    h, w = logits.shape[1:]
    e = np.exp(logits - logits.max(0, keepdims=True))
    prob = (e / e.sum(0, keepdims=True))[: CELL * CELL]
    heat = prob.reshape(CELL, CELL, h, w).transpose(2, 0, 3, 1).reshape(h * CELL, w * CELL)
    heat = np.ascontiguousarray(heat, np.float32)
    peak = (cv2.dilate(heat, np.ones((5, 5), np.uint8)) == heat) & (heat > threshold)
    y, x = np.nonzero(peak)
    if not len(x):
        return np.zeros((0, 2), np.float32), np.zeros((0, DESC_DIM), np.float32)
    pos = np.stack([x, y], 1).astype(np.float32)
    score = sample_nearest(heat[None], pos, NET_W, NET_H)[0] * sample_bilinear(rel, pos, NET_W, NET_H)[0]
    order = np.argsort(-score, kind="stable")[:n]
    order = order[score[order] > 0]
    pos = pos[order]
    dense = feats / np.maximum(np.linalg.norm(feats, axis=0, keepdims=True), 1e-12)
    desc = sample_bicubic(dense, pos, NET_W, NET_H).T
    desc /= np.maximum(np.linalg.norm(desc, axis=1, keepdims=True), 1e-12)
    pos = pos * np.asarray(scale, np.float32)[None]
    return pos.astype(np.float32), desc.astype(np.float32)


class XFeatNet:
    """``run(x)`` takes one picture as uint8 RGB (1, NET_H, NET_W, 3) and returns the three raw outputs.
    The exported graph itself takes float32 (1, 3, NET_H, NET_W) in 0..255; the RKNN model takes the uint8 NHWC
    picture directly (converted with mean 0 / std 1)."""

    def __init__(self, run, n=1024, name="xfeat"):
        self.run, self.n, self.name = run, n, name
        self.ms = dict(resize=0.0, net=0.0, post=0.0)

    def __call__(self, rgb):
        h, w = rgb.shape[:2]
        t0 = time.perf_counter()
        x = rgb if (w, h) == (NET_W, NET_H) else cv2.resize(rgb, (NET_W, NET_H), interpolation=cv2.INTER_LINEAR)
        t1 = time.perf_counter()
        feats, logits, rel = self.run(np.ascontiguousarray(x)[None])
        t2 = time.perf_counter()
        out = keypoints_from_outputs(feats, logits, rel, self.n, scale=(w / NET_W, h / NET_H))
        t3 = time.perf_counter()
        self.ms = dict(resize=(t1 - t0) * 1e3, net=(t2 - t1) * 1e3, post=(t3 - t2) * 1e3)
        return out

    @classmethod
    def from_file(cls, model, n=1024, threads=None, core_mask=None):
        """``*.rknn`` on a Rockchip NPU (rknn-toolkit-lite2), ``*.onnx`` with onnxruntime on the CPU."""
        model = str(model)
        if model.endswith(".rknn"):
            from rknnlite.api import RKNNLite

            net = RKNNLite()
            if net.load_rknn(model) != 0:
                raise RuntimeError(f"{model} does not load")
            mask = getattr(RKNNLite, "NPU_CORE_AUTO", 0) if core_mask is None else core_mask
            if net.init_runtime(core_mask=mask) != 0:
                raise RuntimeError("the NPU runtime does not start (librknnrt.so / rknpu driver)")

            def run(x):
                return net.inference(inputs=[x], data_format="nhwc")[:3]

            return cls(run, n, Path(model).name)
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = int(threads)
        sess = ort.InferenceSession(model, opts, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name

        def run(x):
            return sess.run(None, {name: x.transpose(0, 3, 1, 2).astype(np.float32)})

        return cls(run, n, Path(model).name)

    @classmethod
    def torch(cls, module, n=1024, device="cpu"):
        """``module``: r1_xfeat_prepare.ExportNet (PyTorch), same inputs and outputs as the exported file."""
        import torch

        module = module.eval().to(device)

        def run(x):
            with torch.no_grad():
                out = module(torch.from_numpy(x.transpose(0, 3, 1, 2).astype(np.float32)).to(device))
            return [o.cpu().numpy() for o in out]

        return cls(run, n, "torch")
