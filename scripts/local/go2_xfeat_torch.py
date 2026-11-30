"""XFeat on the Jetson's GPU: the network of r1_xfeat (same inputs, same three outputs as the exported
xfeat_384x288.onnx), run with PyTorch on CUDA; keypoints and descriptors are then taken exactly as r1_xfeat does
(numpy). Falls back to onnxruntime on the CPU when there is no torch / CUDA / XFeat source.

    net = load_xfeat(n=1024)            # "torch-cuda" when it can, else "onnx-cpu"; net.name says which
    kpts, desc = net(rgb)               # the r1_xfeat.XFeatNet contract

The network code and weights are XFeat's own (verlab/accelerated_features, Apache-2.0), expected at
<repo>/third_party/accelerated_features (modules/model.py, weights/xfeat.pt). The 8x8 unfold is a fixed stride-8
convolution, as in r1_xfeat_prepare.ExportNet (identical numbers). On the Go2 dock, torch is the system one
(JetPack, /usr/local/lib/python3.8/dist-packages), reached from the venv by a .pth file (see docs).
On CUDA the net is go2_visual_gpu.XFeatCuda: the keypoint selection runs there too (r1_xfeat's numpy, in torch),
and VisualLocalizer also undistorts and matches on the GPU; "onnx" keeps everything on the CPU as before.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
XFEAT_SRC = ROOT / "third_party/accelerated_features"
ONNX = ROOT / "data/go2/models/xfeat_384x288.onnx"


def export_net(src=XFEAT_SRC):
    """the PyTorch module: float32 (1, 3, 288, 384) RGB 0..255 -> feats, logits, rel"""
    import torch
    import torch.nn.functional as F

    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from modules.model import XFeatModel

    class ExportNet(torch.nn.Module):
        def __init__(self, weights):
            super().__init__()
            self.m = XFeatModel()
            self.m.load_state_dict(torch.load(weights, map_location="cpu"))
            self.m.eval()
            unfold = torch.zeros(64, 1, 8, 8)
            for i in range(8):
                for j in range(8):
                    unfold[i * 8 + j, 0, i, j] = 1.0
            self.register_buffer("unfold_w", unfold)

        def forward(self, x):
            m = self.m
            x = m.norm(x.mean(dim=1, keepdim=True))
            x1 = m.block1(x)
            x2 = m.block2(x1 + m.skip1(x))
            x3 = m.block3(x2)
            x4 = m.block4(x3)
            x5 = m.block5(x4)
            size = (x3.shape[-2], x3.shape[-1])
            feats = m.block_fusion(x3 + F.interpolate(x4, size, mode="bilinear") + F.interpolate(x5, size, mode="bilinear"))
            rel = m.heatmap_head(feats)
            logits = m.keypoint_head(F.conv2d(x, self.unfold_w, stride=8))
            return feats, logits, rel

    return ExportNet(Path(src) / "weights/xfeat.pt").eval()


def load_xfeat(n=1024, device="auto", threads=2, onnx=ONNX, src=XFEAT_SRC, log=print, post="gpu"):
    """device "auto": CUDA if torch has it and the XFeat source is there, else the ONNX model on the CPU;
    "cuda" / "cpu" (torch) / "onnx" to choose. Do not use "cpu" on the Go2 dock: JetPack's torch build returns NaN
    from this network on the CPU (2026-11-27); "auto" never picks it. The returned net's .name is "torch-cuda", "torch-cpu" or "onnx-cpu"."""
    from r1_xfeat import XFeatNet

    if device in ("auto", "cuda", "cpu"):
        try:
            import torch

            dev = "cuda" if device in ("auto", "cuda") and torch.cuda.is_available() else "cpu"
            if device == "auto" and dev != "cuda":
                raise RuntimeError("没有 CUDA")
            if dev == "cuda":
                # TF32 (on by default for convolutions on Ampere, the Orin) moves the logits by up to 0.2 and with them
                # which keypoints make the top 1024; in float32 the outputs equal the ONNX model's to 1e-4
                # (measured on the dock 2026-11-27)
                torch.backends.cudnn.allow_tf32 = False
                torch.backends.cuda.matmul.allow_tf32 = False
            if dev == "cuda" and post == "gpu":       # network and keypoint selection on the GPU (go2_visual_gpu)
                from go2_visual_gpu import XFeatCuda

                return XFeatCuda(export_net(src), n=n, device=dev)
            net = XFeatNet.torch(export_net(src), n=n, device=dev)
            net.name = f"torch-{dev}"
            return net
        except Exception as exc:                        # no torch / CUDA / source: the CPU path, as before
            if device != "auto":
                raise
            log(f"XFeat 用 CPU（onnxruntime）：{exc!r}")
    net = XFeatNet.from_file(onnx, n=n, threads=threads)
    net.name = "onnx-cpu"
    return net
