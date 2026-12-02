"""The Go2 visual localizer's per-picture work on the Jetson's GPU (PyTorch CUDA), everything but PnP:

    raw BGR 1920x1080 ──upload, undistort (GpuUndistort: the cv2.remap of go2_camera, as 4-tap gathers)──►
    384x288 RGB ──XFeat network──► feats, logits, rel ──xfeat_post (r1_xfeat.keypoints_from_outputs in torch)──►
    keypoints, descriptors ──GpuViews: mutual NN + ratio test / guided re-matching against the visual map's
    descriptors (all on the GPU, batched over the candidate views)──► match indices ──cv2 PnP RANSAC (CPU)──► pose

Each step reproduces its CPU reference (r1_xfeat / r1_loc_lite / go2_camera, which stay as they are and remain the
fallback: device "onnx" or no CUDA) with the same thresholds and the same order of results; the numbers differ
only by float rounding (tests/test_go2_visual_gpu.py, docs/GO2_VISUAL_LOC.zh-CN.md "GPU").

torch 2.1 (JetPack 5, Orin) or newer, float32 throughout, TF32 off (with TF32 the keypoints disagree with the
ONNX model's). Never run the network with torch on the dock's CPU: JetPack's build returns NaN there.
"""

from __future__ import annotations

import math
import time

import numpy as np

from r1_xfeat import CELL, DESC_DIM, NET_H, NET_W

GUIDED_RATIO = 1.0


def no_tf32():
    import torch

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def _sync(device):
    import torch

    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


# ============================================================================================== undistortion
class GpuUndistort:
    """go2_camera.Go2Camera.virtual on the GPU. The sample positions are cv2's own (the CV_16SC2 maps the camera
    keeps: integer pixel + 1/32 fractions) and so are the weights (products of k/32) and the rounding, so the
    picture equals cv2.remap's exactly. -> float32 (1, 3, H, W) RGB 0..255"""

    def __init__(self, camera, device="cuda"):
        import torch

        self.camera, self.device = camera, device
        m1, m2 = camera.maps()
        frac = m2.astype(np.int64) & 1023
        x = m1[..., 0].astype(np.float64) + (frac & 31) / 32.0
        y = m1[..., 1].astype(np.float64) + (frac >> 5) / 32.0
        self.size = (int(m1.shape[1]), int(m1.shape[0]))
        W, H = camera.raw_size
        x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
        idx, wts = [], []
        for dy, dx, w in ((0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)), (1, 0, (1 - fx) * fy), (1, 1, fx * fy)):
            xx, yy = x0 + dx, y0 + dy
            inside = (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)          # BORDER_CONSTANT 0: outside counts 0
            idx.append(np.where(inside, np.clip(yy, 0, H - 1) * W + np.clip(xx, 0, W - 1), 0).ravel())
            wts.append(np.where(inside, w, 0.0).astype(np.float32).ravel())
        self.idx = torch.from_numpy(np.stack(idx)).to(device)              # (4, H*W) flat raw pixel
        self.wts = torch.from_numpy(np.stack(wts)).to(device)              # (4, H*W)
        self._pinned = None

    def upload(self, raw_bgr):
        """numpy uint8 (H, W, 3) -> GPU (H*W, 3) uint8 (through a pinned buffer)"""
        import torch

        raw = np.ascontiguousarray(raw_bgr)
        if self._pinned is None or self._pinned.shape != raw.shape:
            try:
                self._pinned = torch.empty(raw.shape, dtype=torch.uint8, pin_memory=True)
            except RuntimeError:
                self._pinned = torch.empty(raw.shape, dtype=torch.uint8)
        self._pinned.numpy()[...] = raw
        return self._pinned.to(self.device, non_blocking=True).reshape(-1, raw.shape[2])

    def __call__(self, raw_bgr):
        import torch

        if raw_bgr.shape[1] != self.camera.raw_size[0] or raw_bgr.shape[0] != self.camera.raw_size[1]:
            import cv2

            raw_bgr = cv2.resize(raw_bgr, tuple(self.camera.raw_size), interpolation=cv2.INTER_AREA)
        img = self.upload(raw_bgr)
        out = None
        for k in range(4):
            v = img[self.idx[k]].float() * self.wts[k][:, None]
            out = v if out is None else out + v
        # the 1/32 weights make every product and the sum exact in float32; cv2 rounds (sum + 1/2) down
        out = torch.clamp(torch.floor(out + 0.5), 0, 255)
        W, H = self.size
        return out.flip(1).t().reshape(1, 3, H, W).contiguous()           # BGR -> RGB, (1, 3, H, W)


# ============================================================================================== keypoints
def _sample_coords(pos, full_w, full_h, map_w, map_h):
    return pos[:, 0] / (full_w - 1) * map_w - 0.5, pos[:, 1] / (full_h - 1) * map_h - 0.5


def _gather(m, y, x):
    """m (C, h, w); zero outside. y, x int64 (N,) -> (C, N)"""
    _, h, w = m.shape
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    flat = y.clamp(0, h - 1) * w + x.clamp(0, w - 1)
    return m.reshape(m.shape[0], -1)[:, flat] * inside


def _cubic_weights(t, a=-0.75):
    def near(x):
        return ((a + 2) * x - (a + 3)) * x * x + 1

    def far(x):
        return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a

    return far(t + 1), near(t), near(1 - t), far(2 - t)


def xfeat_post(feats, logits, rel, n=1024, threshold=0.05, scale=(1.0, 1.0)):
    """r1_xfeat.keypoints_from_outputs in torch, on the tensors' device: feats (64, h, w), logits (65, h, w),
    rel (1, h, w) float32 -> keypoints (m, 2), unit descriptors (m, 64), both float32 tensors"""
    import torch
    import torch.nn.functional as F

    h, w = NET_H // CELL, NET_W // CELL
    feats = feats.reshape(DESC_DIM, h, w).float()
    logits = logits.reshape(CELL * CELL + 1, h, w).float()
    rel = rel.reshape(1, h, w).float()
    e = torch.exp(logits - logits.max(0, keepdim=True)[0])
    prob = (e / e.sum(0, keepdim=True))[: CELL * CELL]
    heat = prob.reshape(CELL, CELL, h, w).permute(2, 0, 3, 1).reshape(h * CELL, w * CELL)
    peak = (F.max_pool2d(heat[None, None], 5, stride=1, padding=2)[0, 0] == heat) & (heat > threshold)
    yx = torch.nonzero(peak)
    if not len(yx):
        return feats.new_zeros((0, 2)), feats.new_zeros((0, DESC_DIM))
    pos = yx.flip(1).float()
    u, v = _sample_coords(pos, NET_W, NET_H, heat.shape[1], heat.shape[0])
    score = _gather(heat[None], torch.round(v).long(), torch.round(u).long())[0]
    u, v = _sample_coords(pos, NET_W, NET_H, w, h)
    x0, y0 = torch.floor(u).long(), torch.floor(v).long()
    fx, fy = u - x0.float(), v - y0.float()
    # the four bilinear taps in one gather (a kernel launch costs ~40 us on the Orin: the launches, not the
    # arithmetic, were the time here); summed in the same order as r1_xfeat, so the same float results
    d01 = torch.tensor([0, 1], device=pos.device)
    g = _gather(rel, y0[None, None] + d01[:, None, None], x0[None, None] + d01[None, :, None])[0]   # (2, 2, N)
    relb = (g[0, 0] * ((1 - fx) * (1 - fy)) + g[0, 1] * (fx * (1 - fy))
            + g[1, 0] * ((1 - fx) * fy) + g[1, 1] * (fx * fy))
    score = score * relb
    order = torch.sort(-score, stable=True)[1][:n]
    order = order[score[order] > 0]
    pos = pos[order]
    dense = feats / torch.clamp(torch.linalg.norm(feats, dim=0, keepdim=True), min=1e-12)
    u, v = _sample_coords(pos, NET_W, NET_H, w, h)
    x0, y0 = torch.floor(u).long(), torch.floor(v).long()
    wx, wy = zip(*_cubic_weights(torch.stack([u - x0.float(), v - y0.float()])))     # x and y in one pass
    # the 4x4 bicubic taps in one gather (was 16 gathers of ~10 kernels each: 19 of the 28 ms on the Orin);
    # each row and then the rows summed in r1_xfeat's order -> the same float results
    d = torch.arange(-1, 3, device=pos.device)
    g = _gather(dense, y0[None, None] + d[:, None, None], x0[None, None] + d[None, :, None])   # (64, 4 y, 4 x, N)
    row = g[:, :, 0] * wx[0] + g[:, :, 1] * wx[1] + g[:, :, 2] * wx[2] + g[:, :, 3] * wx[3]   # (64, 4 y, N)
    out = row[:, 0] * wy[0] + row[:, 1] * wy[1] + row[:, 2] * wy[2] + row[:, 3] * wy[3]
    desc = out.t()
    desc = desc / torch.clamp(torch.linalg.norm(desc, dim=1, keepdim=True), min=1e-12)
    pos = pos * torch.tensor(scale, dtype=torch.float32, device=pos.device)[None]
    return pos, desc


class XFeatCuda:
    """r1_xfeat.XFeatNet's contract (``net(rgb) -> (keypoints, descriptors)`` numpy) with the network and the
    keypoint selection on the GPU; ``net.raw(raw_bgr)`` also undistorts there (after ``set_camera``).
    ``ms``: the last call's stage times (synchronised): undistort, net, post (download included)."""

    takes_raw = False

    def __init__(self, module, n=1024, device="cuda"):
        no_tf32()
        self.module = module.eval().to(device)
        self.n, self.device, self.name = n, device, "torch-cuda"
        self.ms = dict(resize=0.0, net=0.0, post=0.0)
        self.undistort = None

    def set_camera(self, camera):
        """undistort on the GPU too (only when the virtual camera is the network's size)"""
        if tuple(camera.size) == (NET_W, NET_H):
            self.undistort = GpuUndistort(camera, self.device)
            self.takes_raw = True

    def _run(self, x, scale, ms):
        import torch

        t1 = time.perf_counter()
        with torch.no_grad():
            feats, logits, rel = self.module(x)
            _sync(self.device)
            t2 = time.perf_counter()
            pos, desc = xfeat_post(feats[0], logits[0], rel[0], self.n, scale=scale)
            pos, desc = pos.cpu().numpy(), desc.cpu().numpy()
        t3 = time.perf_counter()
        ms.update(net=(t2 - t1) * 1e3, post=(t3 - t2) * 1e3)
        self.ms = ms
        return pos.astype(np.float32), desc.astype(np.float32)

    def __call__(self, rgb):
        import torch

        h, w = rgb.shape[:2]
        t0 = time.perf_counter()
        if (w, h) != (NET_W, NET_H):
            import cv2

            rgb = cv2.resize(rgb, (NET_W, NET_H), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device).permute(2, 0, 1)[None].float()
        _sync(self.device)
        return self._run(x, (w / NET_W, h / NET_H), dict(resize=(time.perf_counter() - t0) * 1e3))

    def raw(self, raw_bgr):
        """raw camera picture (BGR uint8) -> keypoints, descriptors in the virtual camera"""
        import torch

        t0 = time.perf_counter()
        with torch.no_grad():
            x = self.undistort(raw_bgr)
        _sync(self.device)
        return self._run(x, (1.0, 1.0), dict(undistort=(time.perf_counter() - t0) * 1e3))


# ============================================================================================== matching
class GpuViews:
    """The visual map's descriptors on the GPU (float16, all views, uploaded once) and r1_loc_lite's matching
    there: mutual_nn, guided, vote_views and localize_lite, same thresholds, same results in the same order (up
    to float rounding at the thresholds). PnP on the CPU: go2_pnp (P3P LO-RANSAC, default) or r1_loc_lite.pnp."""

    def __init__(self, db, device="cuda"):
        import torch

        no_tf32()
        self.db, self.device = db, device
        L = db.desc.shape[1]
        has = np.arange(L)[None] < np.asarray(db.count)[:, None]
        self.valid_np = has & np.isfinite(db.xyz).all(2)              # what LiteDatabase.view keeps
        self.desc = torch.from_numpy(np.ascontiguousarray(db.desc, np.float16)).to(device)
        self.valid = torch.from_numpy(self.valid_np).to(device)
        self.has = torch.from_numpy(has).to(device)                 # vote_views: the first count, 3D or not
        _sync(device)

    def _query(self, dq):
        import torch

        return torch.from_numpy(np.ascontiguousarray(dq, np.float32)).to(self.device)

    @staticmethod
    def _best_two(S):
        """per row of the last dim: best column (the first one on a tie, like numpy's argmax), its value, the
        second best value. Overwrites S. Two max passes, not topk(2): topk took 8.6 ms on (3, 1024, 1024) on the
        Orin, these two about 1 ms."""
        best, j = S.max(dim=-1)
        second = S.scatter_(-1, j[..., None], float("-inf")).max(dim=-1).values
        return j, best, second

    def mutual_nn(self, dq, views, ratio=0.95, mask=None, dq_t=None):
        """r1_loc_lite.mutual_nn(dq, view j) for every j in views -> [(query idx, slot idx in the view)]; a slot
        is a position in db.xyz[j] / db.desc[j] (LiteDatabase.view's P[ip] is db.xyz[j, slot])"""
        import torch

        views = np.asarray(views, np.int64)
        mask = self.valid if mask is None else mask
        dq_t = self._query(dq) if dq_t is None else dq_t
        nq = len(dq_t)
        vt = torch.from_numpy(views).to(self.device)
        ok = mask[vt]                                                   # (k, L)
        n_ok = ok.sum(1).cpu().numpy()
        if nq < 2:
            return [(np.zeros(0, int), np.zeros(0, int)) for _ in views]
        S = torch.matmul(dq_t[None], self.desc[vt].float().transpose(1, 2))        # (k, nq, L)
        S.masked_fill_(~ok[:, None, :], float("-inf"))
        col = S.argmax(1)                                                # (k, L); before _best_two overwrites S
        j, best, second = self._best_two(S)
        keep = (torch.gather(col, 1, j) == torch.arange(nq, device=self.device)[None]) & \
               ((1 - best) < ratio * ratio * (1 - second))
        keep, j = keep.cpu().numpy(), j.cpu().numpy()
        out = []
        for a in range(len(views)):
            if n_ok[a] < 2:
                out.append((np.zeros(0, int), np.zeros(0, int)))
                continue
            q = np.nonzero(keep[a])[0]
            out.append((q, j[a, q]))
        return out

    def guided(self, kq, dq, views, R, eye, K, size, radius, ratio=GUIDED_RATIO, min_sim=0.0, dq_t=None, kq_t=None):
        """r1_loc_lite.guided for every view -> [(query idx, slot idx)], ordered by slot like the CPU's"""
        import torch

        K = np.asarray(K, float)
        R, eye = np.asarray(R, float), np.asarray(eye, float)
        L = self.desc.shape[1]
        uv_all = np.zeros((len(views), L, 2), np.float32)
        inside_all = np.zeros((len(views), L), bool)
        for a, j in enumerate(views):                       # the projection exactly as r1_loc_lite.guided does it
            slots = np.nonzero(self.valid_np[j])[0]
            P = self.db.xyz[j, slots].astype(np.float64)
            Xc = (P - eye) @ R.T
            front = Xc[:, 2] > 0.1
            uv = np.full((len(P), 2), -1e6)
            uv[front] = (Xc[front] / Xc[front, 2:3]) @ K.T[:, :2]
            inside = front & (uv[:, 0] > -radius) & (uv[:, 0] < size[0] + radius) & (uv[:, 1] > -radius) & \
                (uv[:, 1] < size[1] + radius)
            uv_all[a, slots] = uv.astype(np.float32)
            inside_all[a, slots] = inside
        n_in = inside_all.sum(1)
        nq = len(kq)
        if nq < 2 or not (n_in >= 2).any():
            return [(np.zeros(0, int), np.zeros(0, int)) for _ in views]
        dq_t = self._query(dq) if dq_t is None else dq_t
        kq_t = self._query(kq) if kq_t is None else kq_t
        vt = torch.from_numpy(np.asarray(views, np.int64)).to(self.device)
        u = torch.from_numpy(uv_all).to(self.device)
        ins = torch.from_numpy(inside_all).to(self.device)
        dx = u[:, :, None, 0] - kq_t[None, None, :, 0]
        dy = u[:, :, None, 1] - kq_t[None, None, :, 1]
        D2 = dx * dx + dy * dy                                                  # (k, L, nq)
        S = torch.matmul(self.desc[vt].float(), dq_t.t())                       # (k, L, nq)
        S.masked_fill_((D2 > radius * radius) | ~ins[:, :, None], float("-inf"))
        col = S.argmax(1)                                                       # (k, nq); before _best_two
        j, best, second = self._best_two(S)                                     # (k, L)
        keep = (best > min_sim) & (torch.gather(col, 1, j) == torch.arange(L, device=self.device)[None]) & ins
        if ratio < 1.0:
            keep &= (1 - best) < ratio * ratio * (1 - torch.clamp(second, min=-1.0))
        keep, j = keep.cpu().numpy(), j.cpu().numpy()
        out = []
        for a in range(len(views)):
            if n_in[a] < 2:
                out.append((np.zeros(0, int), np.zeros(0, int)))
                continue
            s = np.nonzero(keep[a])[0]
            out.append((j[a, s], s))
        return out

    def vote_views(self, dq, xy, radius, top=5, sample=400, ratio=0.95, place_radius=3.0, chunk=32):
        """r1_loc_lite.vote_views, the candidates scored in batches on the GPU"""
        db = self.db
        cand = np.nonzero(np.linalg.norm(db.eye[:, :2] - np.asarray(xy, float)[None], axis=1) <= radius)[0]
        if not len(cand) or len(dq) < 8:
            return cand[:0]
        q = np.asarray(dq, np.float32)[np.linspace(0, len(dq) - 1, min(sample, len(dq))).astype(int)]
        q_t = self._query(q)
        score = np.zeros(len(cand), int)
        for s in range(0, len(cand), chunk):
            part = cand[s:s + chunk]
            for i, (iq, _) in enumerate(self.mutual_nn(None, part, ratio, mask=self.has, dq_t=q_t)):
                if int(db.count[part[i]]) >= 8:
                    score[s + i] = len(iq)
        order = cand[np.argsort(-score)]
        near = np.linalg.norm(db.eye[order, :2] - db.eye[order[0], :2], axis=1) <= place_radius
        return order[near][:top]

    def localize(self, kq, dq, K, size, prior, k=3, first="mnn", ratio=0.95, radius=120.0, refine=12.0, reproj=4.0,
                 iters=1000, min_matches=12, views=None, pnp="go2", pnp_opts=None, pnp_guess=True, first_min=None):
        """r1_loc_lite.localize_lite with the matching here; same arguments, same answer dict. The PnP:
        go2_pnp.localize_lite's pnp / pnp_opts / pnp_guess / first_min (None: go2_pnp.FIRST_MIN) ("r1":
        r1_loc_lite.pnp, the answer of localize_lite)"""
        from go2_pnp import FIRST_MIN, first_opts, solve
        from r1_loc_lite import look_w2c, nearest_views

        opts = dict(pnp_opts or {})
        db = self.db
        kq, dq, K = np.asarray(kq, np.float32), np.asarray(dq, np.float32), np.asarray(K, float)
        x, y, yaw = prior[:3]
        pitch = prior[3] if len(prior) > 3 else 0.0
        views = nearest_views(db, (x, y), yaw, k) if views is None else views
        res = dict(ok=False, inliers=0, views=[int(j) for j in views], matches=0, second_inliers=0, ambiguous=False)
        ms = dict(match=0.0, pnp=0.0)
        t0 = time.perf_counter()
        dq_t, kq_t = self._query(dq), self._query(kq)

        def gather(pairs):
            q = np.concatenate([iq for iq, _ in pairs]).astype(int)
            p3 = np.concatenate([db.xyz[j, ip].astype(np.float64).reshape(-1, 3) for j, (_, ip) in zip(views, pairs)])
            return q, p3

        if first == "guided":
            R0, eye0 = look_w2c(yaw, pitch), np.array([x, y, db.eye[views[0], 2]])
            pairs = self.guided(kq, dq, views, R0, eye0, K, size, radius, ratio, dq_t=dq_t, kq_t=kq_t)
        else:
            pairs = self.mutual_nn(dq, views, ratio, dq_t=dq_t)
        q, p3 = gather(pairs)
        ms["match"] += time.perf_counter() - t0
        res["matches"] = int(len(q))
        if len(q) < min_matches:
            res["ms"] = {a: round(b * 1000, 2) for a, b in ms.items()}
            return res
        t0 = time.perf_counter()
        frame = (db.R[views[0]], db.eye[views[0]])
        sol = solve(kq[q].astype(np.float64), p3, K, size[0], reproj, iters, frame, pnp,
                    **first_opts(pnp, opts, FIRST_MIN if first_min is None else first_min))
        ms["pnp"] += time.perf_counter() - t0
        if sol is not None and refine > 0:
            t0 = time.perf_counter()
            q, p3 = gather(self.guided(kq, dq, views, sol["R"], sol["eye"], K, size, refine, dq_t=dq_t, kq_t=kq_t))
            ms["match"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            sol2 = (solve(kq[q].astype(np.float64), p3, K, size[0], reproj, iters, frame, pnp,
                          guess=sol if pnp_guess else None, **opts) if len(q) >= min_matches else None)
            ms["pnp"] += time.perf_counter() - t0
            if sol2 is not None and sol2["inliers"] >= sol["inliers"]:
                sol = sol2
        res["ms"] = {a: round(b * 1000, 2) for a, b in ms.items()}
        if sol is not None:
            res.update(sol, ok=True)
        return res


def memory_mb(device="cuda"):
    import torch

    return dict(allocated=round(torch.cuda.memory_allocated(device) / 2**20, 1),
                max_allocated=round(torch.cuda.max_memory_allocated(device) / 2**20, 1))


def pose_diff(a, b):
    """position (m) and heading (deg) difference of two answer dicts with x, y, yaw"""
    d = abs((a["yaw"] - b["yaw"] + math.pi) % (2 * math.pi) - math.pi)
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"]), math.degrees(d)
