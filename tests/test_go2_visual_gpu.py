"""The GPU path of the Go2 visual localizer (go2_visual_gpu) against its CPU references (r1_xfeat, r1_loc_lite,
go2_camera): same pictures, keypoints, matches and poses. Skipped without torch + CUDA (the conda envs of the
suite have no torch; run them in an env that has, e.g. `scanner`)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/local"))

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")
if not torch.cuda.is_available():
    pytest.skip("no CUDA", allow_module_level=True)

import go2_pnp  # noqa: E402
import r1_loc_lite  # noqa: E402
import r1_xfeat  # noqa: E402
from go2_camera import Go2Camera  # noqa: E402
from go2_visual_gpu import GpuUndistort, GpuViews, xfeat_post  # noqa: E402

BENCH = ROOT / "data/go2/site_1027/visual_bench"
DB = ROOT / "data/go2/site_1027/visual"


def test_undistortion_on_the_gpu_equals_cv2_remap_exactly():
    cam = Go2Camera(raw_K=[[1160.0, 0, 992.4], [0, 1160.0, 525.2], [0, 0, 1]], dist=[-0.312, 0.067, 0, 0, 0])
    rng = np.random.default_rng(1)
    raw = cv2.GaussianBlur(rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8), (3, 3), 0)
    ref = cv2.cvtColor(cam.virtual(raw), cv2.COLOR_BGR2RGB)
    got = GpuUndistort(cam)(raw)[0].permute(1, 2, 0).cpu().numpy()
    assert got.shape == ref.shape
    assert np.array_equal(got.astype(np.uint8), ref)


def test_keypoint_selection_in_torch_equals_r1_xfeat_numpy():
    rng = np.random.default_rng(2)
    h, w = r1_xfeat.NET_H // 8, r1_xfeat.NET_W // 8
    for seed in range(3):
        feats = rng.normal(size=(64, h, w)).astype(np.float32)
        logits = (rng.normal(size=(65, h, w)) * 3).astype(np.float32)
        rel = rng.uniform(0, 1, (1, h, w)).astype(np.float32)
        k0, d0 = r1_xfeat.keypoints_from_outputs(feats, logits, rel, n=1024, scale=(2.0, 1.5))
        k1, d1 = (t.cpu().numpy() for t in xfeat_post(*(torch.from_numpy(a).cuda() for a in (feats, logits, rel)),
                                                       n=1024, scale=(2.0, 1.5)))
        assert len(k0) == len(k1) > 500
        assert np.mean(np.all(k0 == k1, axis=1)) > 0.99            # scores equal to the last bit may swap places
        row = {tuple(k): i for i, k in enumerate(k1)}
        assert set(row) == {tuple(k) for k in k0}
        assert np.abs(d0 - d1[[row[tuple(k)] for k in k0]]).max() < 1e-5


class FakeDB:
    """a LiteDatabase in memory: views on a circle looking at points scattered in a room"""

    def __init__(self, M=8, L=96, seed=3):
        rng = np.random.default_rng(seed)
        self.size = (384, 288)
        self.K = np.array([[300.0, 0, 192], [0, 300.0, 144], [0, 0, 1]])
        self.yaw = np.linspace(0, 2 * math.pi, M, endpoint=False)
        self.eye = np.stack([np.cos(self.yaw) * 0.5, np.sin(self.yaw) * 0.5, np.full(M, 0.4)], 1)
        self.R = np.stack([r1_loc_lite.look_w2c(a) for a in self.yaw])
        self.count = rng.integers(L - 20, L + 1, M)
        self.xyz = np.full((M, L, 3), np.nan, np.float32)
        self.desc = np.zeros((M, L, 64), np.float16)
        self.kpts = np.zeros((M, L, 2), np.float32)
        self.points = rng.uniform([-6, -6, 0], [6, 6, 2.5], (600, 3))
        self.point_desc = rng.normal(size=(600, 64)).astype(np.float32)
        self.point_desc /= np.linalg.norm(self.point_desc, axis=1, keepdims=True)
        for j in range(M):
            Xc = (self.points - self.eye[j]) @ self.R[j].T
            seen = np.nonzero(Xc[:, 2] > 0.5)[0][: self.count[j]]
            n = len(seen)
            self.count[j] = n
            self.xyz[j, :n] = self.points[seen]
            self.xyz[j, : n : 7] = np.nan                               # some keypoints without depth
            d = self.point_desc[seen] + rng.normal(scale=0.05, size=(n, 64))
            self.desc[j, :n] = (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float16)

    def __len__(self):
        return len(self.eye)

    view = r1_loc_lite.LiteDatabase.view


def query(db, j, rng, noise=0.08):
    """keypoints / descriptors of a picture taken at view j's pose (plus clutter)"""
    Xc = (db.points - db.eye[j]) @ db.R[j].T
    front = Xc[:, 2] > 0.3
    uv = (Xc[front] / Xc[front, 2:3]) @ db.K.T[:, :2]
    inside = (uv[:, 0] > 0) & (uv[:, 0] < 384) & (uv[:, 1] > 0) & (uv[:, 1] < 288)
    kq = uv[inside] + rng.normal(scale=1.0, size=(inside.sum(), 2))
    dq = db.point_desc[np.nonzero(front)[0][inside]] + rng.normal(scale=noise, size=(inside.sum(), 64))
    clutter = rng.normal(size=(40, 64))
    kq = np.concatenate([kq, rng.uniform([0, 0], [384, 288], (40, 2))]).astype(np.float32)
    dq = np.concatenate([dq, clutter])
    dq = (dq / np.linalg.norm(dq, axis=1, keepdims=True)).astype(np.float32)
    return kq, dq


def test_best_two_takes_the_first_column_on_a_tie_like_numpy():
    """GpuViews._best_two (two max passes, not topk) against r1_loc_lite._best_two, ties and -inf rows included"""
    S = np.array([[0.5, 0.9, 0.9, 0.1], [0.3, 0.3, 0.3, 0.3], [-np.inf, 0.7, -np.inf, -np.inf],
                  [-np.inf] * 4, [0.2, 0.8, 0.4, 0.8]], np.float32)
    j, best, second = (t.cpu().numpy() for t in GpuViews._best_two(torch.from_numpy(S.copy()).cuda()))
    j0, best0, second0 = r1_loc_lite._best_two(S.copy())
    rows = np.isfinite(best0)                        # an all -inf row: any column, nothing passes the tests
    assert np.array_equal(j[rows], j0[rows])
    assert np.array_equal(best, best0) and np.array_equal(second, second0)


def test_matching_on_the_gpu_gives_the_numpy_matches_in_the_same_order():
    db = FakeDB()
    g = GpuViews(db)
    rng = np.random.default_rng(4)
    for j in range(len(db)):
        kq, dq = query(db, j, rng)
        views = [j, (j + 1) % len(db), (j + 3) % len(db)]
        for v, (iq, slot) in zip(views, g.mutual_nn(dq, views)):
            P, dd = db.view(v)
            q0, p0 = r1_loc_lite.mutual_nn(dq, dd)
            assert np.array_equal(iq, q0)
            assert np.array_equal(db.xyz[v, slot].astype(np.float64), P[p0])
        R = r1_loc_lite.look_w2c(db.yaw[j] + 0.03)
        for radius, ratio in ((12.0, 1.0), (120.0, 0.95)):
            pairs = g.guided(kq, dq, views, R, db.eye[j] + 0.05, db.K, db.size, radius, ratio)
            for v, (iq, slot) in zip(views, pairs):
                P, dd = db.view(v)
                q0, p0 = r1_loc_lite.guided(kq, dq, P, dd, R, db.eye[j] + 0.05, db.K, db.size, radius, ratio)
                assert np.array_equal(iq, q0)
                assert np.array_equal(db.xyz[v, slot].astype(np.float64), P[p0])
        assert sum(len(iq) for iq, _ in pairs) > 20


def test_localize_and_vote_on_the_gpu_answer_as_localize_lite():
    db = FakeDB(M=12, L=160)
    g = GpuViews(db)
    rng = np.random.default_rng(5)
    solved = 0
    for j in range(len(db)):
        kq, dq = query(db, j, rng, noise=0.03)
        prior = (db.eye[j, 0] + 0.1, db.eye[j, 1] - 0.1, db.yaw[j] + 0.05)
        a = r1_loc_lite.localize_lite(kq, dq, db.K, db.size, db, prior, iters=300)
        b = g.localize(kq, dq, db.K, db.size, prior, iters=300, pnp="r1")
        assert (a["ok"], a["inliers"], a["matches"], a["views"]) == (b["ok"], b["inliers"], b["matches"], b["views"])
        if a["ok"]:
            solved += 1
            assert np.allclose(a["eye"], b["eye"]) and np.allclose(a["R"], b["R"])
        # the default PnP (go2_pnp): the CPU twin go2_pnp.localize_lite gives the same answer
        c = go2_pnp.localize_lite(kq, dq, db.K, db.size, db, prior, iters=300)
        d = g.localize(kq, dq, db.K, db.size, prior, iters=300)
        assert (c["ok"], c["inliers"], c["matches"]) == (d["ok"], d["inliers"], d["matches"])
        if c["ok"]:
            assert np.allclose(c["eye"], d["eye"]) and np.allclose(c["R"], d["R"])
        assert np.array_equal(r1_loc_lite.vote_views(dq, db, (0, 0), 3.0, top=3), g.vote_views(dq, (0, 0), 3.0, top=3, chunk=5))
    assert solved >= len(db) // 2


@pytest.mark.skipif(not (BENCH / "priors.json").is_file() or not (DB / "db.npz").is_file(),
                    reason="site_1027 visual map / bench pictures not here")
def test_the_gpu_localizer_answers_the_site_pictures_as_the_cpu_one():
    pytest.importorskip("onnxruntime")
    from go2_visual_gpu import pose_diff
    from go2_visual_loc import VisualLocalizer

    gpu = VisualLocalizer(DB, device="cuda", log=lambda *a: None, post="gpu", match="gpu")
    cpu = VisualLocalizer(DB, device="onnx", log=lambda *a: None)
    assert gpu.net.name == "torch-cuda" and gpu.gpu is not None and cpu.gpu is None
    priors = json.loads((BENCH / "priors.json").read_text())
    solved = 0
    for name, p in priors.items():
        raw = cv2.imread(str(BENCH / name))
        fg, fc = gpu.features(raw), cpu.features(raw)
        assert len(fg[0]) == len(fc[0])
        d = np.linalg.norm(fg[0][:, None] - fc[0][None], axis=2)            # order may differ at equal scores
        i = d.argmin(1)
        close = d[np.arange(len(i)), i] < 1.0
        assert close.mean() > 0.99
        assert np.median(np.sum(fg[1][close] * fc[1][i[close]], axis=1)) > 0.999
        att = tuple(p["attitude"]) if p.get("attitude") else None
        a, b = gpu.near(fg, p["body"], att), cpu.near(fc, p["body"], att)
        assert a["ok"] == b["ok"]
        if a["ok"]:
            solved += 1
            dm, dd = pose_diff(a, b)
            assert dm < 0.05 and dd < 0.5
            assert abs(a["inliers"] - b["inliers"]) <= max(3, 0.1 * b["inliers"])
    assert solved >= 4


@pytest.mark.skipif(not (BENCH / "priors.json").is_file() or not (DB / "db.npz").is_file(),
                    reason="site_1027 visual map / bench pictures not here")
def test_the_go2_pnp_answers_the_site_pictures_as_the_old_pnp():
    """go2_pnp (default) against r1_loc_lite.pnp on the bench pictures: the same ones localize (now2, f0, f5-f7;
    f1-f4 do not), poses within the old PnP's own spread over match orders (~0.1 m, a few degrees on f7)"""
    from go2_visual_gpu import pose_diff
    from go2_visual_loc import VisualLocalizer

    new = VisualLocalizer(DB, device="cuda", log=lambda *a: None)
    old = VisualLocalizer(DB, device="cuda", log=lambda *a: None, pnp="r1")
    old.net, old.gpu = new.net, new.gpu
    priors = json.loads((BENCH / "priors.json").read_text())
    for name, p in priors.items():
        feats = new.features(cv2.imread(str(BENCH / name)))
        att = tuple(p["attitude"]) if p.get("attitude") else None
        a, b = new.near(feats, p["body"], att), old.near(feats, p["body"], att)
        assert a["ok"] == b["ok"], name
        assert a["ok"] == (name in ("now2.jpg", "f0.jpg", "f5.jpg", "f6.jpg", "f7.jpg")), name
        if a["ok"]:
            dm, dd = pose_diff(a, b)
            assert dm < 0.15 and dd < 3.0, (name, dm, dd)
            assert a["inliers"] >= 0.9 * b["inliers"], name
