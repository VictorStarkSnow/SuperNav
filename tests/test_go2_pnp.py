"""go2_pnp: the Go2 visual localizer's P3P LO-RANSAC (r1_loc_lite.pnp's replacement) on synthetic matches with a
known pose: accuracy at 50-80% outliers, no answer from pure outliers, the batched Grunert P3P, the "r1" switch."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/local"))

import go2_pnp  # noqa: E402

K = np.array([[230.0, 0, 192], [0, 230.0, 144], [0, 0, 1]])
W, H = 384, 288


def rot(yaw, pitch=0.0, roll=0.0):
    """world -> camera rotation of a camera looking along +x rotated by yaw (z up), then pitch / roll"""
    base = np.array([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]])          # camera z = world x, camera y = -world z
    cz, sz = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    cp, sp = math.cos(pitch), math.sin(pitch)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    cr, sr = math.cos(roll), math.sin(roll)
    Rr = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Rr @ Rx @ base @ Rz.T


def scene(rng, n_in, n_out, R, eye, noise=0.3):
    """n_in correct matches (pixel noise `noise`) and n_out wrong ones (a random map point for each keypoint)"""
    pts = []
    while len(pts) < n_in:
        X = eye + rng.uniform([-8, -8, -1.5], [8, 8, 2.5], (4 * n_in, 3))
        Xc = (X - eye) @ R.T
        uv = (Xc / Xc[:, 2:3]) @ K.T[:, :2]
        ok = (Xc[:, 2] > 0.5) & (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H)
        pts.extend(zip(X[ok], uv[ok]))
    X = np.array([p[0] for p in pts[:n_in]])
    uv = np.array([p[1] for p in pts[:n_in]]) + rng.normal(scale=noise, size=(n_in, 2))
    Xo = eye + rng.uniform([-8, -8, -1.5], [8, 8, 2.5], (n_out, 3))
    uvo = rng.uniform([0, 0], [W, H], (n_out, 2))
    p3, p2 = np.concatenate([X, Xo]), np.concatenate([uv, uvo])
    perm = rng.permutation(len(p3))
    return p2[perm], p3[perm]


def angle_deg(Ra, Rb):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Ra @ Rb.T) - 1) / 2))))


def test_needed_samples_follow_the_ransac_formula():
    assert go2_pnp.needed_samples(0.3, 0.999) == pytest.approx(math.log(0.001) / math.log(1 - 0.027))
    assert 240 < go2_pnp.needed_samples(0.3, 0.999) < 260                 # the ~250 of P3P at 30% inliers
    assert go2_pnp.needed_samples(0.0, 0.999) == math.inf
    assert go2_pnp.needed_samples(1.0, 0.999) == 1


def test_grunert_p3p_recovers_random_poses_exactly():
    rng = np.random.default_rng(1)
    M = 300
    P = rng.uniform(-2, 2, (M, 3, 3))
    hit = 0
    with np.errstate(all="ignore"):
        for i in range(M):
            R = rot(rng.uniform(-math.pi, math.pi), rng.uniform(-0.3, 0.3), rng.uniform(-0.2, 0.2))
            eye = -R.T @ np.array([0, 0, 6.0]) + rng.normal(scale=0.3, size=3)
            t = -R @ eye
            Xc = P[i] @ R.T + t
            J = Xc / np.linalg.norm(Xc, axis=1, keepdims=True)
            Rs, ts, m = go2_pnp.p3p_grunert(P[i:i + 1], J[None])
            assert np.all(m == 0) and len(Rs) <= 4
            err = [np.abs(Rh - R).max() + np.abs(th - t).max() for Rh, th in zip(Rs, ts)]
            hit += bool(err) and min(err) < 1e-6
    assert hit >= 0.99 * M


def test_degenerate_samples_give_no_pose():
    P = np.array([[[0.0, 0, 5], [1, 0, 5], [2, 0, 5]],              # collinear
                  [[0.0, 0, 5], [0, 0, 5], [1, 1, 5]]])             # two points the same
    J = P / np.linalg.norm(P, axis=2, keepdims=True)
    with np.errstate(all="ignore"):
        Rs, ts, m = go2_pnp.p3p_grunert(P, J)
    assert np.isfinite(Rs).all() and np.isfinite(ts).all()
    assert not np.any(m == 1)


needs_cv2 = pytest.mark.skipif(importlib.util.find_spec("cv2") is None, reason="no OpenCV in this env")


@needs_cv2
@pytest.mark.parametrize("outliers", [0.5, 0.6, 0.7, 0.8])
@pytest.mark.parametrize("with_frame", [False, True])
def test_pnp_finds_the_known_pose_among_outliers(outliers, with_frame):
    rng = np.random.default_rng(int(outliers * 100) + with_frame)
    R, eye = rot(0.7, 0.05, -0.02), np.array([3.0, -1.0, 0.4])
    n_in = 120
    n_out = int(round(n_in * outliers / (1 - outliers)))
    p2, p3 = scene(rng, n_in, n_out, R, eye)
    # the database camera the points are solved from: 0.4 m and 10 degrees away
    frame = (rot(0.7 + math.radians(10)), eye + np.array([0.3, 0.25, 0.0])) if with_frame else None
    sol = go2_pnp.pnp(p2, p3, K, W, 4.0, 1000, frame)
    assert sol is not None
    assert np.linalg.norm(sol["eye"] - eye) < 0.03
    assert angle_deg(sol["R"], R) < 0.3
    tol = 4.0 * W / 960
    assert 0.9 * n_in <= sol["inliers"] <= n_in + 0.02 * n_out + 2   # ~all right ones, few wrong ones by chance
    assert sol["samples"] <= 1000
    again = go2_pnp.pnp(p2, p3, K, W, 4.0, 1000, frame)                     # seeded: the same answer
    assert again["inliers"] == sol["inliers"] and np.array_equal(again["eye"], sol["eye"])
    assert tol == pytest.approx(1.6)


@needs_cv2
def test_easy_input_stops_early():
    rng = np.random.default_rng(5)
    R, eye = rot(-1.2), np.array([0.0, 2.0, 0.5])
    p2, p3 = scene(rng, 200, 50, R, eye)
    sol = go2_pnp.pnp(p2, p3, K, W, 4.0, 500, None)
    assert sol is not None and sol["samples"] < 150                         # 80% inliers: min_iters, not 500
    assert np.linalg.norm(sol["eye"] - eye) < 0.03


@needs_cv2
@pytest.mark.parametrize("solver", ["grunert", "ap3p", "p3p"])
def test_pure_outliers_give_no_pose(solver):
    rng = np.random.default_rng(7)
    for trial in range(3):
        n = 300
        p3 = rng.uniform([-8, -8, -1.5], [8, 8, 2.5], (n, 3)) + np.array([0, 0, 0.0])
        p2 = rng.uniform([0, 0], [W, H], (n, 2))
        frame = (rot(0.3 * trial), np.array([0.0, 0.0, 0.4]))
        sol = go2_pnp.pnp(p2, p3, K, W, 4.0, 500, frame, solver=solver)
        assert sol is None or sol["inliers"] < go2_pnp.FIRST_MIN


@needs_cv2
def test_a_close_guess_is_refined_without_sampling():
    rng = np.random.default_rng(9)
    R, eye = rot(2.0, -0.04), np.array([-1.0, 0.5, 0.45])
    p2, p3 = scene(rng, 150, 350, R, eye)
    guess = dict(R=rot(2.0 + math.radians(1.5), -0.04), eye=eye + np.array([0.08, -0.05, 0.0]))
    frame = (rot(2.1), eye + np.array([0.2, 0.0, 0.0]))
    sol = go2_pnp.pnp(p2, p3, K, W, 4.0, 500, frame, guess=guess, guess_iters=0)
    assert sol is not None and sol["samples"] == 0
    assert np.linalg.norm(sol["eye"] - eye) < 0.03 and angle_deg(sol["R"], R) < 0.3
    full = go2_pnp.pnp(p2, p3, K, W, 4.0, 500, frame, guess=guess)
    assert abs(full["inliers"] - sol["inliers"]) <= 3


@needs_cv2
def test_solve_switches_between_the_two_pnps():
    import r1_loc_lite

    rng = np.random.default_rng(11)
    R, eye = rot(0.2), np.array([1.0, 1.0, 0.4])
    p2, p3 = scene(rng, 150, 150, R, eye)
    frame = (rot(0.25), eye + np.array([0.1, 0.1, 0.0]))
    a = go2_pnp.solve(p2, p3, K, W, 4.0, 300, frame, impl="r1")
    b = r1_loc_lite.pnp(p2, p3, K, W, 4.0, 300, frame)
    assert a["inliers"] == b["inliers"] and np.array_equal(a["eye"], b["eye"])
    c = go2_pnp.solve(p2, p3, K, W, 4.0, 300, frame, impl="go2", ransac_mul=1.5)
    assert np.linalg.norm(c["eye"] - eye) < 0.03
    with pytest.raises(ValueError):
        go2_pnp.solve(p2, p3, K, W, 4.0, 300, frame, impl="epnp")
    with pytest.raises(ValueError):
        go2_pnp.pnp(p2, p3, K, W, 4.0, 300, frame, solver="dlt")


class TinyDB:
    """a LiteDatabase in memory: 6 views on a circle looking out at points scattered around"""

    def __init__(self, seed=3, M=6, L=150):
        import r1_loc_lite

        rng = np.random.default_rng(seed)
        self.size, self.K = (W, H), K
        self.yaw = np.linspace(0, 2 * math.pi, M, endpoint=False)
        self.eye = np.stack([np.cos(self.yaw) * 0.5, np.sin(self.yaw) * 0.5, np.full(M, 0.4)], 1)
        self.R = np.stack([r1_loc_lite.look_w2c(a) for a in self.yaw])
        self.points = rng.uniform([-6, -6, 0], [6, 6, 2.5], (800, 3))
        self.point_desc = rng.normal(size=(800, 64)).astype(np.float32)
        self.point_desc /= np.linalg.norm(self.point_desc, axis=1, keepdims=True)
        self.count = np.zeros(M, int)
        self.xyz = np.full((M, L, 3), np.nan, np.float32)
        self.desc = np.zeros((M, L, 64), np.float16)
        for j in range(M):
            Xc = (self.points - self.eye[j]) @ self.R[j].T
            seen = np.nonzero(Xc[:, 2] > 0.5)[0][:L]
            self.count[j] = n = len(seen)
            self.xyz[j, :n] = self.points[seen]
            d = self.point_desc[seen] + rng.normal(scale=0.05, size=(n, 64))
            self.desc[j, :n] = (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float16)

    def __len__(self):
        return len(self.eye)

    def view(self, j):
        n = int(self.count[j])
        ok = np.isfinite(self.xyz[j, :n, 0])
        return self.xyz[j, :n][ok].astype(np.float64), self.desc[j, :n][ok].astype(np.float32)


@needs_cv2
def test_localize_lite_with_either_pnp():
    import r1_loc_lite

    db = TinyDB()
    rng = np.random.default_rng(4)
    solved = 0
    for j in range(len(db)):
        Xc = (db.points - db.eye[j]) @ db.R[j].T
        front = Xc[:, 2] > 0.3
        uv = (Xc[front] / Xc[front, 2:3]) @ K.T[:, :2]
        inside = (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H)
        kq = (uv[inside] + rng.normal(scale=0.5, size=(inside.sum(), 2))).astype(np.float32)
        dq = db.point_desc[np.nonzero(front)[0][inside]] + rng.normal(scale=0.03, size=(inside.sum(), 64))
        dq = (dq / np.linalg.norm(dq, axis=1, keepdims=True)).astype(np.float32)
        prior = (db.eye[j, 0] + 0.1, db.eye[j, 1] - 0.1, db.yaw[j] + 0.05)
        old = r1_loc_lite.localize_lite(kq, dq, K, db.size, db, prior, iters=300)
        same = go2_pnp.localize_lite(kq, dq, K, db.size, db, prior, iters=300, pnp="r1")
        assert (old["ok"], old["inliers"], old["matches"]) == (same["ok"], same["inliers"], same["matches"])
        new = go2_pnp.localize_lite(kq, dq, K, db.size, db, prior, iters=300)
        assert new["ok"] == old["ok"] and new["matches"] == old["matches"]
        if new["ok"]:
            solved += 1
            assert np.linalg.norm(new["eye"] - db.eye[j]) < 0.05
            assert new["inliers"] >= 0.9 * old["inliers"]
    assert solved >= len(db) // 2
