# Vendored unchanged from the Navigation repo (qinliu), scripts/loc/loc_lite.py at commit 9215c6a60a3de371671d22e2a07bb26fb843fc59,
# so that the SuperNav R1 on-board localizer does not need that repo on the robot. Do not edit here; update by
# copying again (and re-run tests/test_r1_xfeat_localizer.py).
"""Localization for a robot that roughly knows where it is, without the heavy models: numpy + OpenCV only.

The full pipeline (loc_core.localize) asks a vision transformer which database pictures look alike and a
second transformer (LightGlue) to match against ten of them: 0.2 s on a desktop GPU, out of reach for the
6 TOPS NPU of a robot's own board. A walking robot does not need either question answered from scratch:
    which pictures    the navigator believes a pose (x, y, heading); the database pictures were rendered at known
                      poses, so the few taken nearest to that pose, looking the same way, are the candidates
    which keypoints   descriptors are compared directly (mutual nearest neighbour + ratio test); then, with the
                      pose that gives, every 3D point of the candidates is projected into the picture and matched
                      again only against the keypoints within a few pixels of where it must be ("guided")
    pose              PnP + RANSAC as before
What is left for a neural network is the keypoint extractor alone (one convolutional network per picture).
It cannot find the robot from nothing: no belief, or a belief that is far off, needs the full pipeline (or a
wider search here: more candidates).

Arrays are numpy; `db` is a LiteDatabase (the same db.npz as the full pipeline uses).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np


class LiteDatabase:
    """db.npz in memory as numpy: poses, keypoints, descriptors (kept float16, cast per candidate), 3D points"""

    def __init__(self, path):
        z = np.load(Path(path) / "db.npz")
        self.size = tuple(int(v) for v in z["size"])
        self.K, self.eye, self.R, self.yaw, self.count = z["K"], z["eye"], z["R"], z["yaw"], z["count"]
        self.kpts, self.desc, self.xyz = z["kpts"], z["desc"], z["xyz"]

    def __len__(self):
        return len(self.eye)

    def view(self, j):
        """3D points of picture j that have a depth, and their descriptors (float32)"""
        n = int(self.count[j])
        P = self.xyz[j, :n]
        ok = np.isfinite(P).all(1)
        return P[ok].astype(np.float64), self.desc[j, :n][ok].astype(np.float32)


_sift = {}


def extract_sift(rgb, n=1024):
    """keypoints (m,2) and RootSIFT descriptors (m,128, unit length) with OpenCV alone: no network at all"""
    if n not in _sift:
        _sift[n] = cv2.SIFT_create(nfeatures=n, contrastThreshold=0.02)
    kp, d = _sift[n].detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
    if d is None or not len(kp):
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    d = np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-9))
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return np.array([k.pt for k in kp], np.float32)[:n], d[:n].astype(np.float32)


def keypoints_from_maps(heat, desc, n=1024, window=5):
    """What is left to do after the keypoint network (DISK's U-Net) has run, in numpy: its two outputs for one
    picture, heat (H,W) detection scores and desc (D,H,W) dense descriptors, -> keypoints (m,2) x y and unit
    descriptors (m,D). The same rule as kornia's DISK: local maxima of a window, score above 0, the n best."""
    peak = (cv2.dilate(heat, np.ones((window, window), np.uint8)) == heat) & (heat > 0)
    y, x = np.nonzero(peak)
    if len(y) > n:
        top = np.argpartition(-heat[y, x], n - 1)[:n]
        y, x = y[top], x[top]
    d = desc[:, y, x].T.astype(np.float32)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return np.stack([x, y], 1).astype(np.float32), d


def look_w2c(yaw, pitch=0.0, roll=0.0):
    """OpenCV world->camera rotation of a camera looking along yaw (rad, from +x), pitched (+ up), rolled"""
    f = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    if roll:
        c, s = math.cos(roll), math.sin(roll)
        r, d = c * r + s * d, -s * r + c * d
    return np.stack([r, d, f])


def nearest_views(db, xy, yaw, k, yaw_m=0.02):
    """the k database pictures taken nearest to a pose: metres apart + yaw_m metres per degree of heading apart"""
    d = np.linalg.norm(db.eye[:, :2] - np.asarray(xy, float)[None], axis=1)
    a = np.abs((db.yaw - yaw + math.pi) % (2 * math.pi) - math.pi)
    s = d + yaw_m * np.degrees(a)
    k = min(k, len(s))
    top = np.argpartition(s, k - 1)[:k]
    return top[np.argsort(s[top])]


def vote_views(dq, db, xy, radius, top=5, sample=400, ratio=0.95, place_radius=3.0):
    """Lost the thread: which database pictures within `radius` of where the robot may be, looking any way, does
    this picture fit? Every candidate is scored by its mutual-nearest-neighbour matches with a sample of the
    picture's keypoints; the best one and the best of its neighbourhood are returned (strongest first). Costs a
    matrix product per candidate: a second or so for a few hundred pictures, for when the cheap way has failed."""
    cand = np.nonzero(np.linalg.norm(db.eye[:, :2] - np.asarray(xy, float)[None], axis=1) <= radius)[0]
    if not len(cand) or len(dq) < 8:
        return cand[:0]
    q = dq[np.linspace(0, len(dq) - 1, min(sample, len(dq))).astype(int)]
    score = np.zeros(len(cand), int)
    for i, j in enumerate(cand):
        n = int(db.count[j])
        if n >= 8:
            score[i] = len(mutual_nn(q, db.desc[j, :n].astype(np.float32), ratio)[0])
    order = cand[np.argsort(-score)]
    near = np.linalg.norm(db.eye[order, :2] - db.eye[order[0], :2], axis=1) <= place_radius
    return order[near][:top]


def _best_two(S):
    """per row: index of the best column, its value, the second best value"""
    i = S.argmax(1)
    rows = np.arange(len(S))
    best = S[rows, i]
    S[rows, i] = -np.inf
    second = S.max(1)
    S[rows, i] = best
    return i, best, second


def mutual_nn(dq, dd, ratio=0.95):
    """descriptor matches query -> database view: mutual nearest neighbours that pass the ratio test
    (unit descriptors: squared distance = 2 - 2 * similarity)"""
    if len(dq) < 2 or len(dd) < 2:
        return np.zeros(0, int), np.zeros(0, int)
    S = dq @ dd.T
    j, best, second = _best_two(S)
    keep = (S.argmax(0)[j] == np.arange(len(dq))) & ((1 - best) < ratio * ratio * (1 - second))
    return np.nonzero(keep)[0], j[keep]


def guided(kq, dq, P, dd, R, eye, K, size, radius, ratio=1.0, min_sim=0.0):
    """matches database 3D points -> query keypoints, for a camera known to be near (R, eye): each point may
    only match keypoints within `radius` pixels of where that pose puts it. -> (query index, point index)"""
    Xc = (P - eye) @ R.T
    front = Xc[:, 2] > 0.1
    uv = np.full((len(P), 2), -1e6)
    uv[front] = (Xc[front] / Xc[front, 2:3]) @ K.T[:, :2]
    inside = front & (uv[:, 0] > -radius) & (uv[:, 0] < size[0] + radius) & (uv[:, 1] > -radius) & (uv[:, 1] < size[1] + radius)
    idx = np.nonzero(inside)[0]
    if len(idx) < 2 or len(kq) < 2:
        return np.zeros(0, int), np.zeros(0, int)
    u = uv[idx].astype(np.float32)
    D2 = (u[:, None, 0] - kq[None, :, 0]) ** 2 + (u[:, None, 1] - kq[None, :, 1]) ** 2
    S = dd[idx] @ dq.T
    S[D2 > radius * radius] = -np.inf
    j, best, second = _best_two(S)
    col_best = S.argmax(0)                                       # mutual inside the windows
    keep = (best > min_sim) & (col_best[j] == np.arange(len(idx)))
    if ratio < 1.0:
        keep &= (1 - best) < ratio * ratio * (1 - np.maximum(second, -1.0))
    return j[keep], idx[keep]


def pnp(p2, p3, K, w, reproj=4.0, iters=1000, frame=None):
    """PnP + RANSAC, then the pose refitted on the inliers. frame = (R0, e0), a camera pose near the answer (a
    database picture's): the points are handed to the solver in that camera's coordinates, so what it solves is
    a small motion. Two things OpenCV's EPnP gets wrong in a corridor (selftest_lite.py, a camera looking along
    -y, 780 matches of which 720 are right): in map coordinates its RANSAC ends with 20 inliers; and from the
    nearby frame it finds the 720, then its own refit on all of them lands metres away. So the refit is done
    here: Levenberg-Marquardt on the inliers, started from RANSAC's pose and from "no motion at all", and the
    result that explains more of the matches is kept. `inliers` counts all matches the final pose explains."""
    if len(p2) < 8:
        return None
    R0, e0 = (np.eye(3), np.zeros(3)) if frame is None else (np.asarray(frame[0], float), np.asarray(frame[1], float))
    p3 = (p3 - e0) @ R0.T
    tol = reproj * w / 960
    good, rvec, tvec, inl = cv2.solvePnPRansac(p3, p2, K, None, reprojectionError=tol, iterationsCount=iters, confidence=0.9999,
                                               flags=cv2.SOLVEPNP_EPNP)
    if not good or inl is None or len(inl) < 8:
        return None
    inl = inl[:, 0]
    starts = [(rvec, tvec)] + ([(np.zeros((3, 1)), np.zeros((3, 1)))] if frame is not None else [])
    best = None
    for r0, t0 in starts:
        ok, r, t = cv2.solvePnP(p3[inl], p2[inl], K, None, r0.copy(), t0.copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or not np.all(np.isfinite(r)) or not np.all(np.isfinite(t)):
            continue
        Rc = cv2.Rodrigues(r)[0]
        Xc = p3 @ Rc.T + t[:, 0]
        z = np.maximum(Xc[:, 2:3], 1e-9)
        err = np.linalg.norm((Xc / z) @ K.T[:, :2] - p2, axis=1)
        n = int(((err < tol) & (Xc[:, 2] > 0)).sum())
        if best is None or n > best[0]:
            best = (n, Rc, t[:, 0])
    if best is None or best[0] < 8:
        return None
    n, Rc, t = best
    return dict(R=Rc @ R0, eye=e0 - R0.T @ (Rc.T @ t), inliers=n)


def localize_lite(kq, dq, K, size, db: LiteDatabase, prior, k=3, first="mnn", ratio=0.95, radius=120.0, refine=12.0, reproj=4.0,
                  iters=1000, min_matches=12, views=None):
    """Camera pose from the keypoints (n,2 pixels) and unit descriptors (n,D) of one undistorted picture.

    prior    (x, y, heading rad[, pitch rad]) the camera is believed to have: picks the k database pictures
    first    'mnn': plain descriptor matching against each; 'guided': only within `radius` px of where the
             prior puts each 3D point (needs the prior's heading to be right within a few degrees)
    refine   px: with the pose of the first pass, match again inside this radius and solve again (0: off)
    -> dict(ok, R world->camera, eye, inliers, views, matches, ms=dict(match, pnp))"""
    kq, dq, K = np.asarray(kq, np.float32), np.asarray(dq, np.float32), np.asarray(K, float)
    x, y, yaw = prior[:3]
    pitch = prior[3] if len(prior) > 3 else 0.0
    views = nearest_views(db, (x, y), yaw, k) if views is None else views
    data = [db.view(j) for j in views]
    res = dict(ok=False, inliers=0, views=[int(j) for j in views], matches=0, second_inliers=0, ambiguous=False)
    ms = dict(match=0.0, pnp=0.0)
    t0 = time.perf_counter()
    q, p3 = [], []
    if first == "guided":
        R0, eye0 = look_w2c(yaw, pitch), np.array([x, y, db.eye[views[0], 2]])
    for P, dd in data:
        iq, ip = guided(kq, dq, P, dd, R0, eye0, K, size, radius, ratio) if first == "guided" else mutual_nn(dq, dd, ratio)
        q.append(iq)
        p3.append(P[ip])
    q, p3 = np.concatenate(q), np.concatenate(p3)
    ms["match"] += time.perf_counter() - t0
    res["matches"] = int(len(q))
    if len(q) < min_matches:
        res["ms"] = {a: round(b * 1000, 2) for a, b in ms.items()}
        return res
    t0 = time.perf_counter()
    frame = (db.R[views[0]], db.eye[views[0]])                         # solve as a motion from the first candidate picture
    sol = pnp(kq[q].astype(np.float64), p3, K, size[0], reproj, iters, frame)
    ms["pnp"] += time.perf_counter() - t0
    if sol is not None and refine > 0:
        t0 = time.perf_counter()
        q, p3 = [], []
        for P, dd in data:
            iq, ip = guided(kq, dq, P, dd, sol["R"], sol["eye"], K, size, refine)
            q.append(iq)
            p3.append(P[ip])
        q, p3 = np.concatenate(q), np.concatenate(p3)
        ms["match"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        sol2 = pnp(kq[q].astype(np.float64), p3, K, size[0], reproj, iters, frame) if len(q) >= min_matches else None
        ms["pnp"] += time.perf_counter() - t0
        if sol2 is not None and sol2["inliers"] >= sol["inliers"]:
            sol = sol2
    res["ms"] = {a: round(b * 1000, 2) for a, b in ms.items()}
    if sol is not None:
        res.update(sol, ok=True)
    return res
