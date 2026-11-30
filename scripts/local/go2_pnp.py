"""PnP for the Go2 visual localizer: the drop-in replacement of r1_loc_lite.pnp (same arguments, same answer dict)
with a faster RANSAC. r1_loc_lite.pnp stays as it is (the R1's code) and is still used with pnp="r1".

What r1_loc_lite.pnp does, and what is kept: the points are solved in the coordinates of a nearby database camera
(`frame`), so the answer is a small motion; the final pose is a Levenberg-Marquardt refit on the inliers, started
from RANSAC's pose and from "no motion at all", keeping the one that explains more matches (in a corridor
OpenCV's own refit can land metres away); `inliers` counts all matches the final pose explains within
`reproj * w / 960` px.

What changes (measured on data/go2/site_1027/visual_bench, docs/GO2_VISUAL_LOC.zh-CN.md "PnP"):
- the hypotheses are P3P (3 points, up to 4 poses each) instead of EPnP on 5 points: with inlier ratio e a sample
  is clean with probability e^3 instead of e^5. Solved in batches with numpy (Grunert, p3p_grunert; the same poses
  as cv2.solveP3P, which solver="ap3p" / "p3p" call one sample at a time, several times slower from Python);
- hypotheses are scored in batches with numpy, at `ransac_mul` times the final tolerance (a 3-point pose is
  noisier than the final one; at 2x the ratio of the bench's matches roughly doubles);
- every new best hypothesis gets local optimisation (LO-RANSAC: LM on its inliers, recount), and the number of
  samples adapts to the best ratio found so far (confidence `conf`, at least `min_iters`, at most `iters`);
- the final refit is iterated (`lo_rounds`): inliers at the final tolerance -> LM -> recount, while the count grows;
- the random generator is seeded: the same matches give the same pose;
- localize_lite / GpuViews.localize: the second solve (after the guided re-matching) starts from the first one's
  pose, and the first needs FIRST_MIN inliers before the guided re-matching builds on it.
numpy + cv2 (solvePnP ITERATIVE and Rodrigues only, any 4.x), Python 3.8."""

from __future__ import annotations

import math

import numpy as np

SOLVERS = {"ap3p": "SOLVEPNP_AP3P", "p3p": "SOLVEPNP_P3P"}      # cv2.solveP3P, one sample per call; "grunert": numpy


def _inliers(R, t, p3, p2, K, tol, dtype=np.float64):
    """R (H,3,3), t (H,3) world->camera; p3 (N,3), p2 (N,2) -> (H,N) bool: in front of the camera and projected
    within tol px. Hypotheses are scored in float32 (several times faster, only the last digit of the error moves)."""
    KR = (K @ R).astype(dtype)
    Kt = (t @ K.T).astype(dtype)
    A = KR @ p3.T.astype(dtype) + Kt[:, :, None]                    # (H,3,N): K (R X + t)
    z = A[:, 2]
    front = z > 1e-9
    zi = 1.0 / np.where(front, z, 1.0)
    du = A[:, 0] * zi - p2[:, 0].astype(dtype)
    dv = A[:, 1] * zi - p2[:, 1].astype(dtype)
    return (du * du + dv * dv < tol * tol) & front


def rodrigues(rv):
    """rotation vectors (H,3) -> matrices (H,3,3) (cv2.Rodrigues, batched)"""
    th = np.linalg.norm(rv, axis=1)
    k = rv / np.where(th > 1e-12, th, 1.0)[:, None]
    Kx = np.zeros((len(rv), 3, 3))
    Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    Kx[:, 1, 0], Kx[:, 2, 0], Kx[:, 2, 1] = k[:, 2], -k[:, 1], k[:, 0]
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    return np.eye(3)[None] + s * Kx + (1 - c) * (Kx @ Kx)


def _count(rvec, tvec, p3, p2, K, tol):
    import cv2

    R = cv2.Rodrigues(rvec)[0]
    return _inliers(R[None], np.asarray(tvec, float).reshape(1, 3), p3, p2, K, tol)[0]


def _lm(p3, p2, K, mask, r0, t0):
    """Levenberg-Marquardt (cv2 SOLVEPNP_ITERATIVE) on the masked matches from (r0, t0) -> (rvec, tvec) or None"""
    import cv2

    if int(mask.sum()) < 6:
        return None
    ok, r, t = cv2.solvePnP(p3[mask], p2[mask], K, None, np.array(r0, float).reshape(3, 1).copy(),
                            np.array(t0, float).reshape(3, 1).copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or not np.all(np.isfinite(r)) or not np.all(np.isfinite(t)):
        return None
    return r, t


def _refine(p3, p2, K, tol, mask, r0, t0, rounds):
    """inliers -> LM -> inliers at tol, repeated while the count grows -> (count, rvec, tvec, mask) or None"""
    best = None
    for _ in range(max(1, rounds)):
        sol = _lm(p3, p2, K, mask, r0, t0)
        if sol is None:
            break
        r0, t0 = sol
        m = _count(r0, t0, p3, p2, K, tol)
        n = int(m.sum())
        if best is not None and n <= best[0]:
            break
        best = (n, r0, t0, m)
        mask = m
    return best


def needed_samples(ratio, conf, size=3):
    """RANSAC samples for confidence `conf` when a fraction `ratio` of the matches are right"""
    p = max(min(ratio, 1.0), 0.0) ** size
    if p <= 0.0:
        return math.inf
    if p >= 1.0:
        return 1
    return math.log(max(1.0 - conf, 1e-12)) / math.log(1.0 - p)


def _triad(X):
    """(H,3,3) triangles -> (H,3,3) orthonormal frames (columns: along side 1-2, in plane, normal)"""
    e1 = X[:, 1] - X[:, 0]
    e1 = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
    e3 = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
    e3 = e3 / np.linalg.norm(e3, axis=1, keepdims=True)
    return np.stack([e1, np.cross(e3, e1), e3], 2)


def p3p_grunert(P, J):
    """Grunert's P3P (Haralick et al. 1994, "Review and analysis of solutions of the three point perspective pose
    estimation problem"), batched: P (M,3,3) world points, J (M,3,3) their unit bearing vectors in the camera ->
    up to 4 poses per sample: R (H,3,3), t (H,3) world->camera, sample index (H,). The quartic in v = s3/s1 is
    solved as the eigenvalues of its companion matrices; degenerate samples give no pose."""
    P1, P2, P3 = P[:, 0], P[:, 1], P[:, 2]
    j1, j2, j3 = J[:, 0], J[:, 1], J[:, 2]
    a2, b2, c2 = ((P2 - P3) ** 2).sum(1), ((P1 - P3) ** 2).sum(1), ((P1 - P2) ** 2).sum(1)  # squared sides
    ca, cb, cg = (j2 * j3).sum(1), (j1 * j3).sum(1), (j1 * j2).sum(1)                        # cosines of the rays
    ok = (b2 > 1e-12)
    b2s = np.where(ok, b2, 1.0)
    amc, apc = (a2 - c2) / b2s, (a2 + c2) / b2s
    A4 = (amc - 1) ** 2 - 4 * c2 / b2s * ca ** 2
    A3 = 4 * (amc * (1 - amc) * cb - (1 - apc) * ca * cg + 2 * c2 / b2s * ca ** 2 * cb)
    A2 = 2 * (amc ** 2 - 1 + 2 * amc ** 2 * cb ** 2 + 2 * (b2 - c2) / b2s * ca ** 2 - 4 * apc * ca * cb * cg
              + 2 * (b2 - a2) / b2s * cg ** 2)
    A1 = 4 * (-amc * (1 + amc) * cb + 2 * a2 / b2s * cg ** 2 * cb - (1 - apc) * ca * cg)
    A0 = (1 + amc) ** 2 - 4 * a2 / b2s * cg ** 2
    ok &= np.abs(A4) > 1e-12
    A4s = np.where(ok, A4, 1.0)
    M = len(P)
    C = np.zeros((M, 4, 4))
    C[:, 0, :] = -np.stack([A3, A2, A1, A0], 1) / A4s[:, None]
    C[:, 1, 0] = C[:, 2, 1] = C[:, 3, 2] = 1.0
    C[~ok] = 0
    r = np.linalg.eigvals(C)                                   # (M,4)
    v = r.real
    real = np.abs(r.imag) <= 1e-6 * np.maximum(1.0, np.abs(v))
    real &= ok[:, None] & (v > 0)
    m, k = np.nonzero(real)
    v = v[m, k]
    ca, cb, cg, b2, amc = ca[m], cb[m], cg[m], b2[m], amc[m]
    den = 2 * (cg - v * ca)
    good = np.abs(den) > 1e-12
    u = ((-1 + amc) * v ** 2 - 2 * amc * cb * v + 1 + amc) / np.where(good, den, 1.0)
    q = 1 + v ** 2 - 2 * v * cb
    good &= (q > 1e-12) & (u > 0)
    s1 = np.sqrt(b2 / np.where(q > 1e-12, q, 1.0))
    m, s1, u, v = m[good], s1[good], u[good], v[good]
    Cc = np.stack([s1[:, None] * J[m, 0], (u * s1)[:, None] * J[m, 1], (v * s1)[:, None] * J[m, 2]], 1)  # in the camera
    Pw = P[m]
    Tc, Tw = _triad(Cc), _triad(Pw)                             # the same triangle: R maps one frame to the other
    R = Tc @ np.transpose(Tw, (0, 2, 1))
    t = Cc[:, 0] - np.einsum("hij,hj->hi", R, Pw[:, 0])
    fin = np.isfinite(R).all((1, 2)) & np.isfinite(t).all(1)
    return R[fin], t[fin], m[fin]


def ransac_p3p(p2, p3, K, tol, iters=500, conf=0.999, min_iters=50, ransac_mul=2.0, batch=64, lo_rounds=3,
               solver="grunert", seed=0, min_inliers=8, guess=None, preempt=128, preempt_top=4):
    """P3P LO-RANSAC in the given coordinates -> dict(rvec, tvec, mask (inliers at ransac_mul * tol), samples) or None.
    guess: (rvec, tvec), a pose believed close (tracking): the first hypothesis, with local optimisation;
    iters then caps the samples drawn after it.
    preempt: each batch's hypotheses are first scored on this many fixed random matches, and only the preempt_top
    best of them on all (0: all on all)"""
    import cv2

    n = len(p2)
    if n < max(min_inliers, 4):
        return None
    if solver != "grunert" and solver not in SOLVERS:
        raise ValueError(f"unknown P3P solver {solver!r}")
    flag = getattr(cv2, SOLVERS[solver]) if solver in SOLVERS else None
    p2 = np.ascontiguousarray(p2, np.float64)
    p3 = np.ascontiguousarray(p3, np.float64)
    # one keypoint matched in several database pictures appears several times: never two of them in a sample
    _, qid = np.unique(p2, axis=0, return_inverse=True)
    qid = np.asarray(qid).reshape(-1)
    J = np.concatenate([p2, np.ones((n, 1))], 1) @ np.linalg.inv(K).T   # bearing vectors
    J /= np.linalg.norm(J, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    htol = ransac_mul * tol
    sub = np.sort(rng.choice(n, preempt, replace=False)) if 0 < preempt < n else None
    best_n, best = 0, None
    limit, done = iters, 0

    def take(mask, rvec, tvec, n0):
        """local optimisation: LM on the hypothesis' inliers, recounted at the same tolerance"""
        lo = _refine(p3, p2, K, htol, mask, rvec, tvec, lo_rounds)
        if lo is not None and lo[0] >= n0:
            _, rvec, tvec, mask = lo
        return int(mask.sum()), dict(rvec=rvec, tvec=tvec, mask=mask)

    if guess is not None:
        rvec, tvec = np.asarray(guess[0], float).reshape(3, 1), np.asarray(guess[1], float).reshape(3, 1)
        mask = _count(rvec, tvec, p3, p2, K, htol)
        best_n, best = take(mask, rvec, tvec, int(mask.sum()))
        limit = int(min(iters, max(min_iters, math.ceil(needed_samples(best_n / n, conf)))))
    while done < limit:
        m = min(batch, limit - done)
        idx = rng.integers(0, n, size=(m * 2, 3))                  # some are dropped as degenerate
        ok = (qid[idx[:, 0]] != qid[idx[:, 1]]) & (qid[idx[:, 0]] != qid[idx[:, 2]]) & (qid[idx[:, 1]] != qid[idx[:, 2]])
        idx = idx[ok][:m]
        done += m
        if flag is None:
            with np.errstate(all="ignore"):
                Rs, tv, _ = p3p_grunert(p3[idx], J[idx])
            if not len(Rs):
                continue
        else:
            rvs, tvs = [], []
            for s in idx:
                try:
                    k, r_, t_ = cv2.solveP3P(p3[s], p2[s], K, None, flags=flag)
                except cv2.error:
                    continue
                if k:
                    rvs.extend(r_)
                    tvs.extend(t_)
            if not rvs:
                continue
            rv, tv = np.array(rvs, float).reshape(-1, 3), np.array(tvs, float).reshape(-1, 3)
            fin = np.isfinite(rv).all(1) & np.isfinite(tv).all(1)
            if not fin.any():
                continue
            rv, tv = rv[fin], tv[fin]
            Rs = rodrigues(rv)
        if sub is not None and len(Rs) > preempt_top:
            top = np.argsort(-_inliers(Rs, tv, p3[sub], p2[sub], K, htol, np.float32).sum(1), kind="stable")[:preempt_top]
            Rs, tv = Rs[top], tv[top]
        inl = _inliers(Rs, tv, p3, p2, K, htol, np.float32)
        cnt = inl.sum(1)
        h = int(np.argmax(cnt))
        if cnt[h] <= best_n or cnt[h] < 4:
            continue
        n_lo, hyp = take(inl[h], cv2.Rodrigues(Rs[h])[0], tv[h].reshape(3, 1), int(cnt[h]))
        if n_lo <= best_n:
            continue
        best_n, best = n_lo, hyp
        limit = int(min(iters, max(min_iters, math.ceil(needed_samples(best_n / n, conf)))))
    if best is None or best_n < min_inliers:
        return None
    best["samples"] = done
    return best


def pnp(p2, p3, K, w, reproj=4.0, iters=500, frame=None, conf=0.999, min_iters=50, ransac_mul=2.0, lo_rounds=3,
        solver="grunert", seed=0, min_inliers=8, guess=None, guess_iters=None, preempt=128, preempt_top=4, batch=64):
    """r1_loc_lite.pnp with a P3P LO-RANSAC (module docstring). Same arguments, plus:
    conf        RANSAC confidence for the adaptive number of samples (r1_loc_lite: 0.9999, fixed `iters` in practice)
    iters       at most this many samples; min_iters at least this many
    ransac_mul  hypotheses are scored at ransac_mul * reproj * w / 960 px; the answer at reproj * w / 960
    lo_rounds   LM -> recount rounds of each refit
    solver      "ap3p" or "p3p" (OpenCV's minimal solvers)
    seed        of the sampling: the same matches give the same answer
    preempt     hypotheses are first scored on this many matches, the preempt_top best of each batch on all
    guess       dict(R world->camera, eye) believed close (e.g. the first pass's answer before the guided
                re-matching): tried first, with local optimisation; guess_iters (None: iters) then caps the samples
    -> dict(R world->camera, eye, inliers, samples) or None"""
    if len(p2) < 8:
        return None
    K = np.asarray(K, float)
    R0, e0 = (np.eye(3), np.zeros(3)) if frame is None else (np.asarray(frame[0], float), np.asarray(frame[1], float))
    p3 = (np.asarray(p3, float) - e0) @ R0.T
    p2 = np.asarray(p2, float)
    tol = reproj * w / 960
    g = None
    if guess is not None:                                   # world -> frame coordinates: X_f = R0 (X - e0)
        import cv2

        Rg = np.asarray(guess["R"], float) @ R0.T
        g = (cv2.Rodrigues(Rg)[0], -Rg @ (R0 @ (np.asarray(guess["eye"], float) - e0)))
        iters = iters if guess_iters is None else guess_iters
    hyp = ransac_p3p(p2, p3, K, tol, iters=iters, conf=conf, min_iters=min(min_iters, iters), ransac_mul=ransac_mul,
                     lo_rounds=lo_rounds, solver=solver, seed=seed, min_inliers=min_inliers, guess=g,
                     preempt=preempt, preempt_top=preempt_top, batch=batch)
    if hyp is None:
        return None
    inl = hyp["mask"]
    starts = [(hyp["rvec"], hyp["tvec"])] + ([(np.zeros((3, 1)), np.zeros((3, 1)))] if frame is not None else [])
    best = None
    for r0, t0 in starts:
        sol = _refine(p3, p2, K, tol, inl, r0, t0, lo_rounds)
        if sol is not None and (best is None or sol[0] > best[0]):
            best = sol
    if best is None or best[0] < min_inliers:
        return None
    import cv2

    n, r, t, _ = best
    Rc = cv2.Rodrigues(r)[0]
    t = np.asarray(t, float).reshape(3)
    return dict(R=Rc @ R0, eye=e0 - R0.T @ (Rc.T @ t), inliers=n, samples=int(hyp["samples"]))


# The first solve (descriptor matches only) must explain this many matches before the guided re-matching builds on
# it (r1_loc_lite: 8, the answer's own minimum). The P3P LO-RANSAC searches harder than OpenCV's EPnP RANSAC and
# finds 8-12 chance inliers among the first matches of the bench pictures that do not localize (f1, f4; 30 seeds),
# where the old one mostly found fewer than 8; the guided re-matching then gathers ~25-45 around that pose. The
# pictures that localize have 14-100 (f7, the weakest: median 14). Measured: docs/GO2_VISUAL_LOC.zh-CN.md "PnP".
FIRST_MIN = 13


def first_opts(impl, opts, first_min=FIRST_MIN):
    """pnp options of the first solve: min_inliers raised to first_min (go2 only)"""
    if impl != "go2" or not first_min:
        return opts
    return dict(opts, min_inliers=max(int(opts.get("min_inliers", 8)), int(first_min)))


def solve(p2, p3, K, w, reproj=4.0, iters=500, frame=None, impl="go2", guess=None, **kw):
    """impl "go2": pnp above (kw: its options); "r1": r1_loc_lite.pnp (OpenCV EPnP RANSAC, the old path; guess
    and kw are ignored)"""
    if impl == "r1":
        from r1_loc_lite import pnp as r1_pnp

        return r1_pnp(p2, p3, K, w, reproj, iters, frame)
    if impl != "go2":
        raise ValueError(f"unknown PnP {impl!r}")
    return pnp(p2, p3, K, w, reproj, iters, frame, guess=guess, **kw)


def localize_lite(kq, dq, K, size, db, prior, k=3, first="mnn", ratio=0.95, radius=120.0, refine=12.0, reproj=4.0,
                  iters=1000, min_matches=12, views=None, pnp="go2", pnp_opts=None, pnp_guess=True, first_min=FIRST_MIN):
    """r1_loc_lite.localize_lite (CPU matching, same arguments and answer) with the PnP chosen here:
    pnp "go2" (this module) or "r1" (r1_loc_lite.pnp: then the answer is localize_lite's, bit for bit);
    pnp_opts options of go2_pnp.pnp; pnp_guess: the second solve (after the guided re-matching) starts from the
    first one's pose; first_min: "go2" only, the first solve needs this many inliers to go on (first_opts).
    GpuViews.localize is the same on the GPU."""
    import time

    from r1_loc_lite import guided, look_w2c, mutual_nn, nearest_views

    opts = dict(pnp_opts or {})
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
    frame = (db.R[views[0]], db.eye[views[0]])
    sol = solve(kq[q].astype(np.float64), p3, K, size[0], reproj, iters, frame, pnp, **first_opts(pnp, opts, first_min))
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
        sol2 = (solve(kq[q].astype(np.float64), p3, K, size[0], reproj, iters, frame, pnp,
                      guess=sol if pnp_guess else None, **opts) if len(q) >= min_matches else None)
        ms["pnp"] += time.perf_counter() - t0
        if sol2 is not None and sol2["inliers"] >= sol["inliers"]:
            sol = sol2
    res["ms"] = {a: round(b * 1000, 2) for a, b in ms.items()}
    if sol is not None:
        res.update(sol, ok=True)
    return res
