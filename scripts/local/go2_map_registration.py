"""Offline: does registering the whole 3D L1 cloud against the prior point map localize the Go2 better than the 2D
slice ICP it uses now (multifloor_localize.ScanMatcher)? Evaluation only; navigation does not import this.

Real recordings with the robot walking at a mapped site do not exist yet (2026-11-27), so the walk is emulated:

    prior point map (the MID-360 scan of the site)  +  ray directions of real rt/utlidar/cloud_base frames
        ─► L1Emulator: per frame a z-buffer of the map seen from the L1 (1 degree bins), one return per real ray
        ─► 15 Hz frames along the scanner's own path (scan_trajectory.txt; robot facing the direction of travel),
           1 s of them stacked into the body frame with the drifting odometry (as CloudBuffer does on the robot)
        ─► the same Localizer with its gates (drift bound, IMU heading bound), once per matcher:
             "2d"   ScanMatcher on the 0.25-0.6 m slice (what runs now)
             "3d"   CloudMatcher (numpy point-to-plane, used on stairs now) on the whole levelled cloud
             "gicp" GicpMatcher (small_gicp, MIT; optional) on the whole levelled cloud

Odometry: the leg odometry's measured 19 % short distance (scale 0.81) and a heading bias. Optional clutter: a
fraction of the rays hit "people" (returns 1-4 m away inside a narrow sector) that the map does not have.

The emulated returns come from the same map the matchers use, so absolute accuracy is optimistic; what this does
measure is how far each matcher's basin reaches and how often a look-alike place wins (`probe`). Once a go2_record
recording of the robot walking at a mapped site exists, its frames and odometry can be fed to run() in place of the
emulated ones (not wired to the command line yet).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from go2_lidar import horizontal_slice, voxel_downsample  # noqa: E402
from multifloor_localize import CloudMatcher, Localizer, Match  # noqa: E402
from multifloor_nav import Pose, wrap  # noqa: E402

LIDAR_XYZ = (0.28945, 0.0, -0.046825)      # L1 in base_link (go2.urdf position; its rotation is wrong, not used)


def read_pcd(path):
    """x, y, z of a binary or ascii PCD (float fields)"""
    with open(path, "rb") as fh:
        head = {}
        while True:
            line = fh.readline().decode("ascii", "replace").strip()
            if not line or line.startswith("#"):
                continue
            key, *vals = line.split()
            head[key] = vals
            if key == "DATA":
                break
        n = int(head["POINTS"][0])
        kinds = {"F": "f", "U": "u", "I": "i"}
        dtype = np.dtype([(name, "<%s%s" % (kinds[t], s)) for name, s, t in zip(head["FIELDS"], head["SIZE"], head["TYPE"])])
        if head["DATA"][0] == "binary":
            a = np.frombuffer(fh.read(n * dtype.itemsize), dtype, n)
            return np.stack([a["x"], a["y"], a["z"]], 1).astype(float)
        a = np.loadtxt(fh, max_rows=n).reshape(n, -1)
        names = head["FIELDS"]
        return a[:, [names.index("x"), names.index("y"), names.index("z")]].astype(float)


# ============================================================================================ L1 emulation
def ray_directions(frames, sensor=LIDAR_XYZ):
    """unit vectors sensor -> point of real body-frame L1 frames (rt/utlidar/cloud_base, robot standing level)"""
    p = np.concatenate([np.asarray(f, float).reshape(-1, 3) for f in frames]) - sensor
    r = np.linalg.norm(p, axis=1)
    return p[r > 0.2] / r[r > 0.2, None]


def default_directions(n=1500, seed=0):
    """without real frames: the L1's dome (360 degrees around, -10 to 80 degrees up) tipped forward-down the way the
    Go2 mounts it, roughly. Only for tests and as a fallback."""
    g = np.random.default_rng(seed)
    az = g.uniform(-math.pi, math.pi, n)
    el = np.radians(g.uniform(-10, 80, n))
    v = np.column_stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    tilt = math.radians(-75)                # dome axis from up to forward-down
    c, s = math.cos(tilt), math.sin(tilt)
    return v @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T


class L1Emulator:
    """L1 returns from a point map: for a sensor pose, keep the nearest map point in every (azimuth, elevation) bin
    and answer each ray with the bin it falls into. Points come back in the levelled body frame (body level, so
    roll = pitch = 0; the base at body_height above the floor)."""

    def __init__(self, cloud, directions, bin_deg=1.0, max_range=15.0, noise=0.02, per_frame=1500, sensor=LIDAR_XYZ,
                 spacing=0.05, seed=0):
        """spacing: the map's point spacing (m)"""
        self.cloud = np.asarray(cloud, float).reshape(-1, 3)
        self.spacing = spacing
        self.tree = cKDTree(self.cloud[:, :2])
        self.dirs = np.asarray(directions, float).reshape(-1, 3)
        self.bin = math.radians(bin_deg)
        self.max_range, self.noise, self.per_frame = max_range, noise, per_frame
        self.sensor = np.asarray(sensor, float)
        self.rng = np.random.default_rng(seed)

    def frame(self, x, y, yaw, base_z, clutter=0.0, rng=None):
        """one frame at base pose (x, y, base_z, yaw), points in the levelled body frame"""
        rng = self.rng if rng is None else rng
        c, s = math.cos(yaw), math.sin(yaw)
        origin = np.array([x + c * self.sensor[0] - s * self.sensor[1], y + s * self.sensor[0] + c * self.sensor[1],
                           base_z + self.sensor[2]])
        near = self.cloud[self.tree.query_ball_point(origin[:2], self.max_range)]
        d = near - origin
        d = d @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]).T          # world -> levelled body axes
        r = np.linalg.norm(d, axis=1)
        keep = r > 0.15
        d, r = d[keep], r[keep]
        # close to the sensor a bin is smaller than the map's point spacing: splat close points over their footprint
        close = r < 3.0
        if close.any():
            k = np.linspace(-0.5, 0.5, 3) * self.spacing
            offs = np.stack(np.meshgrid(k, k, k), -1).reshape(-1, 3)
            extra = (d[close][:, None, :] + offs[None]).reshape(-1, 3)
            d = np.concatenate([d[~close], extra])
            r = np.linalg.norm(d, axis=1)
        az, el = np.arctan2(d[:, 1], d[:, 0]), np.arcsin(np.clip(d[:, 2] / r, -1, 1))
        n_az, n_el = int(math.ceil(2 * math.pi / self.bin)) + 1, int(math.ceil(math.pi / self.bin)) + 1
        ia = np.floor((az + math.pi) / self.bin).astype(np.int64)
        ie = np.floor((el + math.pi / 2) / self.bin).astype(np.int64)
        zbuf = np.full((n_az, n_el), np.inf)
        np.minimum.at(zbuf, (ia, ie), r)
        empty = ~np.isfinite(zbuf)
        zbuf[empty] = minimum_filter(zbuf, size=3, mode="wrap")[empty]       # one-bin gaps between map points
        rays = self.dirs[rng.choice(len(self.dirs), min(self.per_frame, len(self.dirs)), replace=False)]
        raz, rel = np.arctan2(rays[:, 1], rays[:, 0]), np.arcsin(np.clip(rays[:, 2], -1, 1))
        rng_ = zbuf[np.floor((raz + math.pi) / self.bin).astype(np.int64), np.floor((rel + math.pi / 2) / self.bin).astype(np.int64)]
        hit = np.isfinite(rng_) & (rng_ < self.max_range)
        rays, rng_ = rays[hit], rng_[hit] + rng.normal(0, self.noise, int(hit.sum()))
        if clutter > 0 and len(rays):
            # people: a narrow sector at a random bearing, returns 1-4 m out instead of the map
            centre = rng.uniform(-math.pi, math.pi)
            raz = np.arctan2(rays[:, 1], rays[:, 0])
            sector = np.abs(wrap(raz - centre)) < math.pi * clutter
            rng_ = np.where(sector, np.minimum(rng_, rng.uniform(1.0, 4.0)), rng_)
        return rays * rng_[:, None] + self.sensor


# ============================================================================================ 3D matcher (small_gicp)
class GicpMatcher:
    """small_gicp GICP of the levelled cloud against the prior map; same Match interface and refusals as
    multifloor_localize.CloudMatcher (inliers: fraction of points within `near` of the map). The 6-DoF result's
    roll and pitch are dropped: the IMU levels the cloud."""

    def __init__(self, cloud, *, voxel=0.1, max_correspondence=1.0, near=0.1, min_points=150, min_inliers=0.55,
                 max_rms=0.06, max_shift=1.0, max_turn=math.radians(20), threads=4, max_range=12.0):
        import small_gicp

        self.sg = small_gicp
        self.target, self.target_tree = small_gicp.preprocess_points(np.asarray(cloud, float), downsampling_resolution=voxel,
                                                                     num_threads=threads)
        self.check = cKDTree(self.target.points()[:, :3])
        self.voxel, self.max_correspondence, self.near = voxel, max_correspondence, near
        self.min_points, self.min_inliers, self.max_rms = min_points, min_inliers, max_rms
        self.max_shift, self.max_turn, self.threads, self.max_range = max_shift, max_turn, threads, max_range

    def match(self, points, guess: Pose) -> Match:
        pts = np.asarray(points, float).reshape(-1, 3)
        r = np.linalg.norm(pts[:, :2], axis=1)
        pts = pts[(r > 0.3) & (r < self.max_range)]
        if len(pts) < self.min_points:
            return Match(False, points=len(pts), why=f"点云太少（{len(pts)}）")
        src, _ = self.sg.preprocess_points(pts, downsampling_resolution=self.voxel, num_threads=self.threads)
        T0 = np.eye(4)
        c, s = math.cos(guess.yaw), math.sin(guess.yaw)
        T0[:2, :2] = [[c, -s], [s, c]]
        T0[:3, 3] = (guess.x, guess.y, guess.z)
        res = self.sg.align(self.target, src, self.target_tree, init_T_target_source=T0, registration_type="GICP",
                            max_correspondence_distance=self.max_correspondence, num_threads=self.threads)
        T = res.T_target_source
        x, y, z, yaw = float(T[0, 3]), float(T[1, 3]), float(T[2, 3]), math.atan2(T[1, 0], T[0, 0])
        c, s = math.cos(yaw), math.sin(yaw)
        placed = pts @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [x, y, z]
        dist, _ = self.check.query(placed, distance_upper_bound=self.near)
        keep = np.isfinite(dist)
        inliers = float(keep.mean())
        rms = float(np.sqrt(np.mean(dist[keep] ** 2))) if keep.any() else math.inf
        shift, turn = math.dist((x, y, z), (guess.x, guess.y, guess.z)), abs(wrap(yaw - guess.yaw))
        out = Match(False, x, y, yaw, shift, turn, rms, inliers, len(pts), z=z)
        if inliers < self.min_inliers:
            out.why = f"只有 {inliers:.0%} 的点落在地图上"
        elif rms > self.max_rms:
            out.why = f"残差 {rms:.2f} m 过大"
        elif shift > self.max_shift or turn > self.max_turn:
            out.why = f"修正量过大（{shift:.2f} m，{math.degrees(turn):.0f}°）"
        else:
            out.ok = True
        return out


# ============================================================================================ the walk
def walk_from_trajectory(traj, rate=15.0, smooth=1.0):
    """scan_trajectory.txt rows (index, t, x, y, z, qx, qy, qz, qw) or (t, x, y, ...) -> [t, x, y, yaw] at `rate`;
    yaw is the direction of travel (smoothed over +-`smooth` s), held while the scanner stands still"""
    traj = np.asarray(traj, float)
    t, xy = (traj[:, 1], traj[:, 2:4]) if traj.shape[1] >= 9 else (traj[:, 0], traj[:, 1:3])
    tt = np.arange(t[0], t[-1], 1.0 / rate)
    x, y = np.interp(tt, t, xy[:, 0]), np.interp(tt, t, xy[:, 1])
    k = max(1, int(smooth * rate))
    dx = np.r_[x[k:], np.full(k, x[-1])] - np.r_[np.full(k, x[0]), x[:-k]]
    dy = np.r_[y[k:], np.full(k, y[-1])] - np.r_[np.full(k, y[0]), y[:-k]]
    yaw = np.zeros(len(tt))
    last = math.atan2(dy[np.argmax(np.hypot(dx, dy) > 0.05)], dx[np.argmax(np.hypot(dx, dy) > 0.05)])
    for i in range(len(tt)):
        if math.hypot(dx[i], dy[i]) > 0.05:
            last = math.atan2(dy[i], dx[i])
        yaw[i] = last
    return np.column_stack([tt - tt[0], x, y, yaw])


def drifting_odometry(walk, scale=0.81, yaw_bias_deg_min=1.0, noise=0.01, seed=0):
    """odometry [x, y, yaw] from the true walk: body-frame steps shortened by `scale`, heading with a constant bias"""
    g = np.random.default_rng(seed)
    out = np.zeros((len(walk), 3))
    out[0] = (0.0, 0.0, walk[0, 3])
    bias = math.radians(yaw_bias_deg_min) / 60.0
    for i in range(1, len(walk)):
        dt = walk[i, 0] - walk[i - 1, 0]
        c, s = math.cos(walk[i - 1, 3]), math.sin(walk[i - 1, 3])
        dx, dy = walk[i, 1] - walk[i - 1, 1], walk[i, 2] - walk[i - 1, 2]
        fwd, left = c * dx + s * dy, -s * dx + c * dy
        fwd, left = fwd * scale * (1 + g.normal(0, noise)), left * scale * (1 + g.normal(0, noise))
        yaw = out[i - 1, 2]
        out[i, 0] = out[i - 1, 0] + math.cos(yaw) * fwd - math.sin(yaw) * left
        out[i, 1] = out[i - 1, 1] + math.sin(yaw) * fwd + math.cos(yaw) * left
        out[i, 2] = wrap(yaw + wrap(walk[i, 3] - walk[i - 1, 3]) + bias * dt)
    return out


def stack(frames, odo, i, window):
    """frames i-window+1..i (each in its own levelled body frame) into the body frame of frame i, using odometry"""
    xi, yi, ti = odo[i]
    ci, si = math.cos(ti), math.sin(ti)
    out = []
    for j in range(max(0, i - window + 1), i + 1):
        xj, yj, tj = odo[j]
        dx, dy = xj - xi, yj - yi
        rel = wrap(tj - ti)
        cr, sr = math.cos(rel), math.sin(rel)
        p = frames[j]
        q = np.column_stack([cr * p[:, 0] - sr * p[:, 1], sr * p[:, 0] + cr * p[:, 1], p[:, 2]])
        q[:, 0] += ci * dx + si * dy
        q[:, 1] += -si * dx + ci * dy
        out.append(q)
    return np.concatenate(out)


def run(building, walk, frames, matchers, *, odometry=None, floor="F1", body_height=0.32, every=0.5, window=15,
        probe=None, probe_offsets=(1.0, 2.0, 3.0), seed=0, log=None):
    """track the walk with one Localizer per matcher ("2d" -> ScanMatcher, any other name -> a 3D matcher object
    with .match(points, guess)). frames[i]: levelled body-frame points of walk sample i. probe: every n-th scan
    also start the bare matcher (no Localizer gates) from guesses `probe_offsets` metres off in a random direction
    and 10 degrees off, with no limit on how far it may move (its fit checks stay): does it come back, is it refused,
    or does it accept a wrong place?"""
    odo = drifting_odometry(walk, seed=seed) if odometry is None else odometry
    f = building.floors[floor]
    g = np.random.default_rng(seed + 1)
    out = {}
    for name, matcher in matchers.items():
        loc = Localizer(building, floor, start_xy=walk[0, 1:3], start_yaw=walk[0, 3])
        if name != "2d":
            loc.cloud_matcher = matcher
        errs, rec, probes, times = [], [], [], []
        next_scan = every
        for i in range(len(walk)):
            loc.update((odo[i, 0], odo[i, 1], 0.0), odo[i, 2])
            if walk[i, 0] + 1e-9 < next_scan or i < window - 1:
                continue
            next_scan += every
            pts = stack(frames, odo, i, window)
            t0 = time.perf_counter()
            if name == "2d":
                m = loc.scan(horizontal_slice(pts, 0.0, 0.0, body_height), floor)
            else:
                m = loc.scan3d(pts, body_height)
            times.append(time.perf_counter() - t0)
            p = loc.aligner.pose((odo[i, 0], odo[i, 1], 0.0), odo[i, 2])
            e, ey = math.hypot(p.x - walk[i, 1], p.y - walk[i, 2]), abs(wrap(p.yaw - walk[i, 3]))
            errs.append((e, ey))
            rec.append({"t": round(float(walk[i, 0]), 2), "ok": m.ok, "inliers": round(m.inliers, 3), "err": round(e, 3),
                        "why": m.why})
            if probe and len(rec) % probe == 0:
                truth = Pose(walk[i, 1], walk[i, 2], f.elevation + (0.0 if name == "2d" else body_height), walk[i, 3])
                for off in probe_offsets:
                    a = g.uniform(-math.pi, math.pi)
                    guess = Pose(truth.x + off * math.cos(a), truth.y + off * math.sin(a), truth.z,
                                 truth.yaw + math.radians(g.choice([-10, 10])))
                    # the bare matcher with its own fit checks but no limit on how far it may move
                    who = loc._matcher(floor) if name == "2d" else matcher
                    limits = who.max_shift, who.max_turn
                    who.max_shift, who.max_turn = math.inf, math.pi
                    try:
                        bare = who.match(horizontal_slice(pts, 0.0, 0.0, body_height) if name == "2d" else pts, guess)
                    finally:
                        who.max_shift, who.max_turn = limits
                    pe = math.hypot(bare.x - truth.x, bare.y - truth.y)
                    probes.append((off, bool(bare.ok), pe, bare.inliers))
            if log:
                log(name, rec[-1])
        E = np.array(errs) if errs else np.zeros((0, 2))
        P = np.array(probes, float) if probes else np.zeros((0, 4))
        acc = [r["ok"] for r in rec]
        summary = {
            "scans": len(rec), "accepted": int(sum(acc)), "acceptance": round(float(np.mean(acc)), 3) if acc else 0.0,
            "inliers_mean": round(float(np.mean([r["inliers"] for r in rec])), 3) if rec else 0.0,
            "err_mean": round(float(E[:, 0].mean()), 3) if len(E) else None,
            "err_p95": round(float(np.percentile(E[:, 0], 95)), 3) if len(E) else None,
            "err_max": round(float(E[:, 0].max()), 3) if len(E) else None,
            "yaw_err_max_deg": round(float(np.degrees(E[:, 1].max())), 2) if len(E) else None,
            "time_ms_mean": round(1000 * float(np.mean(times)), 1) if times else None,
            "lost_s": round(float(sum(e > 0.5 for e in E[:, 0]) * every), 1) if len(E) else 0.0,
            "wrong_accepts": int(sum(r["ok"] and r["err"] > 0.5 for r in rec)),
        }
        if len(P):
            summary["probe"] = {f"{off:g}m": {"n": int((P[:, 0] == off).sum()),
                                              "back": int(((P[:, 0] == off) & (P[:, 1] == 1) & (P[:, 2] < 0.3)).sum()),
                                              "refused": int(((P[:, 0] == off) & (P[:, 1] == 0)).sum()),
                                              "wrong": int(((P[:, 0] == off) & (P[:, 1] == 1) & (P[:, 2] >= 0.3)).sum())}
                                for off in probe_offsets}
        out[name] = {"summary": summary, "scans": rec}
    return out


def drop_blocks(cloud, count, size=1.5, seed=0, near=None):
    """remove `count` random size x size columns from a point map (things the map has that are gone now: an open
    door, moved furniture). near: [[x, y], ...] to place them along (the walk), else anywhere in the map"""
    cloud = np.asarray(cloud, float)
    if count <= 0:
        return cloud
    g = np.random.default_rng(seed)
    pool = cloud[:, :2] if near is None else np.asarray(near, float)
    centres = pool[g.choice(len(pool), count)] + g.uniform(-2.0, 2.0, (count, 2))
    keep = np.ones(len(cloud), bool)
    for c in centres:
        keep &= ~((np.abs(cloud[:, 0] - c[0]) < size / 2) & (np.abs(cloud[:, 1] - c[1]) < size / 2))
    return cloud[keep]


def global_check(building, floor, matcher3d, points3d, slice2d, truth, body_height=0.32, top=12, near=0.5):
    """start without a pose: the 2D whole-floor search (ScanMatcher.search, as Localizer.initialize runs it), then
    every candidate it refined re-scored by the 3D matcher. Returns what each would have decided."""
    from multifloor_localize import ScanMatcher

    f = building.floors[floor]
    sm = ScanMatcher(f.walls, f.origin, f.resolution)
    cells = np.argwhere(f.free)
    cells = cells[(cells[:, 0] % 3 == 0) & (cells[:, 1] % 3 == 0)]
    xy = np.asarray(f.origin) + cells * f.resolution
    m = sm.search(slice2d, xy, top=top)
    seeds = [(r[0], r[1], r[2]) for r in m.rivals] if m.rivals else [(m.x, m.y, m.yaw)]
    # the 2D search's own seeds, not only its rivals, so 3D sees the look-alikes too
    pts = np.asarray(slice2d, float)
    if len(pts) > 300:
        pts = pts[np.linspace(0, len(pts) - 1, 300).astype(int)]
    scores = np.stack([sm._score(pts, xy, yaw, 0.3) for yaw in np.arange(-math.pi, math.pi, math.radians(5))])
    for flat in np.argsort(scores, axis=None)[::-1][:400]:
        k, i = np.unravel_index(flat, scores.shape)
        cand = (xy[i][0], xy[i][1], -math.pi + k * math.radians(5))
        if all(math.hypot(cand[0] - s[0], cand[1] - s[1]) > 0.5 or abs(wrap(cand[2] - s[2])) > math.radians(15) for s in seeds):
            seeds.append(cand)
        if len(seeds) >= top:
            break
    three = []
    for x, y, yaw in seeds:
        r = matcher3d.match(points3d, Pose(x, y, f.elevation + body_height, yaw))
        three.append((r.inliers if math.isfinite(r.rms) else 0.0, r.x, r.y, r.yaw))
    three.sort(key=lambda t: -t[0])
    best = three[0]
    rival = next((t for t in three[1:] if math.hypot(t[1] - best[1], t[2] - best[2]) > 1.0
                  or abs(wrap(t[3] - best[3])) > math.radians(30)), (0.0, math.nan, math.nan, 0.0))
    e2 = math.hypot(m.x - truth[0], m.y - truth[1])
    e3 = math.hypot(best[1] - truth[0], best[2] - truth[1])
    return {"2d": "ok" if m.ok and e2 < near else ("wrong" if m.ok else ("ambiguous" if m.rivals else "fail")),
            "2d_err": round(e2, 2), "2d_inliers": round(m.inliers, 3), "2d_rivals": len(m.rivals),
            "3d_best_err": round(e3, 2), "3d_best": round(best[0], 3), "3d_rival": round(rival[0], 3),
            "3d_margin": round(best[0] - rival[0], 3),
            "2d_margin": round(m.rivals[0][3] - m.rivals[1][3], 3) if len(m.rivals) > 1 else None}


_EMU = None


def _emulate_one(job):
    i, x, y, yaw, base_z, clutter, seed = job
    return _EMU.frame(x, y, yaw, base_z, clutter, rng=np.random.default_rng((seed, i)))


def emulate_frames(emulator, walk, base_z, clutter=0.0, seed=0, workers=1):
    """one frame per walk sample; frame i depends only on (seed, i), whatever the number of workers"""
    global _EMU
    _EMU = emulator
    jobs = [(i, x, y, yaw, base_z, clutter, seed) for i, (_, x, y, yaw) in enumerate(walk)]
    if workers <= 1:
        return [_emulate_one(j) for j in jobs]
    import multiprocessing as mp

    with mp.get_context("fork").Pool(workers) as pool:
        return pool.map(_emulate_one, jobs, chunksize=8)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--site", default="data/go2/site_1027", help="folder with building/, scan_lidar.pcd, scan_trajectory.txt")
    p.add_argument("--pcd", default=None, help="point map for the emulator (default <site>/scan_lidar.pcd)")
    p.add_argument("--rays", default=None, help="pickle/npz of real cloud_base frames for the ray directions")
    p.add_argument("--matchers", default="2d,3d,gicp")
    p.add_argument("--start", type=float, default=0.0, help="seconds into the trajectory")
    p.add_argument("--duration", type=float, default=1e9)
    p.add_argument("--clutter", type=float, default=0.0, help="fraction of the azimuth circle hit by 'people'")
    p.add_argument("--scale", type=float, default=0.81, help="odometry distance scale")
    p.add_argument("--yaw-bias", type=float, default=1.0, help="odometry heading bias, degrees per minute")
    p.add_argument("--probe", type=int, default=5, help="every n-th scan: start the bare matchers 1/2/3 m off")
    p.add_argument("--map-dropout", type=int, default=0, help="remove this many 1.5 m columns from what the robot sees")
    p.add_argument("--global-every", type=float, default=0.0, help="every this many seconds also try a start without a pose")
    p.add_argument("--body-height", type=float, default=0.32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=16, help="processes for the emulation")
    p.add_argument("--out", default=None, help="write the result as JSON here")
    a = p.parse_args(argv)

    from multifloor_map import Building

    site = Path(a.site)
    building = Building.load(site / "building")
    floor = next(iter(building.floors))
    f = building.floors[floor]
    cloud = voxel_downsample(read_pcd(a.pcd or site / "scan_lidar.pcd"), 0.05)
    if a.rays:
        import pickle

        if a.rays.endswith(".pkl"):
            frames = [p for _, _, p in pickle.load(open(a.rays, "rb"))["cloud_base"]]
        else:
            d = np.load(a.rays)
            frames = [d[k] for k in d.files if k.startswith("cloud_base_") and not k.endswith("_t")]
        dirs = ray_directions(frames)
    else:
        dirs = default_directions(20000)
    walk = walk_from_trajectory(np.loadtxt(site / "scan_trajectory.txt"))
    walk = walk[(walk[:, 0] >= a.start) & (walk[:, 0] < a.start + a.duration)]
    walk[:, 0] -= walk[0, 0]
    cloud = drop_blocks(cloud, a.map_dropout, seed=a.seed, near=walk[:, 1:3])
    emulator = L1Emulator(cloud, dirs, seed=a.seed)
    t0 = time.time()
    frames = emulate_frames(emulator, walk, f.elevation + a.body_height, a.clutter, a.seed, a.workers)
    print(f"{len(frames)} frames emulated in {time.time() - t0:.0f} s, {np.mean([len(x) for x in frames]):.0f} points each",
          flush=True)
    matchers = {}
    for name in a.matchers.split(","):
        if name == "2d":
            matchers[name] = None
        elif name == "3d":
            matchers[name] = CloudMatcher(building.cloud)
        elif name == "gicp":
            matchers[name] = GicpMatcher(building.cloud)
    odo = drifting_odometry(walk, a.scale, a.yaw_bias, seed=a.seed)
    res = run(building, walk, frames, matchers, odometry=odo, floor=floor, body_height=a.body_height, probe=a.probe,
              seed=a.seed)
    for name, r in res.items():
        print(name, json.dumps(r["summary"], ensure_ascii=False))
    if a.global_every > 0:
        m3 = matchers.get("gicp") or matchers.get("3d") or CloudMatcher(building.cloud)
        checks = []
        for i in range(15, len(walk), int(a.global_every * 15)):
            pts = stack(frames, np.column_stack([walk[:, 1:3], walk[:, 3]]), i, 15)
            checks.append(global_check(building, floor, m3, pts, horizontal_slice(pts, 0.0, 0.0, a.body_height),
                                       walk[i, 1:3], a.body_height))
        counts = {}
        for c in checks:
            counts[c["2d"]] = counts.get(c["2d"], 0) + 1
        right3 = sum(c["3d_best_err"] < 0.5 for c in checks)
        clear3 = sum(c["3d_best_err"] < 0.5 and c["3d_margin"] >= 0.1 for c in checks)
        wrong3 = sum(c["3d_best_err"] >= 0.5 and c["3d_margin"] >= 0.1 for c in checks)
        print("global start: 2D search", counts, f"| 3D re-score: best is right {right3}/{len(checks)}, "
              f"right with margin >= 0.10 {clear3}, wrong with margin >= 0.10 {wrong3}")
        margins = [c["3d_margin"] for c in checks if c["3d_best_err"] < 0.5]
        print("3D margin best - best other place (inlier fraction): median %.3f, min %.3f" % (np.median(margins), np.min(margins))
              if margins else "")
        res["global"] = {"checks": checks, "2d": counts, "3d_right": right3, "3d_clear": clear3, "3d_wrong_clear": wrong3}
    if a.out:
        Path(a.out).write_text(json.dumps({"args": vars(a), "results": res}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
