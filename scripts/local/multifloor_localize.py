"""Where the robot is in the building map: odometry, corrected on every floor by matching a lidar scan to the walls.

    odometry (x, y, z, yaw; drifts)  ─►  OdomAligner (odometry frame -> map frame)  ─►  Pose for the route follower
                                              ▲                     ▲
        horizontal lidar scan  ─►  ScanMatcher (2D ICP against that floor's wall grid): x, y, yaw
        a floor was reached    ─►  its known elevation: z

The same Localizer runs in the simulation (leg odometry and the emulated L1 lidar) and on the real Go2 (sport-mode
odometry and the L1 lidar). On the stairs and landings, which lie between two floor maps, the 2D matcher cannot
work; when the building has a 3D point map (building/map3d.npz) CloudMatcher registers the whole levelled cloud to
it instead (x, y, z, yaw). Without one, odometry alone carries the robot across a staircase.

The matcher is a plain point-to-point ICP in 2D (numpy + scipy cKDTree): the map is one wall grid per floor, so a 3D
registration library has nothing more to match against. It refuses a result instead of guessing: too few points
that agree with the walls, too large a residual, or a correction larger than odometry could plausibly be wrong by.

Where the robot starts need not be given exactly: ScanMatcher.search scores every place the robot could stand on
the floor (0.3 m grid, 10 degree steps, or only around a rough hint) by how many scan points land on a wall, refines
the best few with the ICP, and refuses when two different places fit about equally well (a symmetric building).
Localizer.initialize accepts a start only when the same place (seen through odometry) has been found `confirm`
times in a row: a scan that shows only part of the room can fit one wrong place by chance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.spatial import cKDTree

from multifloor_nav import Pose, wrap


class OdomAligner:
    """Odometry frame -> map frame: a 2D rigid transform plus a height offset."""

    def __init__(self, odom_xyz, odom_yaw, map_xy, map_yaw, floor_elevation):
        self.tz = floor_elevation - odom_xyz[2]
        self.realign(odom_xyz, odom_yaw, map_xy, map_yaw)

    def realign(self, odom_xyz, odom_yaw, map_xy, map_yaw):
        """the robot, at this odometry sample, is at this map pose"""
        self.dyaw = wrap(map_yaw - odom_yaw)
        self.c, self.s = math.cos(self.dyaw), math.sin(self.dyaw)
        self.tx = map_xy[0] - (self.c * odom_xyz[0] - self.s * odom_xyz[1])
        self.ty = map_xy[1] - (self.s * odom_xyz[0] + self.c * odom_xyz[1])

    def pose(self, odom_xyz, odom_yaw) -> Pose:
        x = self.c * odom_xyz[0] - self.s * odom_xyz[1] + self.tx
        y = self.s * odom_xyz[0] + self.c * odom_xyz[1] + self.ty
        return Pose(x, y, odom_xyz[2] + self.tz, wrap(odom_yaw + self.dyaw))

    def apart(self, other: "OdomAligner", odom_xyz, odom_yaw):
        """-> (metres, radians) between where the two put the robot at this odometry sample. Compare transforms
        this way, not by their translations: those are taken at the odometry origin, and after a long walk the
        robot is far from it (2026-11-30: x = 110 m), where 2.6 degrees of yaw apart move tx by 5 m, so two
        answers 0.1 m apart at the robot never agreed and the start search never confirmed."""
        a, b = self.pose(odom_xyz, odom_yaw), other.pose(odom_xyz, odom_yaw)
        return math.hypot(a.x - b.x, a.y - b.y), abs(wrap(a.yaw - b.yaw))

    def anchor_height(self, odom_z, floor_elevation):
        """the robot is standing on a floor of known elevation: cancel the accumulated z drift"""
        drift = (odom_z + self.tz) - floor_elevation
        self.tz = floor_elevation - odom_z
        return drift


@dataclass
class Match:
    ok: bool
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    shift: float = 0.0          # how far the pose moved (m)
    turn: float = 0.0           # and turned (rad)
    rms: float = 0.0            # residual of the agreeing points (m)
    inliers: float = 0.0        # fraction of scan points that agree with the walls
    points: int = 0
    why: str = ""
    z: float = 0.0              # CloudMatcher only: the height it found
    rivals: list = field(default_factory=list)   # search() only, when ambiguous: [(x, y, yaw, inliers), ...] best first
    recovered: bool = False     # Localizer: accepted beyond the drift bounds because repeated strong matches agreed


class ScanMatcher:
    """2D ICP of a horizontal scan (points in the levelled body frame: x forward, y left) against one floor's walls."""

    def __init__(self, walls, origin, resolution, *, reach=0.6, min_points=60, min_inliers=0.7, max_rms=0.10,
                 max_shift=0.8, max_turn=math.radians(20), iterations=25):
        walls = np.asarray(walls, bool)
        surface = walls & ~binary_erosion(walls, border_value=1)        # only cells a ray can hit
        self.target = np.asarray(origin, float) + np.argwhere(surface) * float(resolution)
        if len(self.target) < 10:
            raise ValueError("墙体栅格太空，不能用于重定位")
        self.tree = cKDTree(self.target)
        self.resolution = float(resolution)
        self.origin = np.asarray(origin, float)
        self.field = distance_transform_edt(~walls) * self.resolution   # distance to the nearest wall cell
        self.reach, self.min_points, self.min_inliers, self.max_rms = reach, min_points, min_inliers, max_rms
        self.max_shift, self.max_turn, self.iterations = max_shift, max_turn, iterations

    def match(self, points, guess: Pose) -> Match:
        pts = np.asarray(points, float).reshape(-1, 2)
        if len(pts) < self.min_points:
            return Match(False, points=len(pts), why=f"扫描点太少（{len(pts)}）")
        x, y, yaw = guess.x, guess.y, guess.yaw
        reach = self.reach
        for it in range(self.iterations):
            c, s = math.cos(yaw), math.sin(yaw)
            world = pts @ np.array([[c, s], [-s, c]]) + [x, y]
            dist, idx = self.tree.query(world, distance_upper_bound=reach)
            keep = np.isfinite(dist)
            if keep.sum() < self.min_points:
                return Match(False, points=len(pts), inliers=float(keep.mean()), why="与墙体吻合的点太少")
            a, b = world[keep], self.target[idx[keep]]
            ca, cb = a.mean(0), b.mean(0)
            h = (a - ca).T @ (b - cb)
            dth = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])        # 2D Kabsch
            cd, sd = math.cos(dth), math.sin(dth)
            rot = np.array([[cd, -sd], [sd, cd]])
            t = cb - rot @ ca
            x, y = rot @ np.array([x, y]) + t
            yaw = wrap(yaw + dth)
            reach = max(0.2, reach * 0.8)                                # tighten as it converges
            if abs(dth) < 1e-4 and np.linalg.norm(rot @ ca + t - ca) < 1e-4 and it >= 3:
                break
        c, s = math.cos(yaw), math.sin(yaw)
        world = pts @ np.array([[c, s], [-s, c]]) + [x, y]
        dist, _ = self.tree.query(world, distance_upper_bound=0.2)
        keep = np.isfinite(dist)
        inliers = float(keep.mean())
        rms = float(np.sqrt(np.mean(dist[keep] ** 2))) if keep.any() else math.inf
        shift, turn = math.hypot(x - guess.x, y - guess.y), abs(wrap(yaw - guess.yaw))
        out = Match(False, float(x), float(y), float(yaw), shift, turn, rms, inliers, len(pts))
        if inliers < self.min_inliers:
            out.why = f"只有 {inliers:.0%} 的点落在墙上"
        elif rms > self.max_rms:
            out.why = f"残差 {rms:.2f} m 过大"
        elif shift > self.max_shift or turn > self.max_turn:
            out.why = f"修正量过大（{shift:.2f} m，{math.degrees(turn):.0f}°）"
        else:
            out.ok = True
        return out

    def _score(self, pts, xy, yaw, near=0.15):
        """fraction of scan points within `near` of a wall, for every candidate position at one yaw"""
        c, s = math.cos(yaw), math.sin(yaw)
        rotated = pts @ np.array([[c, s], [-s, c]])
        idx = np.rint((xy[:, None, :] + rotated[None] - self.origin) / self.resolution).astype(np.int64)
        inside = (idx >= 0).all(-1) & (idx[..., 0] < self.field.shape[0]) & (idx[..., 1] < self.field.shape[1])
        d = np.where(inside, self.field[np.clip(idx[..., 0], 0, self.field.shape[0] - 1),
                                        np.clip(idx[..., 1], 0, self.field.shape[1] - 1)], np.inf)
        return (d < near).mean(axis=1)

    def search(self, points, candidates, yaws=None, top=12, separation=1.0, margin=0.08, near=0.3) -> Match:
        """global localization: points as for match(); candidates [[x, y], ...] where the robot may stand;
        yaws to try (default every 10 degrees). The result's shift/turn are 0: there is no prior pose."""
        pts = np.asarray(points, float).reshape(-1, 2)
        if len(pts) < self.min_points:
            return Match(False, points=len(pts), why=f"扫描点太少（{len(pts)}）")
        if len(pts) > 300:
            pts = pts[np.linspace(0, len(pts) - 1, 300).astype(int)]
        xy = np.asarray(candidates, float).reshape(-1, 2)
        if len(xy) == 0:
            return Match(False, points=len(pts), why="没有候选位置")
        yaws = np.arange(-math.pi, math.pi, math.radians(5)) if yaws is None else np.asarray(yaws, float)
        # tolerant coarse score: a grid cell and a 5 degree step can be 0.3 m off at a few metres
        scores = np.stack([self._score(pts, xy, yaw, near) for yaw in yaws])      # [yaw, candidate]
        order = np.argsort(scores, axis=None)[::-1]
        seeds = []
        for flat in order:
            k, i = np.unravel_index(flat, scores.shape)
            if all(math.dist(xy[i], s[0]) > 0.5 or abs(wrap(yaws[k] - s[1])) > math.radians(15) for s in seeds):
                seeds.append((xy[i], yaws[k]))
            if len(seeds) >= top:
                break
        refined = [self.match(points, Pose(float(p[0]), float(p[1]), 0.0, float(yaw))) for p, yaw in seeds]
        good = sorted((m for m in refined if m.ok), key=lambda m: (-m.inliers, m.rms))
        if not good:
            best = max(refined, key=lambda m: m.inliers)
            return Match(False, best.x, best.y, best.yaw, rms=best.rms, inliers=best.inliers, points=len(pts),
                         why=f"整层搜索没有找到吻合的位置（最好 {best.inliers:.0%}）")
        best = good[0]
        # any other place that fits about as well is a rival, even if the ICP did not accept it on its own
        rivals = [best]
        for other in sorted(refined, key=lambda m: -m.inliers):
            if other.inliers < best.inliers - margin:
                break
            if all(math.hypot(other.x - r.x, other.y - r.y) > separation or abs(wrap(other.yaw - r.yaw)) > math.radians(30)
                   for r in rivals):
                rivals.append(other)
        if len(rivals) > 1:
            other = rivals[1]
            return Match(False, best.x, best.y, best.yaw, rms=best.rms, inliers=best.inliers, points=len(pts),
                         why=f"有不止一处位置吻合（{best.x:.1f},{best.y:.1f} 与 {other.x:.1f},{other.y:.1f}），请给出大致位置",
                         rivals=[(r.x, r.y, r.yaw, r.inliers) for r in rivals])
        best.shift = best.turn = 0.0
        return best


class CloudMatcher:
    """3D ICP of a lidar cloud (levelled body frame: roll and pitch removed with the IMU) against a point map of the
    whole building, solving for x, y, z and yaw. Works where the 2D matcher cannot: on stairs and landings, which lie
    between two floor maps, and while the body is pitched. Same refusals as the 2D matcher.

    Point-to-plane (the map's normals from its local neighbourhood, computed when first needed): treads fix the
    height, risers and walls the position, so it also converges along the slope of a flight, where point-to-point
    ICP barely moves. A flight repeats itself every step; what tells the steps apart is what else is in view (the
    floor below, a landing, an end wall). In the tests it recovers from 0.5 m and from a whole step off; on a long
    uniform flight with none of that in view it could settle a step off. It is meant to track a robot matched every
    half second, whose guess is rarely more than a few centimetres off."""

    def __init__(self, cloud, *, reach=0.5, near=0.08, min_points=150, min_inliers=0.55, max_rms=0.05,
                 max_shift=1.0, max_turn=math.radians(20), iterations=30, sample=2500, max_range=8.0, neighbours=10):
        self.target = np.asarray(cloud, float).reshape(-1, 3)
        if len(self.target) < 100:
            raise ValueError("三维点云地图太小")
        self.tree = cKDTree(self.target)
        self.normals = np.full(self.target.shape, np.nan)
        self.reach, self.near, self.min_points, self.min_inliers, self.max_rms = reach, near, min_points, min_inliers, max_rms
        self.max_shift, self.max_turn, self.iterations = max_shift, max_turn, iterations
        self.sample, self.max_range, self.neighbours = sample, max_range, neighbours
        self.rng = np.random.default_rng(0)

    def _normals(self, idx):
        todo = np.unique(idx[np.isnan(self.normals[idx, 0])])
        if len(todo):
            _, nb = self.tree.query(self.target[todo], k=self.neighbours)
            q = self.target[nb] - self.target[nb].mean(axis=1, keepdims=True)
            _, vec = np.linalg.eigh(np.einsum("nki,nkj->nij", q, q))
            self.normals[todo] = vec[:, :, 0]                         # smallest spread: the surface normal
        return self.normals[idx]

    def match(self, points, guess: Pose) -> Match:
        pts = np.asarray(points, float).reshape(-1, 3)
        r = np.linalg.norm(pts[:, :2], axis=1)
        pts = pts[(r > 0.3) & (r < self.max_range)]
        if len(pts) > self.sample:
            pts = pts[self.rng.choice(len(pts), self.sample, replace=False)]
        if len(pts) < self.min_points:
            return Match(False, points=len(pts), why=f"点云太少（{len(pts)}）")
        x, y, z, yaw = guess.x, guess.y, guess.z, guess.yaw
        reach = self.reach

        def placed():
            c, s = math.cos(yaw), math.sin(yaw)
            return pts @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [x, y, z]

        for it in range(self.iterations):
            world = placed()
            dist, idx = self.tree.query(world, distance_upper_bound=reach)
            keep = np.isfinite(dist)
            if keep.sum() < self.min_points:
                return Match(False, points=len(pts), inliers=float(keep.mean()), why="与地图吻合的点太少")
            a, b = world[keep], self.target[idx[keep]]
            n = self._normals(idx[keep])
            # small motion about the base: a -> a + (dx, dy, dz) + dyaw * (-(ay - y), ax - x, 0); minimise n.(a' - b)
            arm = np.column_stack([-(a[:, 1] - y), a[:, 0] - x])
            J = np.column_stack([n, (n[:, :2] * arm).sum(1)])
            res = -((a - b) * n).sum(1)
            step = np.linalg.solve(J.T @ J + 1e-6 * np.eye(4), J.T @ res)
            step[:3] = np.clip(step[:3], -0.2, 0.2)
            step[3] = float(np.clip(step[3], -0.1, 0.1))
            x, y, z, yaw = x + step[0], y + step[1], z + step[2], wrap(yaw + step[3])
            reach = max(0.15, reach * 0.85)
            if np.linalg.norm(step[:3]) < 1e-3 and abs(step[3]) < 1e-4 and it >= 3:
                break
        dist, _ = self.tree.query(placed(), distance_upper_bound=self.near)
        keep = np.isfinite(dist)
        inliers = float(keep.mean())
        rms = float(np.sqrt(np.mean(dist[keep] ** 2))) if keep.any() else math.inf
        shift, turn = math.dist((x, y, z), (guess.x, guess.y, guess.z)), abs(wrap(yaw - guess.yaw))
        out = Match(False, float(x), float(y), float(yaw), shift, turn, rms, inliers, len(pts), z=float(z))
        if inliers < self.min_inliers:
            out.why = f"只有 {inliers:.0%} 的点落在地图上"
        elif rms > self.max_rms:
            out.why = f"残差 {rms:.2f} m 过大"
        elif shift > self.max_shift or turn > self.max_turn:
            out.why = f"修正量过大（{shift:.2f} m，{math.degrees(turn):.0f}°）"
        else:
            out.ok = True
        return out


class Localizer:
    """Pose in the map from odometry, with scan and floor corrections. Feed it everything; ask it for the pose."""

    def __init__(self, building, start_floor, start_xy=None, start_yaw=None, confirm=3, drift=(0.2, 0.15),
                 turn_drift=(math.radians(4.0), 0.03, math.radians(1.0)),
                 recover=(4, 0.85, 0.08, 2.0, math.radians(30.0)), **matcher):
        """start_xy / start_yaw None: unknown, call initialize() with a scan before anything else.
        drift: (a, b): a match may move the pose by at most a + b * (metres the odometry moved since the last
        accepted correction): more than odometry can have drifted is a wrong match (a person or a box that is not
        in the map, seen as a wall).
        turn_drift: (a, b, c): the same for the heading, which comes from the IMU: a match may turn the pose by at
        most a + b * (radians turned) + c * (metres moved) since the last accepted correction (rad). The Go2's IMU
        heading drifts ~0.1 degrees a minute standing still (measured 2026-11-27); the scan matcher alone would
        take up to 20 degrees, enough to settle on a look-alike corridor seen at an angle. None: no heading check.
        recover: (n, min_inliers, max_rms, max_shift_m, max_turn_rad): a way back after one bad correction. The drift
        bounds shrink to a + 0 once the robot stands still, so after a wrong fix (2026-11-30, office: a match from a
        cloud smeared by a fast spin moved the heading ~12 degrees) every right match was refused for good. n
        consecutive strong matches (inliers, rms) refused only by those bounds, all implying the same odometry -> map
        transform (0.15 m, 2 degrees), within max_shift / max_turn, are accepted (Match.recovered). None: never."""
        self.confirm, self.candidate, self.agreed = confirm, None, 0
        self.drift, self.fixed_at = drift, None
        self.turn_drift, self.turned = turn_drift, 0.0
        self.recover, self.recovery = recover, None     # (OdomAligner the refused matches imply, how many agreed)
        self.building = building
        self.start = (start_floor, None if start_xy is None else list(start_xy),
                      None if start_yaw is None else float(start_yaw))
        self.aligner = None
        self.matchers = {}
        self.matcher_params = matcher
        self.last = None            # last Match
        self.stats = {"scans": 0, "accepted": 0, "rejected": 0, "max_shift": 0.0, "max_turn": 0.0,
                      "z_drift_removed": [], "scans3d": 0, "accepted3d": 0}
        self.cloud_matcher = None
        # On stairs the residual of a right 3D match runs a little higher than on the floor (steps cut across the
        # scan, the body pitches): 2026-11-30 half the stair matches (rms 0.061-0.065 m) were refused by the
        # matcher's 0.06 m limit. scan3d(free_z=True) lets them through up to this.
        self.stairs_max_rms = 0.07
        # Going down, the Go2's legs slip on the steps and the odometry under-counts the way: 2026-12-01 the robot
        # went ~1.1 m further than the odometry in 6 s on the lower flight; every correction (0.25 -> 1.2 m) was
        # refused by the drift bound (0.2 + 0.15/m) and then by the matcher's 1.0 m, the pose stayed behind and the
        # follower steered at a centre line that was not there -- the robot rolled over. On stairs (free_z) the
        # horizontal bound is stairs_drift and the matcher may move the pose up to stairs_max_shift.
        self.stairs_drift = (0.35, 0.6)
        self.stairs_max_shift = 1.6
        self.odom = None
        self.rivals = []            # after an ambiguous initialize(): an odometry -> map transform per rival place

    def update(self, odom_xyz, odom_yaw) -> Pose | None:
        """map pose for this odometry sample; None until the start is known"""
        if self.odom is not None:
            self.turned += abs(wrap(float(odom_yaw) - self.odom[1]))
        self.odom = (tuple(odom_xyz), float(odom_yaw))
        if self.aligner is None:
            floor, xy, yaw = self.start
            if xy is None or yaw is None:
                return None
            self.aligner = OdomAligner(odom_xyz, odom_yaw, xy, yaw, self.building.floors[floor].elevation)
            self.fixed_at = np.asarray(odom_xyz, float)
        return self.aligner.pose(odom_xyz, odom_yaw)

    def _plausible(self, m: Match, horizontal_from=None) -> Match:
        """refuse a correction larger than the odometry can have drifted since the last one; accept it after all when
        `recover` consecutive strong matches agree on it"""
        if not m.ok or self.fixed_at is None:
            return m
        m = self._bounded(m, horizontal_from)
        if m.ok:
            self.recovery = None
            return m
        if self.recover is None:
            return m
        n, min_inliers, max_rms, max_shift, max_turn = self.recover
        if m.inliers < min_inliers or m.rms > max_rms or m.shift > max_shift or m.turn > max_turn:
            self.recovery = None
            return m
        found = OdomAligner(self.odom[0], self.odom[1], (m.x, m.y), m.yaw, 0.0)
        r = self.recovery
        apart = None if r is None else found.apart(r[0], self.odom[0], self.odom[1])
        same = apart is not None and apart[0] < 0.15 and apart[1] < math.radians(2.0)
        self.recovery = (found, r[1] + 1 if same else 1)
        if self.recovery[1] < n:
            m.why += f"（一致 {self.recovery[1]}/{n}）"
            return m
        self.recovery = None
        self.stats["recovered"] = self.stats.get("recovered", 0) + 1
        m.ok, m.why, m.recovered = True, "", True
        return m

    def _bounded(self, m: Match, horizontal_from=None) -> Match:
        """horizontal_from: the guess (a Pose) to measure only the horizontal part of the correction from. On stairs
        the Go2's odometry height does not follow the climb at all (2026-11-30: 0.9 m up, odometry z within
        0.2-0.27 m), so the height correction grows with every step and a bound on the 3D shift refused the matches
        that fix it; the height is then left to the matcher's own limits."""
        moved = float(np.linalg.norm(np.asarray(self.odom[0], float) - self.fixed_at))
        a, b = self.drift if horizontal_from is None else self.stairs_drift
        allowed = a + b * moved
        shift = m.shift if horizontal_from is None else math.hypot(m.x - horizontal_from.x, m.y - horizontal_from.y)
        if shift > allowed:
            m.ok, m.why = False, (f"{'水平' if horizontal_from is not None else ''}修正量 {shift:.2f} m "
                                  f"超过里程计可能的漂移 {allowed:.2f} m")
        elif self.turn_drift is not None:
            a, b, c = self.turn_drift
            allowed_turn = a + b * self.turned + c * moved
            if m.turn > allowed_turn:
                m.ok, m.why = False, (f"航向修正 {math.degrees(m.turn):.1f}° 超过 IMU 航向可能的漂移 "
                                      f"{math.degrees(allowed_turn):.1f}°")
        return m

    def _fixed(self):
        self.fixed_at = np.asarray(self.odom[0], float)
        self.turned = 0.0

    @property
    def localized(self):
        return self.aligner is not None

    def _matcher(self, floor_id):
        if floor_id not in self.matchers:
            f = self.building.floors[floor_id]
            self.matchers[floor_id] = ScanMatcher(f.walls, f.origin, f.resolution, **self.matcher_params)
        return self.matchers[floor_id]

    def initialize(self, points, hint=None, radius=None) -> Match:
        """find the start on the start floor from a scan taken at the latest update(). hint: rough [x, y] with
        `radius`; without it the whole floor is searched. On success the pose is known from then on.
        = apply_start(search_start(...), the odometry of the latest update()); the two halves let a caller run the
        slow search on another thread (it can take seconds) and apply its answer later."""
        if self.odom is None:
            return Match(False, why="该楼层没有墙体栅格，无法自动定位，请给出起点位姿")
        return self.apply_start(self.search_start(points, hint, radius), self.odom)

    def search_start(self, points, hint=None, radius=None, cloud=None, body_height=0.30):
        """the slow part of initialize(): the search alone, no state changes -> (Match, number of candidate places).
        Safe on another thread while the caller keeps calling update() (but not scan3d(): it shares the 3D matcher;
        the navigator only searches while the pose is unknown, when there is no scan3d).
        cloud: the levelled 3D lidar of the same moment (body frame, origin at the base `body_height` above the
        ground): when the 2D slice leaves several places that fit as well, each is registered in 3D against the
        building's point map and the ones that fit clearly worse are dropped (verify3d)."""
        floor_id = self.start[0]
        if not self.can_match(floor_id):
            return Match(False, why="该楼层没有墙体栅格，无法自动定位，请给出起点位姿"), 0
        f = self.building.floors[floor_id]
        cells = np.argwhere(f.free)
        cells = cells[(cells[:, 0] % 3 == 0) & (cells[:, 1] % 3 == 0)]                # 0.3 m grid
        xy = np.asarray(f.origin) + cells * f.resolution
        if hint is not None and radius is not None:
            xy = xy[np.linalg.norm(xy - np.asarray(hint, float), axis=1) <= radius]
        m = self._matcher(floor_id).search(points, xy)
        self.stats["verify3d"] = None
        if not m.ok and len(m.rivals) > 1 and cloud is not None and self.can_match3d():
            m = self.verify3d(m, cloud, body_height, floor_id)
        return m, int(len(xy))

    def verify3d(self, m: Match, cloud, body_height, floor_id, margin=0.04, max_shift=0.8,
                 max_turn=math.radians(10)) -> Match:
        """the 2D search's rivals, each registered in 3D (the whole levelled cloud against the building's point map,
        from that rival): a rival whose 3D match fails, moves far, or fits `margin` worse (share of points on the
        map) than the best one is dropped. One left: that is the start (m.ok, pose refined in 3D). Several: they
        stay rivals (for the camera), best 3D fit first.
        Measured on the robot 2026-11-30, office scan, 13 look-alike places of the 2D search (2D 0.82-0.92 vs 0.994
        at the true place): 3D 0.962 at the true place, at most 0.895 elsewhere."""
        if self.cloud_matcher is None:
            self.cloud_matcher = CloudMatcher(self.building.cloud)
        ground = self.building.floors[floor_id].elevation
        fits, tried = [], []
        for x, y, yaw, inl in m.rivals:
            r = self.cloud_matcher.match(cloud, Pose(x, y, ground + body_height, yaw))
            tried.append({"at": [round(x, 2), round(y, 2)], "ok": bool(r.ok), "inliers": round(float(r.inliers), 3),
                          "rms": round(float(r.rms), 3), "shift": round(float(r.shift), 2),
                          "turn_deg": round(math.degrees(r.turn), 1), "why": r.why})
            if r.ok and r.shift <= max_shift and r.turn <= max_turn:
                fits.append((r.inliers, r, inl))
        self.stats["verify3d"] = {"rivals": len(m.rivals), "points": int(len(cloud)), "tried": tried}
        if not fits:
            return m                                    # 3D says nothing: leave it to the camera / the operator
        fits.sort(key=lambda f: -f[0])
        kept = [f for f in fits if f[0] >= fits[0][0] - margin]
        if len(kept) == 1:
            r = kept[0][1]
            return Match(True, r.x, r.y, r.yaw, rms=r.rms, inliers=kept[0][2], points=m.points,
                         why="", z=r.z)
        rivals = [(f[1].x, f[1].y, f[1].yaw, f[2]) for f in kept]
        return Match(False, rivals[0][0], rivals[0][1], rivals[0][2], rms=m.rms, inliers=m.inliers, points=m.points,
                     why=f"二维有 {len(m.rivals)} 处吻合，三维核对后还剩 {len(kept)} 处：请给出大致位置", rivals=rivals)

    def apply_start(self, found, odom):
        """the rest of initialize(): the answer of search_start() for a scan taken at odometry sample `odom`
        ((x, y, z), yaw): confirmation over repeated answers, rivals, and on success the start"""
        m, candidates = found
        floor_id = self.start[0]
        if not self.can_match(floor_id) or odom is None:
            return m
        f = self.building.floors[floor_id]
        if m.ok:
            # the same start as last time? compare the odometry -> map transforms they imply
            found_al = OdomAligner(odom[0], odom[1], (m.x, m.y), m.yaw, f.elevation)
            apart = None if self.candidate is None else found_al.apart(self.candidate, odom[0], odom[1])
            same = apart is not None and apart[0] < 0.3 and apart[1] < math.radians(10)
            self.agreed = self.agreed + 1 if same else 1
            self.candidate = found_al
            if self.agreed < self.confirm:
                m = Match(False, m.x, m.y, m.yaw, rms=m.rms, inliers=m.inliers, points=m.points,
                          why=f"确认中（{self.agreed}/{self.confirm}）")
        else:
            self.candidate, self.agreed = None, 0
        self.rivals = [OdomAligner(odom[0], odom[1], (r[0], r[1]), r[2], f.elevation) for r in m.rivals]
        self.stats["init"] = {"ok": m.ok, "why": m.why, "candidates": candidates, "inliers": m.inliers}
        if m.ok:
            p = self.candidate.pose(odom[0], odom[1])
            self.start = (floor_id, [p.x, p.y], p.yaw)
            self.aligner = self.candidate
            self._fixed()
        return m

    def lose(self, floor_id):
        """the pose is lost: forget it (and the start), so that a new start search can find it on floor_id"""
        self.start = (floor_id, None, None)
        self.aligner = self.candidate = None
        self.agreed, self.rivals, self.recovery = 0, [], None
        self.fixed_at, self.turned = None, 0.0
        self.stats["lost"] = self.stats.get("lost", 0) + 1

    def rival_poses(self, odom_xyz, odom_yaw):
        """where each rival of the last ambiguous initialize() puts the robot at this odometry sample"""
        return [a.pose(odom_xyz, odom_yaw) for a in self.rivals]

    def accept(self, aligner):
        """something else (the camera) has told the rivals apart: this one (an element of an earlier `rivals`)
        is the start"""
        p = aligner.pose(*self.odom)
        self.start = (self.start[0], [p.x, p.y], p.yaw)
        self.aligner, self.candidate, self.agreed, self.rivals = aligner, aligner, self.confirm, []
        self._fixed()
        self.stats["init"] = dict(self.stats.get("init") or {}, ok=True, why="", chosen_by="camera")
        return p

    def reached_floor(self, floor_id):
        """the route follower says the robot now stands on this floor"""
        drift = self.aligner.anchor_height(self.odom[0][2], self.building.floors[floor_id].elevation)
        self.stats["z_drift_removed"].append(float(drift))
        return drift

    def follow_height(self, ground_z):
        """on stairs and ramps: the ground under the robot is the route's, where it stands on the surveyed centre
        line; the odometry height is not used there (2026-11-30: the Go2's stayed within 0.2-0.27 m over a 0.9 m
        climb, and the pose's height error reached the 0.8 m fault). -> the height correction made (m)"""
        return self.aligner.anchor_height(self.odom[0][2], ground_z)

    def can_match(self, floor_id):
        return floor_id is not None and self.building.floors[floor_id].walls is not None

    def can_match3d(self):
        return getattr(self.building, "cloud", None) is not None

    def scan3d(self, points, body_height=0.30, free_z=False) -> Match:
        """points: [[x, y, z], ...] lidar in the levelled body frame (origin at the base), taken at the pose of the
        latest update(); body_height: base above the ground (the pose's z is the ground). Corrects x, y, yaw and the
        height. The match's z is the base's. free_z (on stairs): the odometry's drift bound applies to the
        horizontal correction only, with the looser stairs_drift (see _bounded), and the matcher's residual and shift
        limits are raised to stairs_max_rms / stairs_max_shift."""
        if not self.can_match3d() or self.odom is None or self.aligner is None:
            return Match(False, why="没有三维点云地图")
        if self.cloud_matcher is None:
            self.cloud_matcher = CloudMatcher(self.building.cloud)
        ground = self.aligner.pose(*self.odom)
        guess = Pose(ground.x, ground.y, ground.z + body_height, ground.yaw)
        matcher = self.cloud_matcher
        saved = {k: getattr(matcher, k) for k in ("max_rms", "max_shift") if hasattr(matcher, k)} if free_z else {}
        for k, v in saved.items():
            setattr(matcher, k, max(v, self.stairs_max_rms if k == "max_rms" else self.stairs_max_shift))
        try:
            raw = matcher.match(points, guess)
        finally:
            for k, v in saved.items():
                setattr(matcher, k, v)
        m = self._plausible(raw, guess if free_z else None)
        self.stats["scans3d"] += 1
        self.last = m
        if m.ok:
            self.aligner.realign(self.odom[0], self.odom[1], (m.x, m.y), m.yaw)
            self.aligner.tz += m.z - guess.z
            self._fixed()
            self.stats["accepted3d"] += 1
            self.stats["max_shift"] = max(self.stats["max_shift"], m.shift)
            self.stats["max_turn"] = max(self.stats["max_turn"], m.turn)
        return m

    def scan(self, points, floor_id) -> Match:
        """points: [[x, y], ...] in the levelled body frame, taken at the pose of the latest update()"""
        if not self.can_match(floor_id) or self.odom is None or self.aligner is None:
            return Match(False, why="该楼层没有墙体栅格")
        guess = self.aligner.pose(*self.odom)
        m = self._plausible(self._matcher(floor_id).match(points, guess))
        self.stats["scans"] += 1
        self.last = m
        if m.ok:
            self.aligner.realign(self.odom[0], self.odom[1], (m.x, m.y), m.yaw)
            self._fixed()
            self.stats["accepted"] += 1
            self.stats["max_shift"] = max(self.stats["max_shift"], m.shift)
            self.stats["max_turn"] = max(self.stats["max_turn"], m.turn)
        else:
            self.stats["rejected"] += 1
        return m
