"""Local obstacle map and short local detours for the Go2 (numpy + scipy only, no SDK). NOT YET VERIFIED ON A ROBOT.

    LocalMap        a rolling grid (default 6 x 6 m, 0.1 m cells) around the robot, on the same cell lattice as the
                    floor's free grid. 2.5D: every cell remembers what was seen in it, with ObstacleGuard's height
                    rules (the guard of the source that saw it: the lidar's body_height 0.37, the D435i's 0.30):
                        obstacle   points between min_height and max_height above the ground (a person, a box)
                        drop       points more than drop_height below the ground (only from sources whose guard
                                   has drop_check on: the D435i's is off by default)
                        hole       where the lidar guard reported "no ground seen"
                    Points above max_height (the robot passes under) and at floor level are not obstacles; floor-level
                    points are ground, which clears holes. Clearing: (1) ray casting: every lidar point (ground or
                    obstacle) proves the straight line from the sensor to it free at the heights the ray passes; a cell
                    whose remembered obstacle spans the height the ray passed at is emptied (a person who walked away);
                    (2) time: a cell not seen again within memory_s is forgotten (behind the robot, out of view).
                    Hazards are inflated by `inflate` (body half width 0.155 m + margin; 0.35 > the guard's 0.25 m
                    corridor plus a cell, so that a path the planner accepts is one the guard does not stop on).
    plan_detour     a short path on (floor free grid) AND (not inflated hazard) from the robot back onto the route
                    beyond what blocks it: Dijkstra on the 8-connected local grid (scipy.sparse.csgraph), cost =
                    length x (1 + soft cost near hazards), then shortcut where the straight line stays free.
    sweep_hazard    turning on the spot / stepping sideways: does the body rectangle hit anything in the next few
                    tenths of a second of the motion? (the guard only looks ahead)

Frames: map frame = the floor's (x, y), the pose the navigator has; points come in the levelled body frame (x forward,
y left, z up at the base, yaw unchanged). Nothing here sends commands: the navigator decides, and its SafetyGate and
ObstacleGuard remain the last word on every command.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

OBSTACLE, DROP, HOLE = 1, 2, 3
KINDS = {OBSTACLE: "obstacle", DROP: "drop", HOLE: "hole"}
BODY_HALF = (0.35, 0.155)        # Go2: 0.70 x 0.31 m, base centre to nose ~0.35 m
LIDAR_ORIGIN = (0.28, 0.0, -0.05)  # L1 in the levelled cloud_base frame, approximately (go2.urdf radar_joint)


@dataclass
class View:
    """one source's points for the map: levelled body frame, the guard whose height rules apply, where the rays
    start (None: no ray clearing from this source), whether it may report drops"""
    points: np.ndarray
    guard: object
    origin: tuple | None = None
    drops: bool = False


@dataclass
class Detour:
    points: list             # [[x, y, z], ...]: robot -> rejoin point -> the rest of the original segment
    rejoin: int              # index in `points` of the rejoin point (the first point of the original path)
    length: float            # length of the detour part (robot -> rejoin point)
    base_index: int          # index of the rejoin point in the original (resampled) segment path
    skipped: float           # length of the original route the detour replaces


class LocalMap:
    def __init__(self, size=6.0, resolution=0.1, inflate=0.35, edge_margin=0.10, soft=0.30, memory_s=6.0,
                 min_hits=2, clear_passes=2, clear_band=0.05, clear_stop=0.15, max_clear_points=1500, period=0.2,
                 self_box=(0.36, 0.17)):
        self.n = int(round(size / resolution))
        self.res, self.inflate, self.edge_margin, self.soft = resolution, inflate, edge_margin, soft
        self.memory_s, self.min_hits, self.clear_passes, self.clear_band = memory_s, min_hits, clear_passes, clear_band
        self.clear_stop, self.max_clear_points, self.period, self.self_box = clear_stop, max_clear_points, period, self_box
        self.key = None
        self.reset()

    # ------------------------------------------------------------------------------------------ grid bookkeeping
    def reset(self):
        n = self.n
        self.count = np.zeros((n, n), np.float32)            # obstacle evidence (points), 0 = nothing
        self.seen = np.full((n, n), -np.inf)                 # last time an obstacle point fell in the cell
        self.zlo = np.full((n, n), np.inf, np.float32)       # height band of the obstacle above the ground
        self.zhi = np.full((n, n), -np.inf, np.float32)
        self.drop_t = np.full((n, n), -np.inf)
        self.hole_t = np.full((n, n), -np.inf)
        self.i0 = self.j0 = None
        self.origin = None
        self.last_update = -math.inf
        self.updates = 0
        self._cache = None

    def anchor(self, key, origin, x, y):
        """use the cell lattice of a floor grid (its origin, same resolution) around (x, y). Another key (floor)
        starts afresh; moving more than a sixth of the map from its centre shifts the grid."""
        if key != self.key:
            self.reset()
            self.key = key
        self.origin = np.asarray(origin, float)
        n = self.n
        ci, cj = int(round((x - self.origin[0]) / self.res)), int(round((y - self.origin[1]) / self.res))
        if self.i0 is None:
            self.i0, self.j0 = ci - n // 2, cj - n // 2
            return
        di, dj = ci - n // 2 - self.i0, cj - n // 2 - self.j0
        if max(abs(di), abs(dj)) > n // 6:
            for name in ("count", "seen", "zlo", "zhi", "drop_t", "hole_t"):
                a = getattr(self, name)
                fill = {"count": 0, "zlo": np.inf, "zhi": -np.inf}.get(name, -np.inf)
                b = np.full_like(a, fill)
                if abs(di) < n and abs(dj) < n:
                    b[max(0, -di):min(n, n - di), max(0, -dj):min(n, n - dj)] = \
                        a[max(0, di):min(n, n + di), max(0, dj):min(n, n + dj)]
                setattr(self, name, b)
            self.i0 += di
            self.j0 += dj
            self._cache = None

    @property
    def ready(self):
        return self.i0 is not None

    def due(self, now):
        return now - self.last_update >= self.period

    def index(self, wx, wy):
        """map (x, y) -> local cell (a, b) and whether it is inside the grid"""
        a = np.rint((np.asarray(wx, float) - self.origin[0]) / self.res).astype(int) - self.i0
        b = np.rint((np.asarray(wy, float) - self.origin[1]) / self.res).astype(int) - self.j0
        inside = (a >= 0) & (a < self.n) & (b >= 0) & (b < self.n)
        return a, b, inside

    def centre(self, a, b):
        return (self.origin[0] + (self.i0 + np.asarray(a)) * self.res,
                self.origin[1] + (self.j0 + np.asarray(b)) * self.res)

    # ------------------------------------------------------------------------------------------ integration
    def update(self, views, pose, now, force=False):
        """views: [View, ...]; pose: map (x, y, yaw) at the time of the points. At most every `period` s."""
        if not self.ready or (not force and not self.due(now)):
            return False
        self.last_update = now
        self.updates += 1
        stale = now - self.seen > self.memory_s
        self.count[stale] = 0
        self.zlo[stale], self.zhi[stale] = np.inf, -np.inf
        for v in views:
            if v is not None and v.points is not None and len(v.points):
                self._integrate(np.asarray(v.points, float).reshape(-1, 3), v, pose, now)
        self._cache = None
        return True

    def _integrate(self, p, view, pose, now):
        g = view.guard
        x, y, yaw = pose
        p = p[np.isfinite(p).all(axis=1)]
        p = p[~((np.abs(p[:, 0]) < self.self_box[0]) & (np.abs(p[:, 1]) < self.self_box[1]))]   # the robot itself
        if not len(p):
            return
        c, s = math.cos(yaw), math.sin(yaw)
        h = p[:, 2] + g.body_height                                  # height above the ground under the robot
        a, b, inside = self.index(x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1])
        obstacle = inside & (h > g.min_height) & (h < g.max_height)
        ground = inside & (h >= -g.drop_height) & (h <= g.min_height)
        drop = inside & (h < -g.drop_height) & bool(view.drops and getattr(g, "drop_check", False))
        if view.origin is not None:
            self._clear(p, obstacle | ground, view, pose)
        n = self.n
        flat = a * n + b
        hits = np.bincount(flat[obstacle], minlength=n * n).reshape(n, n)
        fresh = (hits > 0) & (self.count <= 0)                       # a new obstacle: forget an old height band
        self.zlo[fresh], self.zhi[fresh] = np.inf, -np.inf
        np.minimum.at(self.zlo.reshape(-1), flat[obstacle], h[obstacle].astype(np.float32))
        np.maximum.at(self.zhi.reshape(-1), flat[obstacle], h[obstacle].astype(np.float32))
        self.count = np.minimum(self.count + hits, 50).astype(np.float32)
        self.seen[hits > 0] = now
        gn = np.bincount(flat[ground], minlength=n * n).reshape(n, n)
        self.hole_t[gn >= self.min_hits] = -np.inf                   # ground seen: not a hole
        if view.drops:
            dn = np.bincount(flat[drop], minlength=n * n).reshape(n, n)
            self.drop_t[dn >= self.min_hits] = now
            self.drop_t[(gn >= 2 * self.min_hits) & (dn == 0)] = -np.inf

    def _clear(self, p, use, view, pose):
        """ray casting: each ray empties the cells it passed through at a height inside their remembered obstacle"""
        g = view.guard
        o = np.asarray(view.origin, float)
        q = p[use]
        d = q - o
        reach = np.hypot(d[:, 0], d[:, 1])
        keep = reach > 0.3
        q, d, reach = q[keep], d[keep], reach[keep]
        if len(q) > self.max_clear_points:
            pick = np.linspace(0, len(q) - 1, self.max_clear_points).astype(int)
            q, d, reach = q[pick], d[pick], reach[pick]
        if not len(q) or not (self.count > 0).any():
            return
        stop = reach - self.clear_stop                               # not the last stretch: the hit is there
        step = self.res / 2
        t = np.arange(1, int(math.ceil(max(float(stop.max()), step) / step)) + 1) * step
        frac = t[None, :] / reach[:, None]
        valid = t[None, :] <= stop[:, None]
        bx, by = o[0] + frac * d[:, :1], o[1] + frac * d[:, 1:2]
        hr = (o[2] + frac * d[:, 2:3] + g.body_height)[valid]
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        a, b, inside = self.index(x + c * bx[valid] - s * by[valid], y + s * bx[valid] + c * by[valid])
        flat = (a * self.n + b)[inside]
        hr = hr[inside].astype(np.float32)
        lo, hi = self.zlo.reshape(-1)[flat], self.zhi.reshape(-1)[flat]
        passed = (self.count.reshape(-1)[flat] > 0) & (hr >= lo - self.clear_band) & (hr <= hi + self.clear_band)
        passes = np.bincount(flat[passed], minlength=self.n * self.n).reshape(self.n, self.n)
        gone = passes >= self.clear_passes
        self.count[gone] = 0
        self.zlo[gone], self.zhi[gone] = np.inf, -np.inf

    def mark_hole(self, pose, distance, half_width, length, now):
        """the lidar guard saw no ground `distance` m ahead: mark that stretch of its corridor"""
        if not self.ready:
            return
        x, y, yaw = pose
        u, v = np.meshgrid(np.arange(distance, distance + length + 1e-9, self.res / 2),
                           np.arange(-half_width, half_width + 1e-9, self.res / 2))
        c, s = math.cos(yaw), math.sin(yaw)
        a, b, inside = self.index(x + c * u - s * v, y + s * u + c * v)
        self.hole_t[a[inside], b[inside]] = now
        self._cache = None

    # ------------------------------------------------------------------------------------------ queries
    def hazards(self, now):
        """int8 grid: 0 nothing, OBSTACLE, DROP, HOLE (the worst seen and not yet cleared or forgotten)"""
        k = np.zeros((self.n, self.n), np.int8)
        k[(self.count >= self.min_hits) & (now - self.seen <= self.memory_s)] = OBSTACLE
        k[now - self.hole_t <= self.memory_s] = HOLE
        k[now - self.drop_t <= self.memory_s] = DROP
        return k

    def costmap(self, now):
        """(lethal bool grid, soft cost 0..1, distance to the nearest hazard in m) - cached per update"""
        if self._cache is not None and self._cache[0] == now:
            return self._cache[1]
        k = self.hazards(now)

        def dist(mask):
            return ndimage.distance_transform_edt(~mask) * self.res if mask.any() else np.full(mask.shape, np.inf)

        d_obs, d_edge = dist(k == OBSTACLE), dist(k >= DROP)
        lethal = (d_obs <= self.inflate) | (d_edge <= self.inflate + self.edge_margin)
        d = np.minimum(d_obs, d_edge - self.edge_margin)
        cost = np.clip((self.inflate + self.soft - d) / self.soft, 0.0, 1.0)
        out = (lethal, cost, np.minimum(d_obs, d_edge))
        self._cache = (now, out)
        return out

    def static(self, floor):
        """the floor's free grid cut to this window (outside the floor grid: not free)"""
        n = self.n
        out = np.zeros((n, n), bool)
        i0, j0 = self.i0, self.j0
        fi = slice(max(0, i0), min(floor.free.shape[0], i0 + n))
        fj = slice(max(0, j0), min(floor.free.shape[1], j0 + n))
        if fi.stop > fi.start and fj.stop > fj.start:
            out[fi.start - i0:fi.stop - i0, fj.start - j0:fj.stop - j0] = floor.free[fi, fj]
        return out

    def passable(self, floor, now):
        lethal, cost, dist = self.costmap(now)
        return self.static(floor) & ~lethal, cost, dist

    def path_clear(self, floor, points_xy, now, skip_near=None, step=None):
        """every point of the polyline (sampled every half cell) on a passable cell; points within skip_near of
        the first are not checked (the robot may stand in the margin it is leaving)"""
        pts = np.asarray(points_xy, float).reshape(-1, 2)
        if len(pts) == 0:
            return True
        step = step or self.res / 2
        dense = [pts[0]]
        for p, q in zip(pts[:-1], pts[1:]):
            k = max(1, int(math.ceil(np.linalg.norm(q - p) / step)))
            dense += [p + (q - p) * i / k for i in range(1, k + 1)]
        dense = np.array(dense)
        if skip_near:
            dense = dense[np.linalg.norm(dense - pts[0], axis=1) > skip_near]
        ok, _, _ = self.passable(floor, now)
        a, b, inside = self.index(dense[:, 0], dense[:, 1])
        return bool(ok[a[inside], b[inside]].all())

    def view(self, now, max_cells=2000):
        """for the page: hazard cells [[x, y, kind], ...] and the inflated margin cells [[x, y], ...]"""
        if not self.ready:
            return None
        k = self.hazards(now)
        lethal, _, _ = self.costmap(now)
        cells = np.argwhere(k > 0)[:max_cells]
        margin = np.argwhere(lethal & (k == 0))[:max_cells]
        cx, cy = self.centre(cells[:, 0], cells[:, 1])
        mx, my = self.centre(margin[:, 0], margin[:, 1])
        return {"floor": self.key, "resolution": self.res, "size_m": self.n * self.res,
                "origin": [round(float(v), 3) for v in self.centre(0, 0)],
                "cells": [[round(float(u), 2), round(float(v), 2), int(t)] for u, v, t in zip(cx, cy, k[k > 0][:max_cells])],
                "margin": [[round(float(u), 2), round(float(v), 2)] for u, v in zip(mx, my)],
                "kinds": {str(k_): v for k_, v in KINDS.items()}, "inflate_m": self.inflate, "memory_s": self.memory_s}


# ============================================================================================ detour planning
def _graph(ok, cost, res, weight):
    """the 8-connected grid graph of the `ok` cells (no corner cutting) as a sparse matrix"""
    n0, n1 = ok.shape
    ids = np.arange(n0 * n1).reshape(n0, n1)
    rows, cols, w = [], [], []
    for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
        a0, a1 = slice(0, n0 - di), slice(max(0, -dj), n1 - max(0, dj))
        b0, b1 = slice(di, n0), slice(max(0, dj), n1 - max(0, -dj))
        both = ok[a0, a1] & ok[b0, b1]
        if di and dj:                                               # a diagonal needs both orthogonal neighbours
            both &= ok[b0, a1] & ok[a0, b1]
        u, v = ids[a0, a1][both], ids[b0, b1][both]
        length = res * math.hypot(di, dj)
        c = length * (1.0 + weight * 0.5 * (cost.reshape(-1)[u] + cost.reshape(-1)[v]))
        rows += [u, v]
        cols += [v, u]
        w += [c, c]
    rows, cols, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
    return coo_matrix((w, (rows, cols)), shape=(n0 * n1, n0 * n1)).tocsr()


def _line_ok(ok, a, b):
    k = max(2, int(math.ceil(max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 3)) + 1)
    c = np.rint(np.linspace(a, b, k)).astype(int)
    return bool(ok[c[:, 0], c[:, 1]].all())


def plan_detour(local: LocalMap, floor, path, idx, pose, now, rejoin_after=0.3, cost_weight=3.0, escape=0.25,
                spare=0.10):
    """-> Detour, or a reason (str) why there is none.
    path: the current floor segment of the route (resampled, [[x, y, z], ...]); idx: where the robot is on it.
    The detour leaves from the robot, stays on cells that are free on the floor grid and not within the inflated
    hazards of the local map, and rejoins the route at the first free point after the blocked stretch (or later, if
    that is cheaper overall). It is planned first with `spare` m more margin than the map's inflation (so that the
    far side of the obstacle, seen only on the way past, rarely invalidates it), then, if that fails, without."""
    if not local.ready:
        return "局部地图未就绪"
    plan = None
    for extra in ((spare, 0.0) if spare > 0 else (0.0,)):
        plan = _plan(local, floor, path, idx, pose, now, rejoin_after, cost_weight, escape, extra)
        if not isinstance(plan, str):
            return plan
    return plan


def _plan(local, floor, path, idx, pose, now, rejoin_after, cost_weight, escape, extra):
    ok, cost, dist = local.passable(floor, now)
    if extra:
        ok = ok & (dist > local.inflate + extra)
    n = local.n
    sa, sb, inside = local.index(pose[0], pose[1])
    if not inside:
        return "机器人不在局部地图内"
    sa, sb = int(sa), int(sb)
    static = local.static(floor)
    # the robot may stand inside a margin (it stopped there): let it leave through cells that are not hazards
    ga, gb = np.mgrid[0:n, 0:n]
    near = np.hypot(ga - sa, gb - sb) * local.res <= escape
    ok = ok | (near & static & (dist > 0.15))
    ok[sa, sb] = True
    pts = np.asarray(path, float)[idx:]
    if len(pts) < 2:
        return "路线已到尽头"
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1))]
    pa, pb, pin = local.index(pts[:, 0], pts[:, 1])
    if not pin[0]:
        return "机器人离路线太远"
    last = int(np.argmin(pin)) if not pin.all() else len(pts)        # the route inside the window: [0, last)
    pa, pb = pa[:last], pb[:last]
    on = ok[pa, pb]
    on[0] = True
    blocked = np.flatnonzero(~on)
    if not len(blocked):
        return "局部地图里原路线没有被占（前方障碍不在路线上）"
    kb = int(blocked[0])
    after = np.flatnonzero(on[kb:]) + kb
    if not len(after):
        far = seg[last - 1]
        return f"原路线前方 {seg[kb]:.1f}–{far:.1f} m 都被占，看不到可以并回的地方"
    ke = int(after[0])
    cand = np.flatnonzero(on & (np.arange(last) >= ke) & (seg[:last] >= seg[ke] + rejoin_after))
    if not len(cand):
        cand = after
    graph = _graph(ok, cost, local.res, cost_weight)
    start = sa * n + sb
    d, pred = dijkstra(graph, indices=start, return_predecessors=True)
    cells = pa[cand] * n + pb[cand]
    total = d[cells] + (seg[cand[-1]] - seg[cand])                  # to a common point: the last candidate
    if not np.isfinite(total).any():
        return f"原路线前方 {seg[kb]:.1f} m 处被占，两侧没有足够宽的通道（需要 {2 * local.inflate:.2f} m）"
    pick = int(np.argmin(total))
    k, goal = int(cand[pick]), int(cells[pick])
    chain = [goal]
    while chain[-1] != start:
        chain.append(int(pred[chain[-1]]))
    chain = chain[::-1]
    grid = [(c // n, c % n) for c in chain]
    keep = [0]                                                       # shortcut where the straight line stays free
    while keep[-1] < len(grid) - 1:
        j = len(grid) - 1
        while j > keep[-1] + 1 and not _line_ok(ok, grid[keep[-1]], grid[j]):
            j -= 1
        keep.append(j)
    cx, cy = local.centre(np.array([grid[i][0] for i in keep]), np.array([grid[i][1] for i in keep]))
    way = np.column_stack([cx, cy])
    way[0] = pose[:2]                                                # from where the robot really is
    way[-1] = pts[k, :2]                                             # onto the route itself
    z = float(pts[k, 2])
    out = [[float(px), float(py), z] for px, py in way] + [list(map(float, p)) for p in pts[k + 1:]]
    length = float(np.linalg.norm(np.diff(way, axis=0), axis=1).sum())
    return Detour(out, len(way) - 1, length, idx + k, float(seg[k]))


# ============================================================================================ swept area
def _inside(px, py, half, margin):
    return (np.abs(px) < half[0] + margin) & (np.abs(py) < half[1] + margin)


def sweep_hazard(views, local: LocalMap | None, pose, vy, wz, now, horizon=0.5, max_angle=0.35, min_angle=0.15,
                 body=BODY_HALF, margin=0.05, min_height=None):
    """-> "" when the body rectangle (+margin) turning at wz (and/or stepping sideways at vy) for the next `horizon`
    seconds (turn clipped to [min_angle, max_angle] rad) meets nothing, else what it would hit. Looks at the current
    points of every view (with its guard's obstacle and drop rules) and at the hazards the local map remembers
    (things beside and behind the robot the lidar may not see now). Points already inside the rectangle are
    ignored (self returns; nothing can be there). min_height: count points only this high above the robot's ground
    or higher (at least the guard's own min_height): on and next to stairs the steps around the robot are not
    obstacles to a turn (2026-12-02: the robot stood 18-21 s on the landing and at the foot of the stairs, every
    turn "would hit" the steps beside it), the walls still are."""
    pts, weights = [], []                     # a point counts half, a remembered cell fully: 1 is a hit
    for v in views or ():
        if v is None or v.points is None or not len(v.points):
            continue
        p = np.asarray(v.points, float).reshape(-1, 3)
        g = v.guard
        h = p[:, 2] + g.body_height
        bad = (h > max(g.min_height, min_height or 0.0)) & (h < g.max_height)
        if v.drops and getattr(g, "drop_check", False):
            bad |= h < -g.drop_height
        q = p[bad & (np.hypot(p[:, 0], p[:, 1]) < 1.0), :2]
        if len(q) >= getattr(g, "min_points", 1):
            pts.append(q)
            weights.append(np.full(len(q), 0.5))
    if local is not None and local.ready:
        k = local.hazards(now)
        cells = np.argwhere(k > 0)
        if len(cells):
            wx, wy = local.centre(cells[:, 0], cells[:, 1])
            dx, dy = wx - pose[0], wy - pose[1]
            c, s = math.cos(pose[2]), math.sin(pose[2])
            bx, by = c * dx + s * dy, -s * dx + c * dy
            near = np.hypot(bx, by) < 1.0
            pts.append(np.column_stack([bx[near], by[near]]))
            weights.append(np.ones(int(near.sum())))
    if not pts:
        return ""
    p, w = np.vstack(pts), np.concatenate(weights)
    out = ~_inside(p[:, 0], p[:, 1], body, 0.0)
    p, w = p[out], w[out]
    if not len(p):
        return ""
    angle = math.copysign(min(max_angle, max(min_angle, abs(wz) * horizon)), wz) if abs(wz) > 1e-3 else 0.0
    shift = vy * horizon
    for f in np.linspace(0.0, 1.0, 7)[1:]:
        th, sh = angle * f, shift * f
        c, s = math.cos(th), math.sin(th)
        # the point in the frame of the body after turning by th and shifting sideways by sh
        x, y = p[:, 0], p[:, 1] - sh
        bx, by = c * x + s * y, -s * x + c * y
        hit = _inside(bx, by, body, margin)
        if w[hit].sum() >= 1.0:
            what = "原地转向" if angle else "横移"
            r = float(np.hypot(p[hit, 0], p[hit, 1]).min())
            return f"{what}会碰到 {r:.2f} m 处的障碍，暂停{what}"
    return ""
