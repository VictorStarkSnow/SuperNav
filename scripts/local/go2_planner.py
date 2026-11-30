"""Clearance-aware A* in the measured floor map. Public coordinates are Habitat X/Z."""

from pathlib import Path
import heapq, math
import numpy as np
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[2]


class Planner:
    def __init__(self, obstacles=(), data=None):
        # `data` lets other maps (e.g. one floor of a multi-floor building) reuse this planner.
        d = np.load(ROOT / "data/go2/map.npz") if data is None else data
        self.raw = np.asarray(d["free"], dtype=bool)
        self.h = np.asarray(d["height"])
        self.origin = np.asarray(d["origin"], dtype=float)
        self.res = float(d["resolution"])
        self.start = np.asarray(d["start"]) if "start" in d else None
        self.default_goal = np.asarray(d["goal"]) if "goal" in d else None
        self.obstacles = list(obstacles)
        # Source NavMesh erodes 0.20m radius (0.40m transverse footprint).
        # Prefer clearance through cost; narrow connections need physical validation.
        self.clearance = distance_transform_edt(self.raw) * self.res
        self.free = self.raw.copy()
        xx, zz = np.meshgrid(
            self.origin[0] + np.arange(self.raw.shape[0]) * self.res,
            self.origin[1] + np.arange(self.raw.shape[1]) * self.res,
            indexing="ij",
        )
        for ob in self.obstacles:
            x, z = ob["center"]
            sx, sz = ob.get("size", [0.4, 0.4])
            dx = np.maximum(abs(xx - x) - sx / 2, 0)
            dz = np.maximum(abs(zz - z) - sz / 2, 0)
            self.free &= np.hypot(dx, dz) > 0.38
        self.distance = distance_transform_edt(self.free) * self.res

    def cell(self, p):
        return tuple(np.rint((np.asarray(p) - self.origin) / self.res).astype(int))

    def point(self, c):
        return (self.origin + np.array(c) * self.res).tolist()

    def snap(self, p, max_distance=0.3):
        cells = np.argwhere(self.free)
        xy = self.origin + cells * self.res
        ds = np.linalg.norm(xy - np.array(p), axis=1)
        i = ds.argmin()
        if ds[i] > max_distance:
            raise ValueError("目标离 Go2 安全可行走区域太远；请选择绿色区域")
        return tuple(cells[i])

    def clear_line(self, a, b):
        cells = np.rint(
            np.linspace(a, b, max(2, int(np.linalg.norm(np.array(b) - a) * 3) + 1))
        ).astype(int)
        if (cells < 0).any() or (cells >= np.array(self.free.shape)).any():
            return False
        return bool(np.all(self.free[cells[:, 0], cells[:, 1]]))

    def plan(self, goal, start=None):
        start = self.start[[0, 2]] if start is None else np.asarray(start)
        sc = self.snap(start)
        gc = self.snap(goal)
        if np.linalg.norm(np.array(self.point(gc)) - self.point(sc)) < 0.3:
            raise ValueError("目标距起点至少 30 cm")
        queue = [(0, sc)]
        cost = {sc: 0}
        parent = {}
        visited = set()
        found = False
        while queue:
            _, u = heapq.heappop(queue)
            if u in visited:
                continue
            visited.add(u)
            if u == gc:
                found = True
                break
            for di, dj in (
                (1, 0),
                (-1, 0),
                (0, 1),
                (0, -1),
                (1, 1),
                (1, -1),
                (-1, 1),
                (-1, -1),
            ):
                v = (u[0] + di, u[1] + dj)
                if (
                    not (
                        0 <= v[0] < self.free.shape[0]
                        and 0 <= v[1] < self.free.shape[1]
                    )
                    or not self.free[v]
                ):
                    continue
                if (
                    di
                    and dj
                    and (
                        not self.free[u[0] + di, u[1]] or not self.free[u[0], u[1] + dj]
                    )
                ):
                    continue
                step = math.hypot(di, dj) * (
                    1 + 0.18 / max(self.distance[v], 0.05) ** 2
                )
                c = cost[u] + step
                if c < cost.get(v, float("inf")):
                    cost[v] = c
                    parent[v] = u
                    heapq.heappush(queue, (c + math.dist(v, gc), v))
        if not found:
            raise ValueError("机器人安全尺寸下，起点与终点不连通或被障碍物封堵")
        cells = [gc]
        while cells[-1] != sc:
            cells.append(parent[cells[-1]])
        cells.reverse()
        # Keep dense center-biased path. Pure pursuit follows it without corner cutting.
        path = [
            [*(self.point(c)[:1]), float(self.h[c]), self.point(c)[1]] for c in cells
        ]
        distance = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
        return {
            "start": path[0],
            "goal": path[-1],
            "path": path,
            "distance_m": distance,
            "obstacles": self.obstacles,
            "clearance_radius_m": 0.20,
        }

    def layout(self):
        cells = np.argwhere(self.free)
        return {
            "origin": self.origin.tolist(),
            "resolution": self.res,
            "cells": cells.tolist(),
            "bounds": [
                self.origin.tolist(),
                (self.origin + np.array(self.free.shape) * self.res).tolist(),
            ],
            "start": self.start.tolist(),
            "default_goal": self.default_goal.tolist(),
            "obstacles": self.obstacles,
        }
