"""Multi-floor building map and cross-floor route planning.

A building is a set of floors plus the connectors (stairs, ramps, elevators) that join them:

    floor       one 2D grid per storey (free cells + ground height), planned with the existing clearance-aware A*
                (go2_planner.Planner, reused unchanged)
    connector   a 3D centre line from a portal on the lower floor to a portal on the upper floor, e.g. the two
                flights and the landing of a switchback staircase, with the stair geometry (riser / tread)

A cross-floor route is found on a small graph: start, goal and every connector portal are nodes; portals of one
floor are joined by A* paths on that floor, the two portals of a connector by the connector itself. Dijkstra on that
graph gives the sequence "walk on F1 -> stairs S12 -> walk on F2 -> stairs S23 -> walk on F3".

Coordinates: metres, right-handed, Z up (x, y horizontal; z height); yaw is counter-clockwise from +x. This is the
frame of MuJoCo and of the Go2 odometry. (go2_planner calls its two grid axes "X/Z" for Habitat; here they are x, y.)

On disk a building is a folder: building.json (floors, connectors, robot limits) + <floor id>.npz (free, height,
and optionally walls: the obstacles a lidar sees at body height, used for relocalization).
"""

from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from go2_planner import Planner

WALKABLE_KINDS = ("stairs", "ramp")          # what a legged robot can take by itself; an elevator needs a person


def polyline_length(points):
    return float(sum(math.dist(a, b) for a, b in zip(points, points[1:])))


@dataclass
class Floor:
    id: str
    level: int                      # 1 = ground floor; only used for ordering and display
    elevation: float                # nominal height of the walking surface (m)
    free: np.ndarray                # bool [nx, ny]
    height: np.ndarray              # float [nx, ny], ground height of each cell
    origin: tuple                   # world (x, y) of cell (0, 0)
    resolution: float
    name: str = ""
    walls: np.ndarray | None = None  # bool [nx, ny]: what a lidar sees at body height (not inflated); optional
    _planner: Planner | None = field(default=None, repr=False, compare=False)

    @property
    def planner(self) -> Planner:
        if self._planner is None:
            self._planner = Planner(data={"free": self.free, "height": self.height, "origin": np.asarray(self.origin),
                                          "resolution": self.resolution})
        return self._planner

    def path(self, a, b):
        """A* on this floor from (x, y) to (x, y): list of [x, y, z]. ValueError if unreachable."""
        p = self.planner
        ca, cb = p.snap(a), p.snap(b)
        if ca == cb or math.dist(p.point(ca), p.point(cb)) < 0.3:   # Planner refuses goals closer than 30 cm
            return [self._xyz(ca), self._xyz(cb)]
        route = p.plan(list(b), start=list(a))
        return [[q[0], q[2], q[1]] for q in route["path"]]          # planner: [axis0, height, axis1]

    def _xyz(self, cell):
        x, y = self.planner.point(cell)
        return [x, y, float(self.height[cell])]

    def contains(self, xy, max_distance=0.3):
        try:
            self.planner.snap(xy, max_distance)
            return True
        except ValueError:
            return False


@dataclass
class Connector:
    id: str
    kind: str                       # "stairs" | "ramp" | "elevator"
    lower: str                      # floor id at path[0]
    upper: str                      # floor id at path[-1]
    path: list                      # [[x, y, z], ...] centre line, lower portal -> upper portal
    width: float = 1.0
    riser: float = 0.0              # stairs: step height (m)
    tread: float = 0.0              # stairs: step depth (m)
    cost_factor: float = 3.0        # a metre on the stairs costs this many metres of flat walking
    allow_up: bool = True
    allow_down: bool = True
    name: str = ""

    def portal(self, floor_id):
        if floor_id == self.lower:
            return self.path[0]
        if floor_id == self.upper:
            return self.path[-1]
        raise KeyError(floor_id)

    def traverse(self, from_floor):
        """(to_floor, path in travel direction, 'up' | 'down')"""
        if from_floor == self.lower:
            return self.upper, [list(p) for p in self.path], "up"
        return self.lower, [list(p) for p in reversed(self.path)], "down"

    @property
    def length(self):
        return polyline_length(self.path)

    @property
    def rise(self):
        return float(self.path[-1][2] - self.path[0][2])

    @property
    def max_slope_deg(self):
        best = 0.0
        for a, b in zip(self.path, self.path[1:]):
            run = math.hypot(b[0] - a[0], b[1] - a[1])
            if run > 1e-6:
                best = max(best, math.degrees(math.atan2(abs(b[2] - a[2]), run)))
        return best


@dataclass
class RobotLimits:
    """What the robot may be sent onto. Defaults follow Unitree's Go2 figures (see docs/GO2_MULTIFLOOR_*.md)."""
    max_riser: float = 0.16
    max_slope_deg: float = 40.0     # stairs, measured along the flight
    max_ramp_deg: float = 35.0      # smooth slopes; Unitree states 30 (AIR) / 40 (PRO, EDU) degrees
    min_width: float = 0.6
    kinds: tuple = WALKABLE_KINDS
    allow_down: bool = True

    def refuses(self, c: Connector, direction: str):
        if c.kind not in self.kinds:
            return f"{c.kind} 不是机器人可自行通过的连接"
        if direction == "up" and not c.allow_up or direction == "down" and not (c.allow_down and self.allow_down):
            return f"不允许{'上' if direction == 'up' else '下'}行"
        if c.kind == "stairs" and c.riser > self.max_riser + 1e-9:
            return f"踏步高 {c.riser:.2f} m 超过上限 {self.max_riser:.2f} m"
        limit = self.max_ramp_deg if c.kind == "ramp" else self.max_slope_deg
        if c.max_slope_deg > limit + 1e-9:
            return f"坡度 {c.max_slope_deg:.0f}° 超过上限 {limit:.0f}°"
        if c.width < self.min_width - 1e-9:
            return f"宽度 {c.width:.2f} m 小于下限 {self.min_width:.2f} m"
        return None


# What each simulated locomotion policy has been shown to climb (regular test stairs, see the docs). The map's own
# limits are Unitree's figures for the real robot; a simulation run plans with the policy that will walk it.
POLICY_LIMITS = {
    "moe": {"max_riser": 0.20},         # blind MoE-CTS policy: climbed 15-22 cm risers
    "rough": {},                        # Isaac height-scan policy: 15 cm, inside the default limit
}


def suggest_route(building):
    """a default start and goal: away from the stairs on the lowest floor with a usable connector, and on the
    highest floor that can be reached from there. None if no connector is usable."""
    usable = [c for c in building.connectors.values() if building.limits.refuses(c, "up") is None]

    def away(floor, portal):
        planner = floor.planner
        cells = np.argwhere(floor.free & (planner.clearance >= 0.45))
        if len(cells) == 0:
            cells = np.argwhere(floor.free)
        pos = np.asarray(floor.origin) + cells * floor.resolution
        d = np.linalg.norm(pos - np.asarray(portal[:2]), axis=1)
        for i in np.argsort(np.abs(d - 4.0))[:200]:              # about 4 m from the portal, and connected to it
            try:
                floor.path(list(portal[:2]), pos[i].tolist())
                return pos[i].tolist()
            except ValueError:
                continue
        return None

    order = {f: n for n, f in enumerate(building.floors)}
    for first in sorted(usable, key=lambda c: order[c.lower]):
        start = away(building.floors[first.lower], first.path[0])
        if start is None:
            continue
        for last in sorted(usable, key=lambda c: -order[c.upper]):
            goal = away(building.floors[last.upper], last.path[-1])
            if goal is None:
                continue
            try:
                building.plan((first.lower, start), (last.upper, goal))
            except ValueError:
                continue
            return {"start": {"floor": first.lower, "position": start}, "goal": {"floor": last.upper, "position": goal}}
    return None


class Building:
    def __init__(self, floors, connectors, limits: RobotLimits | None = None, name="", meta=None):
        self.floors = {f.id: f for f in sorted(floors, key=lambda f: f.level)}
        self.connectors = {c.id: c for c in connectors}
        self.limits = limits or RobotLimits()
        self.name, self.meta = name, dict(meta or {})
        self.policy = None
        self.cloud = None           # optional 3D point map of the building (N x 3, metres): localization on stairs
        for c in connectors:
            for fid in (c.lower, c.upper):
                if fid not in self.floors:
                    raise ValueError(f"连接 {c.id} 引用了不存在的楼层 {fid}")
                if not self.floors[fid].contains(c.portal(fid)[:2]):
                    raise ValueError(f"连接 {c.id} 在楼层 {fid} 的出入口不在可行走区域内")

    # ------------------------------------------------------------------ storage
    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        spec = json.loads((folder / "building.json").read_text())
        floors = []
        for f in spec["floors"]:
            d = np.load(folder / f"{f['id']}.npz")
            floors.append(Floor(f["id"], f["level"], f["elevation"], d["free"], d["height"], tuple(f["origin"]),
                                f["resolution"], f.get("name", ""), d["walls"] if "walls" in d else None))
        connectors = [Connector(**c) for c in spec["connectors"]]
        lim = spec.get("limits", {})
        if "kinds" in lim:
            lim["kinds"] = tuple(lim["kinds"])
        building = cls(floors, connectors, RobotLimits(**lim), spec.get("name", ""), spec.get("meta"))
        if (folder / "map3d.npz").is_file():
            building.cloud = np.load(folder / "map3d.npz")["points"].astype(np.float64)
        return building

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for f in self.floors.values():
            extra = {} if f.walls is None else {"walls": f.walls}
            np.savez_compressed(folder / f"{f.id}.npz", free=f.free, height=f.height.astype(np.float32), **extra)
        spec = {
            "name": self.name, "frame": "metres, Z up, yaw CCW from +x", "meta": self.meta,
            "floors": [{"id": f.id, "name": f.name, "level": f.level, "elevation": f.elevation,
                        "origin": list(map(float, f.origin)), "resolution": f.resolution}
                       for f in self.floors.values()],
            "connectors": [{k: v for k, v in vars(c).items()} for c in self.connectors.values()],
            "limits": {**vars(self.limits), "kinds": list(self.limits.kinds)},
        }
        (folder / "building.json").write_text(json.dumps(spec, ensure_ascii=False, indent=1))
        if self.cloud is not None:
            np.savez_compressed(folder / "map3d.npz", points=np.asarray(self.cloud, np.float32))

    def for_policy(self, policy):
        """plan with what this simulated locomotion policy can climb instead of the map's (real-robot) limits"""
        for key, value in POLICY_LIMITS.get(policy or "", {}).items():
            setattr(self.limits, key, max(getattr(self.limits, key), value))
        self.policy = policy
        return self

    # ------------------------------------------------------------------ queries
    def floor_at(self, z, tolerance=0.35):
        """floor whose walking surface is within `tolerance` of height z, else None (on a connector / unknown)"""
        best = min(self.floors.values(), key=lambda f: abs(f.elevation - z))
        return best.id if abs(best.elevation - z) <= tolerance else None

    def layout(self):
        """everything a viewer needs to draw the building"""
        return {
            "name": self.name,
            "floors": [{"id": f.id, "name": f.name, "level": f.level, "elevation": f.elevation,
                        "origin": list(map(float, f.origin)), "resolution": f.resolution, "shape": list(f.free.shape),
                        "cells": np.argwhere(f.free).tolist()} for f in self.floors.values()],
            "connectors": [{"id": c.id, "kind": c.kind, "name": c.name, "lower": c.lower, "upper": c.upper,
                            "path": c.path, "width": c.width, "riser": c.riser, "tread": c.tread,
                            "refused": {d: self.limits.refuses(c, d) for d in ("up", "down")}}
                           for c in self.connectors.values()],
            "meta": self.meta,
        }

    # ------------------------------------------------------------------ planning
    def plan(self, start, goal):
        """start, goal: (floor id, [x, y]). Returns the route (see module docstring). ValueError if there is none."""
        (sf, sxy), (gf, gxy) = start, goal
        for fid, xy, what in ((sf, sxy, "起点"), (gf, gxy, "终点")):
            if fid not in self.floors:
                raise ValueError(f"{what}楼层 {fid} 不存在")
            if not self.floors[fid].contains(xy):
                raise ValueError(f"{what}不在 {fid} 的可行走区域内")
        # graph nodes: ("S",), ("G",), (connector id, floor id)
        nodes = {("S",): (sf, list(sxy)), ("G",): (gf, list(gxy))}
        refused = {}
        for c in self.connectors.values():
            for frm, direction in ((c.lower, "up"), (c.upper, "down")):
                why = self.limits.refuses(c, direction)
                if why:
                    refused[(c.id, frm)] = why
            for fid in (c.lower, c.upper):
                nodes[(c.id, fid)] = (fid, list(c.portal(fid)[:2]))
        cache = {}

        def floor_edge(a, b):
            """lazily planned A* path between two nodes of one floor; None if not connected"""
            key = (a, b)
            if key not in cache:
                fid = nodes[a][0]
                try:
                    path = self.floors[fid].path(nodes[a][1], nodes[b][1])
                    cache[key] = (polyline_length(path), path)
                except ValueError:
                    cache[key] = None
                rev = cache[key] and (cache[key][0], cache[key][1][::-1])
                cache.setdefault((b, a), rev)
            return cache[key]

        by_floor = {}
        for n, (fid, _) in nodes.items():
            by_floor.setdefault(fid, []).append(n)
        dist, parent, queue, done = {("S",): 0.0}, {}, [(0.0, 0, ("S",))], set()
        tie = 1
        while queue:
            d, _, u = heapq.heappop(queue)
            if u in done:
                continue
            done.add(u)
            if u == ("G",):
                break
            edges = []
            for v in by_floor[nodes[u][0]]:                        # walk on this floor
                if v != u and v not in done and v != ("S",):
                    e = floor_edge(u, v)
                    if e:
                        edges.append((v, e[0], ("floor", nodes[u][0], e[1])))
            if len(u) == 2 and u not in refused:                   # take this connector from this portal
                c = self.connectors[u[0]]
                to, path, direction = c.traverse(u[1])
                edges.append(((c.id, to), c.length * c.cost_factor, ("connector", c.id, path, direction, u[1], to)))
            for v, w, how in edges:
                if d + w < dist.get(v, math.inf):
                    dist[v], parent[v] = d + w, (u, how)
                    heapq.heappush(queue, (d + w, tie, v))
                    tie += 1
        if ("G",) not in parent and not (sf == gf and ("G",) in dist):
            reasons = "；".join(f"{cid}: {why}" for (cid, _), why in sorted(refused.items()))
            raise ValueError("起点与终点之间没有机器人可走的路线" + (f"（{reasons}）" if reasons else ""))
        chain, n = [], ("G",)
        while n != ("S",):
            n, how = parent[n]
            chain.append(how)
        segments = []
        for how in reversed(chain):
            if how[0] == "floor":
                path = how[2]
                if polyline_length(path) < 1e-6 and segments:      # arrived exactly at the next portal
                    continue
                segments.append({"type": "floor", "floor": how[1], "path": path,
                                 "distance_m": polyline_length(path)})
            else:
                c = self.connectors[how[1]]
                segments.append({"type": "connector", "connector": c.id, "kind": c.kind, "direction": how[3],
                                 "from_floor": how[4], "to_floor": how[5], "path": how[2], "width": c.width,
                                 "riser": c.riser, "tread": c.tread, "distance_m": c.length,
                                 "rise_m": c.rise if how[3] == "up" else -c.rise})
        floors = [sf] + [s["to_floor"] for s in segments if s["type"] == "connector"]
        return {
            "start": {"floor": sf, "position": segments[0]["path"][0]},
            "goal": {"floor": gf, "position": segments[-1]["path"][-1]},
            "floors": floors,
            "segments": segments,
            "distance_m": float(sum(s["distance_m"] for s in segments)),
            "cost": float(dist[("G",)]),
            "climb_m": float(sum(abs(s.get("rise_m", 0.0)) for s in segments)),
        }
