"""Local obstacle map + detour in a cheap kinematic simulation (no MuJoCo): the real Navigator (SafetyGate, lidar
ObstacleGuard, LocalMap, detours) drives a point robot that does what it is told with a short lag, and an emulated L1
lidar ray-casts boxes and walking people that are NOT in the floor map.

    python scripts/local/go2_detour_sim.py                     # all cases, a table of the numbers
    python scripts/local/go2_detour_sim.py box narrow_gap      # some
    python scripts/local/go2_detour_sim.py box --plot out.png  # and a picture (matplotlib)

Cases:
    box            a 0.5 m box on the route in a 2.4 m corridor: go around, rejoin the route
    person_leaves  a person stands in a 1.6 m corridor (no room to pass): wait, report 路被堵; the person walks off
                   through a side door: no ghost left in the local map, the robot walks on
    crossing       a person crosses a 2.4 m corridor in front of the robot: stop briefly, no detour
    narrow_gap     two boxes leave a 0.5 m gap (the 0.31 m wide Go2 would fit, the 0.70 m margin does not): never
                   squeeze through, wait and report 路被堵
    slalom         two boxes on alternate sides: two detours, each rejoining the route

Measured: arrival (true position), minimum clearance of the 0.70 x 0.31 m body to the unmapped obstacles and to the
walls, time held by an obstacle, time 路被堵 was reported, detours, the largest distance from the route after the last
rejoin, and violations: a forward command sent while an independent ObstacleGuard on the same scan says stop, or a
turn sent while the navigator's sweep check said blocked.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from go2_lidar import ObstacleGuard, level  # noqa: E402
from go2_multifloor_real import Navigator, RobotState, SafetyGate  # noqa: E402
from multifloor_map import Building, Floor  # noqa: E402
from multifloor_nav import wrap  # noqa: E402

RES = 0.1
BASE_HEIGHT = 0.37          # cloud_base origin above the ground (the real robot's --lidar-height)
SENSOR = (0.28, 0.0, -0.05)  # the L1 in that frame
BODY = (0.35, 0.155)


@dataclass
class Box:
    x0: float
    x1: float
    y0: float
    y1: float
    z1: float = 1.0
    z0: float = 0.0


@dataclass
class Person:
    """a vertical cylinder; waypoints [(t, x, y), ...], linear in between, standing before / after"""
    track: list
    radius: float = 0.22
    height: float = 1.7

    def at(self, t):
        tr = self.track
        if t <= tr[0][0]:
            return tr[0][1:]
        for (t0, x0, y0), (t1, x1, y1) in zip(tr, tr[1:]):
            if t <= t1:
                w = (t - t0) / max(1e-9, t1 - t0)
                return x0 + w * (x1 - x0), y0 + w * (y1 - y0)
        return tr[-1][1:]


@dataclass
class World:
    walls: list                                  # in the floor map
    boxes: list = field(default_factory=list)    # not in the map
    people: list = field(default_factory=list)   # not in the map
    origin: tuple = (-0.5, -2.5)
    size: tuple = (14.5, 10.0)

    def floor(self):
        nx, ny = int(round(self.size[0] / RES)) + 1, int(round(self.size[1] / RES)) + 1
        xs, ys = np.meshgrid(self.origin[0] + np.arange(nx) * RES, self.origin[1] + np.arange(ny) * RES, indexing="ij")
        occ = np.zeros((nx, ny), bool)
        for w in self.walls:
            occ |= (xs >= w.x0 - 1e-9) & (xs <= w.x1 + 1e-9) & (ys >= w.y0 - 1e-9) & (ys <= w.y1 + 1e-9)
        inside = np.zeros_like(occ)
        inside[1:-1, 1:-1] = True
        free = (distance_transform_edt(~occ) * RES > 0.25) & inside & self.enclosed(occ)
        return Floor("F1", 1, 0.0, free, np.zeros(free.shape, np.float32), self.origin, RES, "走廊", occ)

    @staticmethod
    def enclosed(occ):
        from scipy.ndimage import label
        lab, _ = label(~occ)
        outside = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}
        return ~np.isin(lab, list(outside))

    def building(self):
        return Building([self.floor()], [], name="detour-sim")

    def solids(self, t):
        """(boxes [N, 6], cylinders [M, 4: x, y, r, h]) at time t"""
        boxes = np.array([[b.x0, b.x1, b.y0, b.y1, b.z0, b.z1] for b in self.walls + self.boxes], float)
        cyl = np.array([[*p.at(t), p.radius, p.height] for p in self.people], float).reshape(-1, 4)
        return boxes, cyl


def corridor(length, width, doors=()):
    """walls of a corridor x in [0, length], y in [0, width]; doors: (x0, x1, side 'S'|'N', depth) side rooms"""
    t = 0.1
    walls = [Box(-t, 0, -t, width + t), Box(length, length + t, -t, width + t)]
    for side, y0 in (("S", -t), ("N", width)):
        cuts = sorted((d[0], d[1], d[3]) for d in doors if d[2] == side)
        x = -t
        for x0, x1, depth in cuts:
            walls.append(Box(x, x0, y0, y0 + t))
            yy = (-depth, 0.0) if side == "S" else (width, width + depth)
            walls += [Box(x0 - t, x0, yy[0] - t, yy[1] + t), Box(x1, x1 + t, yy[0] - t, yy[1] + t),
                      Box(x0, x1, yy[0] - t, yy[0]) if side == "S" else Box(x0, x1, yy[1], yy[1] + t)]
            x = x1
        walls.append(Box(x, length + t, y0, y0 + t))
    return walls


# ============================================================================================ lidar and robot
def lidar_rays(az_step=2.0, el=(-55.0, 35.0), el_step=3.0, rear_blind=45.0):
    """unit directions in the levelled body frame: the L1 on the head sees ahead and to the sides, not behind
    (the body), down to ~0.25 m in front of the base"""
    az = np.radians(np.arange(-180 + rear_blind, 180 - rear_blind + 1e-9, az_step))
    elv = np.radians(np.arange(el[0], el[1] + 1e-9, el_step))
    a, e = np.meshgrid(az, elv)
    return np.column_stack([(np.cos(e) * np.cos(a)).ravel(), (np.cos(e) * np.sin(a)).ravel(), np.sin(e).ravel()])


RAYS = lidar_rays()


def cast(world, t, x, y, yaw, noise=0.01, max_range=8.0, rng=None):
    """the lidar's points in the levelled body frame (base origin, ground at z = -BASE_HEIGHT)"""
    c, s = math.cos(yaw), math.sin(yaw)
    o = np.array([x + c * SENSOR[0] - s * SENSOR[1], y + s * SENSOR[0] + c * SENSOR[1], BASE_HEIGHT + SENSOR[2]])
    d = RAYS @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])      # rotate the rays by yaw
    best = np.full(len(d), max_range)
    down = d[:, 2] < -1e-6
    best[down] = np.minimum(best[down], -o[2] / d[down, 2])                # the ground
    boxes, cyl = world.solids(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
        for b in boxes:                                                    # slab test
            t0 = (b[[0, 2, 4]] - o) * inv
            t1 = (b[[1, 3, 5]] - o) * inv
            near = np.nanmax(np.minimum(t0, t1), axis=1)
            far = np.nanmin(np.maximum(t0, t1), axis=1)
            hit = (far >= near) & (near > 0.05)
            best[hit] = np.minimum(best[hit], near[hit])
    for cx, cy, r, h in cyl:
        dx, dy = d[:, 0], d[:, 1]
        fx, fy = o[0] - cx, o[1] - cy
        a = dx * dx + dy * dy
        b = 2 * (fx * dx + fy * dy)
        cc = fx * fx + fy * fy - r * r
        disc = b * b - 4 * a * cc
        ok = (disc >= 0) & (a > 1e-9)
        tt = np.where(ok, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * np.maximum(a, 1e-9)), np.inf)
        z = o[2] + tt * d[:, 2]
        hit = ok & (tt > 0.05) & (z >= 0) & (z <= h)
        best[hit] = np.minimum(best[hit], tt[hit])
    keep = best < max_range - 1e-6
    pts = o + best[keep, None] * d[keep]
    if rng is not None and noise:
        pts = pts + rng.normal(0, noise, pts.shape)
    body = pts - [x, y, BASE_HEIGHT]
    return body @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])   # world -> levelled body (rotate by -yaw)


class KinematicGo2:
    """does what it is told with a first-order lag (tau); odometry = the truth (the subject here is the obstacles)"""

    def __init__(self, world, x, y, yaw, tau=0.15, seed=0):
        self.world, self.x, self.y, self.yaw, self.tau = world, x, y, yaw, tau
        self.v = np.zeros(3)
        self.cmd = (0.0, 0.0, 0.0)
        self.t = 0.0
        self.rng = np.random.default_rng(seed)
        self._scan = None

    def read(self):
        return RobotState(self.t, (self.x, self.y, 0.31), (0.0, 0.0, self.yaw), 100, 0, 0.32, 80)

    def move(self, vx, vy, wz):
        self.cmd = (vx, vy, wz)

    def stop(self):
        self.cmd = (0.0, 0.0, 0.0)

    def set_gait(self, name):
        pass

    def scan(self, state=None, window=1.0):
        if self._scan is None or self._scan[1] != self.t:
            self._scan = (cast(self.world, self.t, self.x, self.y, self.yaw, rng=self.rng), self.t)
        return self._scan

    def advance(self, dt, nav=None):
        self.v += (np.asarray(self.cmd) - self.v) * min(1.0, dt / self.tau)
        vx, vy, wz = self.v
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.x += (c * vx - s * vy) * dt
        self.y += (s * vx + c * vy) * dt
        self.yaw = wrap(self.yaw + wz * dt)
        self.t += dt


# ============================================================================================ geometry for scoring
def body_outline(x, y, yaw, step=0.02):
    hx, hy = BODY
    u = np.r_[np.arange(-hx, hx, step), np.full(int(2 * hy / step), hx), np.arange(hx, -hx, -step),
              np.full(int(2 * hy / step), -hx)]
    v = np.r_[np.full(int(2 * hx / step), -hy), np.arange(-hy, hy, step), np.full(int(2 * hx / step), hy),
              np.arange(hy, -hy, -step)]
    n = min(len(u), len(v))
    u, v = u[:n], v[:n]
    c, s = math.cos(yaw), math.sin(yaw)
    return np.column_stack([x + c * u - s * v, y + s * u + c * v])


def clearance(points, boxes=(), people=(), t=0.0):
    """smallest distance from the outline points to any box (2D) or person; negative inside"""
    best = math.inf
    for b in boxes:
        dx = np.maximum(np.maximum(b.x0 - points[:, 0], points[:, 0] - b.x1), 0)
        dy = np.maximum(np.maximum(b.y0 - points[:, 1], points[:, 1] - b.y1), 0)
        inside = (points[:, 0] > b.x0) & (points[:, 0] < b.x1) & (points[:, 1] > b.y0) & (points[:, 1] < b.y1)
        d = np.where(inside, -0.01, np.hypot(dx, dy))
        best = min(best, float(d.min()))
    for p in people:
        px, py = p.at(t)
        best = min(best, float((np.hypot(points[:, 0] - px, points[:, 1] - py) - p.radius).min()))
    return best


def route_distance(route, x, y):
    pts = np.vstack([np.asarray(s["path"], float)[:, :2] for s in route["segments"] if s["type"] == "floor"])
    a, b = pts[:-1], pts[1:]
    ab = b - a
    w = np.clip(((np.array([x, y]) - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    return float(np.linalg.norm(a + w[:, None] * ab - [x, y], axis=1).min())


# ============================================================================================ cases
def case_world(name):
    """-> (world, start (x, y, yaw), goal (x, y), max seconds, ghost check (x, y, after t) or None)"""
    if name == "box":
        w = World(corridor(12.0, 2.4), boxes=[Box(5.75, 6.25, 0.95, 1.45, 0.5)])
        return w, (0.8, 1.2, 0.0), (11.2, 1.2), 90.0, None
    if name == "person_leaves":
        # stands in the middle of a 1.6 m corridor until t = 16 s, then leaves through a side door
        p = Person([(0.0, 5.6, 0.8), (16.0, 5.6, 0.8), (17.2, 6.7, 0.8), (21.0, 6.7, 4.2)])
        w = World(corridor(12.0, 1.6, doors=[(6.0, 7.4, "N", 3.0)]), people=[p])
        return w, (0.8, 0.8, 0.0), (11.2, 0.8), 90.0, (5.6, 0.8, 18.5)
    if name == "crossing":
        p = Person([(0.0, 5.6, -1.6), (7.5, 5.6, -1.6), (12.7, 5.6, 3.6)])          # 1.0 m/s across
        w = World(corridor(12.0, 2.4, doors=[(5.0, 6.2, "S", 1.8), (5.0, 6.2, "N", 1.6)]), people=[p])
        return w, (0.8, 1.2, 0.0), (11.2, 1.2), 90.0, None
    if name == "narrow_gap":
        w = World(corridor(12.0, 2.4), boxes=[Box(5.8, 6.2, 0.0, 0.95, 0.6), Box(5.8, 6.2, 1.45, 2.4, 0.6)])
        return w, (0.8, 1.2, 0.0), (11.2, 1.2), 40.0, None
    if name == "slalom":
        w = World(corridor(13.0, 2.4), boxes=[Box(4.0, 4.5, 1.1, 1.6, 0.5), Box(8.5, 9.0, 0.8, 1.3, 0.5)])
        return w, (0.8, 1.2, 0.0), (12.2, 1.2), 120.0, None
    raise KeyError(name)


CASES = ("box", "person_leaves", "crossing", "narrow_gap", "slalom")


def run_case(name, dt=0.05, nav_options=None, keep_trace=False):
    world, start, goal, limit, ghost = case_world(name)
    building = world.building()
    robot = KinematicGo2(world, *start)
    gate = SafetyGate(allow_walk=True)
    gate.arm()
    nav = Navigator(robot, building, ("F1", list(start[:2]), start[2]), ("F1", list(goal)), gate, clock=lambda: robot.t,
                    relocalize=False, guard=ObstacleGuard(body_height=BASE_HEIGHT), body_height=BASE_HEIGHT,
                    **(nav_options or {}))
    route = nav.route
    referee = ObstacleGuard(body_height=BASE_HEIGHT)               # independent of the navigator's guard
    m = {"case": name, "held_s": 0.0, "blocked_s": 0.0, "violations": 0, "sweep_violations": 0,
         "min_clear_obstacle": math.inf, "min_clear_wall": math.inf, "ghost_cells": None, "notes": [],
         "max_off_route_after_rejoin": 0.0, "max_x": start[0]}
    trace, last_rejoin = [], None
    while robot.t < limit and not nav.finished():
        out = nav.step()
        sent = out.get("sent", [0.0, 0.0, 0.0])
        scan = robot.scan()
        ref = referee.check(level(scan[0], 0.0, 0.0), 0.0, curvature=sent[2] / sent[0] if sent[0] > 0.05 else 0.0)
        if ref.state in ("stop", "blind") and sent[0] > 0:
            m["violations"] += 1
        if out.get("sweep") and (sent[1] or sent[2]):
            m["sweep_violations"] += 1
        wanted = out.get("wanted", [0.0, 0.0, 0.0])
        if wanted[0] > 0 and sent[0] == 0 and "obstacle" in out:
            m["held_s"] += dt
        if out.get("blocked"):
            m["blocked_s"] += dt
        for text in nav.take_notes():
            m["notes"].append(f"{robot.t:5.1f}s {text}")
            if "回到原路线" in text:
                last_rejoin = robot.t
        outline = body_outline(robot.x, robot.y, robot.yaw)
        m["min_clear_obstacle"] = min(m["min_clear_obstacle"], clearance(outline, world.boxes, world.people, robot.t))
        m["min_clear_wall"] = min(m["min_clear_wall"], clearance(outline, world.walls))
        m["max_x"] = max(m["max_x"], robot.x)
        if last_rejoin is not None and nav.detour is None:
            m["max_off_route_after_rejoin"] = max(m["max_off_route_after_rejoin"], route_distance(route, robot.x, robot.y))
        if ghost is not None and m["ghost_cells"] is None and robot.t >= ghost[2] and nav.local is not None:
            k = nav.local.hazards(robot.t)
            cells = np.argwhere(k > 0)
            if len(cells):
                cx, cy = nav.local.centre(cells[:, 0], cells[:, 1])
                m["ghost_cells"] = int((np.hypot(cx - ghost[0], cy - ghost[1]) < 0.4).sum())
            else:
                m["ghost_cells"] = 0
        if keep_trace:
            trace.append((robot.t, robot.x, robot.y, robot.yaw, out.get("detour"), out.get("blocked", "")))
        robot.advance(dt)
    f = nav.follower
    m.update(arrived=bool(f and f.finished), time_s=round(robot.t, 2), detours=nav.detours,
             goal_error=round(math.hypot(robot.x - goal[0], robot.y - goal[1]), 3),
             fault=f.fault if f else None)
    for k in ("held_s", "blocked_s", "min_clear_obstacle", "min_clear_wall", "max_off_route_after_rejoin", "max_x"):
        m[k] = round(float(m[k]), 3)
    if keep_trace:
        m["trace"], m["world"], m["route"], m["nav"] = trace, world, route, nav
    return m


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(results), 1, figsize=(10, 2.6 * len(results)))
    for ax, r in zip(np.atleast_1d(axes), results):
        w = r["world"]
        for b in w.walls:
            ax.add_patch(plt.Rectangle((b.x0, b.y0), b.x1 - b.x0, b.y1 - b.y0, color="#5d6b70"))
        for b in w.boxes:
            ax.add_patch(plt.Rectangle((b.x0, b.y0), b.x1 - b.x0, b.y1 - b.y0, color="#d9534f"))
        for p in w.people:
            xy = np.array([p.at(t) for t in np.arange(0, r["time_s"], 0.5)])
            ax.plot(xy[:, 0], xy[:, 1], ":", color="#d9534f")
        for s in r["route"]["segments"]:
            pts = np.asarray(s["path"])
            ax.plot(pts[:, 0], pts[:, 1], "--", color="#2f7fe0", lw=1)
        tr = np.array([(x, y) for _, x, y, *_ in r["trace"]])
        ax.plot(tr[:, 0], tr[:, 1], color="#ff5a4f", lw=1.5)
        ax.set_aspect("equal")
        ax.set_title(f"{r['case']}: arrived={r['arrived']} detours={r['detours']} "
                     f"clear={r['min_clear_obstacle']:.2f} m blocked={r['blocked_s']:.1f} s", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("cases", nargs="*", default=list(CASES))
    p.add_argument("--plot", type=Path, help="save a picture of the runs (matplotlib)")
    p.add_argument("--notes", action="store_true", help="print the navigator's messages")
    a = p.parse_args()
    results = [run_case(c, keep_trace=bool(a.plot)) for c in a.cases]
    head = ("case", "arrived", "time_s", "detours", "held_s", "blocked_s", "min_clear_obstacle", "min_clear_wall",
            "max_off_route_after_rejoin", "violations", "sweep_violations", "ghost_cells", "max_x")
    print(" | ".join(head))
    for r in results:
        print(" | ".join(str(r[k]) for k in head))
        if a.notes:
            for n in r["notes"]:
                print("   ", n)
    if a.plot:
        plot(results, a.plot)
        print("图：", a.plot)


if __name__ == "__main__":
    main()
