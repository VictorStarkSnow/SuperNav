"""Follow a multi-floor route: pose in, velocity command out. The same code drives the simulation and the real Go2.

    route (multifloor_map.Building.plan)  ─►  RouteFollower.update(pose)  ─►  Command(vx, wz, gait, ...)
                                                        ▲                          │
                 pose: x, y, z, yaw (Z up, yaw CCW)  ───┘                          ▼
                 sim: MuJoCo base pose                      sim: velocity-tracking RL policy
                 real: Go2 odometry in the map frame        real: SportClient.Move + gait selection

Per segment of the route:
    floor       pure pursuit on the A* path (short look-ahead, slows and turns in place on corners; the look-ahead
                point is pulled back while the straight line to it is not free on that floor's grid)
    connector   first turn in place at the portal until the robot faces the stairs ("align"), then follow the stair
                centre line at stair speed with gait "stairs"; the floor changes when the far portal is reached

Which floor the robot is on comes from the route, not from the height alone: the height only has to agree with the
route (`z_error`); a disagreement larger than `z_tol` is reported as a fault and the command is zero.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, asdict

import numpy as np


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Pose:
    x: float
    y: float
    z: float            # height of the ground under the robot (body height minus standing height)
    yaw: float


@dataclass
class Command:
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    mode: str = "walk"          # align | walk | stairs | backoff | done | fault
    gait: str = "walk"          # walk | stairs: what the locomotion layer should be in
    floor: str | None = None    # floor the robot is on; None while on a connector
    segment: int = 0
    progress: float = 0.0       # 0..1 along the whole route
    z_error: float = 0.0
    message: str = ""

    def as_dict(self):
        return asdict(self)


DEFAULTS = dict(
    walk_speed=0.45, stair_speed=0.45, stair_down_speed=0.35,
    lookahead=0.4, stair_lookahead=0.5, turn_gain=2.0, max_wz=0.8,
    stop_turn=0.8,              # heading error (rad) above which the robot turns in place
    stair_stop_turn=0.5,
    align_tol=0.12,             # facing the stairs before the first step
    min_turn=0.0,               # turning in place is commanded at least this fast (rad/s): some locomotion
                                # policies ignore a small yaw command and would never finish aligning
    goal_tol=0.2, portal_tol=0.25,
    off_path=0.8,               # further than this from the path: fault
    z_tol=0.8, z_check=True,
    spacing=0.05,
    # A stall on a connector: commanded forward but moved < stall_move in stall_s. With stall_retries > 0 the robot
    # stands still for settle_s, backs off for backoff_s (longer on each retry at the same place) and tries again
    # slightly to one side; retries count per place (reset after stall_clear metres of progress). Out of retries
    # (or with 0) it is a fault.
    stall_s=2.5, stall_move=0.08, stall_retries=0, backoff_s=1.2, backoff_speed=-0.4,
    settle_s=0.8, nudge_s=1.5, nudge_speed=0.15, stall_clear=0.5,
)


def resample(path, spacing):
    """dense polyline [[x, y, z], ...] with at most `spacing` between points (horizontal distance)"""
    pts = [np.asarray(path[0], float)]
    for a, b in zip(path, path[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(1, int(math.ceil(np.linalg.norm(b[:2] - a[:2]) / spacing)))
        pts += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.array(pts)


class RouteFollower:
    def __init__(self, route, building=None, **params):
        self.p = {**DEFAULTS, **params}
        unknown = set(params) - set(DEFAULTS)
        if unknown:
            raise TypeError(f"unknown parameters: {sorted(unknown)}")
        self.route, self.building = route, building
        self.segments = route["segments"]
        self.paths = [resample(s["path"], self.p["spacing"]) for s in self.segments]
        lengths = [float(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum()) for p in self.paths]
        self.offsets = np.concatenate([[0.0], np.cumsum(lengths)])
        self.seg, self.idx = 0, 0
        self.floor = route["start"]["floor"]
        self.phase = "align" if self.segments[0]["type"] == "connector" else "follow"
        self.finished = False
        self.fault = None
        self.clock = 0.0
        self.stall_ref = None           # (time, xy) of the last progress on a connector
        self.backoff_until = None
        self.settle_until = self.nudge_until = -math.inf
        self.stall_at = None            # where the current run of stalls happened
        self.retries = 0

    # ------------------------------------------------------------------ helpers
    def _line_free(self, floor_id, a, b):
        if self.building is None:
            return True
        planner = self.building.floors[floor_id].planner
        return planner.clear_line(planner.cell(a), planner.cell(b))

    def _command(self, pose, **kw):
        seg = self.segments[self.seg]
        path = self.paths[self.seg]
        along = float(np.linalg.norm(np.diff(path[: self.idx + 1, :2], axis=0), axis=1).sum()) if self.idx else 0.0
        total = max(float(self.offsets[-1]), 1e-9)
        on_connector = seg["type"] == "connector" and self.phase == "follow"
        return Command(floor=None if on_connector else self.floor, segment=self.seg,
                       progress=min(1.0, (self.offsets[self.seg] + along) / total),
                       z_error=float(pose.z - path[self.idx, 2]),
                       gait="stairs" if seg["type"] == "connector" and seg["kind"] == "stairs" else "walk", **kw)

    def _fail(self, pose, message):
        self.fault = message
        return self._command(pose, mode="fault", message=message)

    # ------------------------------------------------------------------ main step
    def update(self, pose: Pose, now: float | None = None) -> Command:
        """`now`: seconds on any monotonic clock (simulation time in the simulator); default time.monotonic()"""
        p = self.p
        self.clock = time.monotonic() if now is None else float(now)
        if self.fault:
            return self._command(pose, mode="fault", message=self.fault)
        if self.finished:
            return self._command(pose, mode="done", message="已到达")
        seg, path = self.segments[self.seg], self.paths[self.seg]
        xy = np.array([pose.x, pose.y])
        connector = seg["type"] == "connector"

        # progress along this segment: nearest point in a forward window (never jumps to the other stair lane)
        window = path[self.idx: self.idx + 30, :2]
        near = np.linalg.norm(window - xy, axis=1)
        self.idx += int(near.argmin())
        if float(near.min()) > p["off_path"]:
            return self._fail(pose, f"偏离路线 {near.min():.2f} m")
        if p["z_check"] and abs(pose.z - path[self.idx, 2]) > p["z_tol"]:
            return self._fail(pose, f"高度与路线不符（差 {pose.z - path[self.idx, 2]:+.2f} m）")

        # end of this segment?
        last = self.seg == len(self.segments) - 1
        to_end = float(np.linalg.norm(path[-1, :2] - xy))
        if self.idx >= len(path) - 8 and to_end < (p["goal_tol"] if last else p["portal_tol"]):
            if connector:
                self.floor = seg["to_floor"]
            if last:
                self.finished = True
                return self._command(pose, mode="done", message="已到达")
            self.seg, self.idx = self.seg + 1, 0
            self.phase = "align" if self.segments[self.seg]["type"] == "connector" else "follow"
            self.stall_ref = self.backoff_until = None
            return self.update(pose, self.clock)

        if self.backoff_until is not None:
            if self.clock < self.backoff_until:
                back = 0.0 if self.clock < self.settle_until else p["backoff_speed"]
                return self._command(pose, vx=back, mode="backoff", message="卡住，后退重试")
            self.backoff_until, self.stall_ref = None, None

        if connector and self.phase == "align":
            a, b = np.asarray(seg["path"][0][:2]), np.asarray(seg["path"][1][:2])
            err = wrap(math.atan2(b[1] - a[1], b[0] - a[0]) - pose.yaw)
            if abs(err) > p["align_tol"]:
                wz = float(np.clip(err * p["turn_gain"], -p["max_wz"], p["max_wz"]))
                if abs(wz) < p["min_turn"]:
                    wz = math.copysign(p["min_turn"], err)
                return self._command(pose, mode="align", wz=wz, message="对准楼梯")
            self.phase = "follow"

        # look-ahead point
        look = p["stair_lookahead"] if connector else p["lookahead"]
        t = self.idx
        while t < len(path) - 1 and np.linalg.norm(path[t, :2] - xy) < look:
            t += 1
        if not connector:
            while t > self.idx + 1 and not self._line_free(seg["floor"], xy, path[t, :2]):
                t -= 1
        delta = path[t, :2] - xy
        err = wrap(math.atan2(delta[1], delta[0]) - pose.yaw)
        if connector:
            speed = p["stair_speed"] if seg["direction"] == "up" else p["stair_down_speed"]
            stop_turn = p["stair_stop_turn"]
        else:
            speed, stop_turn = p["walk_speed"], p["stop_turn"]
        speed *= max(0.0, math.cos(err)) ** 3
        if abs(err) > stop_turn:
            speed = 0.0
        if connector and speed > 0:
            if self.stall_ref is None or np.linalg.norm(xy - self.stall_ref[1]) > p["stall_move"]:
                self.stall_ref = (self.clock, xy)
                if self.stall_at is not None and np.linalg.norm(xy - self.stall_at) > p["stall_clear"]:
                    self.retries, self.stall_at = 0, None          # got past the place: a later stall starts afresh
            elif self.clock - self.stall_ref[0] > p["stall_s"]:
                if self.retries >= p["stall_retries"]:
                    return self._fail(pose, f"在{seg['kind']}上停滞（已重试 {self.retries} 次）")
                self.retries += 1
                self.stall_at = xy
                # stand still first (a jammed gait often frees itself), then back off; longer each time
                self.settle_until = self.clock + p["settle_s"]
                self.backoff_until = self.settle_until + p["backoff_s"] * (1 + 0.5 * (self.retries - 1))
                self.nudge_until = self.backoff_until + p["nudge_s"]
                return self._command(pose, mode="backoff", message="卡住，后退重试")
        else:
            self.stall_ref = None
        vy = 0.0
        if connector and self.clock < self.nudge_until:           # come back at it a little to one side, alternating
            vy = p["nudge_speed"] * (1 if self.retries % 2 else -1)
        return self._command(pose, vx=float(speed), vy=vy, wz=float(np.clip(err * p["turn_gain"], -p["max_wz"], p["max_wz"])),
                             mode="stairs" if connector else "walk")
