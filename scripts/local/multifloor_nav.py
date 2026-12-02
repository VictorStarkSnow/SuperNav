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
    mode: str = "walk"          # align | walk | stairs | backoff | recover | done | fault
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
    stair_off_path=None,        # the same on stairs / connectors (None: off_path). 2026-12-02 (real Go2, going up):
                                # turned on the landing between the flights, it was 0.81 m off and faulted
    z_tol=0.8, z_check=True,
    spacing=0.05,
    # A stall on a connector: commanded forward but moved < stall_move in stall_s. With stall_retries > 0 the robot
    # stands still for settle_s, backs off for backoff_s (longer on each retry at the same place) and tries again
    # slightly to one side; retries count per place (reset after stall_clear metres of progress). Out of retries
    # (or with 0) it is a fault.
    stall_s=2.5, stall_move=0.08, stall_retries=0, backoff_s=1.2, backoff_speed=-0.4,
    settle_s=0.8, nudge_s=1.5, nudge_speed=0.15, stall_clear=0.5,
    # Before those: stall_recover times per place, stand still for recover_s in mode "recover" (the robot layer
    # restarts the gait there: StopMove + BalanceStand on the real Go2) and try again with the stall timer afresh
    stall_recover=0, recover_s=2.0,
    # Turning while on the steps (the route's grade within +-step_window m above step_grade): at most step_max_wz
    # (rad/s); None: max_wz. A landing is flat, so the turn there is not limited. 2026-12-01 (real Go2, going down):
    # 0.3 rad/s of turn on the lower flight rolled the robot over in 0.3 s.
    step_max_wz=None, step_grade=0.2, step_window=0.4,
    # With step_max_wz, on the steps: a heading error above stair_stop_turn but within stair_creep_max_err (rad) walks
    # on at stair_creep (m/s) while turning instead of standing to turn (None / 0: stand and turn, as on floors);
    # and on a connector a moving robot is never commanded slower than stair_creep
    stair_creep=None, stair_creep_max_err=1.2,
    # ... and further round than stair_creep_max_err but within stair_back_max_err (rad; None: stand and turn) it backs
    # off at stair_creep while turning: walking on would carry it further off (2026-12-02, real Go2, second flight going
    # up: 0.48 m off the centre line facing the side of the flight, heading error ~75 deg; told to turn standing at
    # 0.12 rad/s it did not move for 13 s). Backing takes it away from the side and back towards the line
    stair_back_max_err=None,
    # On a landing between two flights, within landing_align (m, along the route; None: off) of the next flight's first
    # step: stop and turn on the spot (at max_wz: the landing is flat) to face along that flight (landing_align_tol rad)
    # before stepping on, so it is not left to turn on the steps at step_max_wz. 2026-12-02 (real Go2): it left the
    # landing 50 deg short of the second flight's direction and walked up it crooked, into the side
    landing_align=None, landing_align_tol=0.2,
    landing_lateral=0.35,
    # Each connector's route goes on stair_exit m (0: not) straight past its end, level, onto the next floor (as far as
    # that floor is free there), so the robot leaves the last step walking straight in the stairs gait before the floor
    # route turns it. 2026-12-02 (real Go2): within portal_tol of the top of the stairs it switched to the floor route,
    # which turned it towards the goal with its hind legs still on the last step: it stood 29 s there, tilted 10 deg,
    # not moving (and a floor has no stall check)
    stair_exit=0.0,
    # On the steps (with step_max_wz), steer along the flight itself: the look-ahead point is taken on the straight line
    # of the steps around the robot, never round a corner of the route ahead (a landing). 2026-12-02 (real Go2): on
    # the top step of the first flight the look-ahead point was already round the landing's corner, 0.3 m on; the
    # "heading error" of 37 deg cut it to stair_creep while turning, and on the last step at 0.3 m/s the Go2 froze
    stair_straight=False,       # ... only this near the flight's centre line (m): elsewhere the route still leads there
    # Down a flight: "forward" faces down the stairs; "backward" faces up them and walks backwards (vx < 0) at
    # stair_back_speed, the way Unitree's own stair mode 1 goes down (2026-12-01, to be tried on the real Go2).
    stair_down_facing="forward", stair_back_speed=0.15,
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
        self.paths = [resample(self._exit(s), self.p["spacing"]) for s in self.segments]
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
        self.recoveries = 0             # stall_recover used at this place
        self.recover_until = -math.inf
        self.steps = {}                 # segment -> per path point: on the steps (_on_steps there)
        self.landing_aligned = set()    # (segment, first step index) of flights already faced from their landing

    # ------------------------------------------------------------------ helpers
    def _exit(self, seg):
        """a connector's path, gone on stair_exit straight past its end (as far as the next floor is free)"""
        path = [list(map(float, p)) for p in seg["path"]]
        if seg["type"] != "connector" or not self.p["stair_exit"] or len(path) < 2:
            return path
        end = np.asarray(path[-1][:2])
        back = next((np.asarray(p[:2]) for p in reversed(path[:-1]) if np.linalg.norm(end - p[:2]) > 0.1), None)
        if back is None:
            return path
        u = (end - back) / np.linalg.norm(end - back)
        for d in np.arange(self.p["stair_exit"], 0.05, -0.1):
            out = end + u * d
            if self._line_free(seg["to_floor"], end, out):
                return path + [[float(out[0]), float(out[1]), path[-1][2]]]
        return path

    def hold(self):
        """the robot was not let move this step (an obstacle guard, a blind sensor, the swept-body check): what
        follows is not a stall of the gait, so the stall timer starts afresh once it may move again. (2026-11-30:
        the depth camera held the robot on the first step and the stall check, seeing no progress, faulted it.)"""
        self.stall_ref = None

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
        off_path = p["stair_off_path"] if connector and p["stair_off_path"] is not None else p["off_path"]
        if float(near.min()) > off_path:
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

        backward = connector and seg["direction"] == "down" and p["stair_down_facing"] == "backward"
        facing = math.pi if backward else 0.0          # the body faces this far from the direction of travel
        if self.clock < self.recover_until:
            return self._command(pose, mode="recover", message=f"卡住，重新站稳后再走（第 {self.recoveries} 次）")
        if self.backoff_until is not None:
            if self.clock < self.backoff_until:
                back = 0.0 if self.clock < self.settle_until else p["backoff_speed"] * (-1 if backward else 1)
                return self._command(pose, vx=back, mode="backoff", message="卡住，后退重试")
            self.backoff_until, self.stall_ref = None, None

        if connector and self.phase == "align":
            a, b = np.asarray(seg["path"][0][:2]), np.asarray(seg["path"][1][:2])
            err = wrap(math.atan2(b[1] - a[1], b[0] - a[0]) + facing - pose.yaw)
            if abs(err) > p["align_tol"]:
                wz = float(np.clip(err * p["turn_gain"], -p["max_wz"], p["max_wz"]))
                if abs(wz) < p["min_turn"]:
                    wz = math.copysign(p["min_turn"], err)
                return self._command(pose, mode="align", wz=wz, message="背对楼梯" if backward else "对准楼梯")
            self.phase = "follow"

        if connector and p["landing_align"] is not None:
            turn = self._landing_turn(pose, path, facing, backward)
            if turn is not None:
                return turn

        # look-ahead point
        look = p["stair_lookahead"] if connector else p["lookahead"]
        t = self.idx
        while t < len(path) - 1 and np.linalg.norm(path[t, :2] - xy) < look:
            t += 1
        if not connector:
            while t > self.idx + 1 and not self._line_free(seg["floor"], xy, path[t, :2]):
                t -= 1
        target = path[t, :2]
        if connector and p["stair_straight"] and p["step_max_wz"] is not None and self._on_steps(path):
            line = self._flight_line(path)
            if line is not None:
                target = path[self.idx, :2] + line * look
        delta = target - xy
        err = wrap(math.atan2(delta[1], delta[0]) + facing - pose.yaw)
        if connector:
            speed = p["stair_speed"] if seg["direction"] == "up" else \
                p["stair_back_speed"] if backward else p["stair_down_speed"]
            stop_turn = p["stair_stop_turn"]
        else:
            speed, stop_turn = p["walk_speed"], p["stop_turn"]
        top = speed
        speed *= max(0.0, math.cos(err)) ** 3
        max_wz = p["max_wz"]
        slow_turn = connector and p["step_max_wz"] is not None and self._on_steps(path)
        if slow_turn:
            max_wz = min(max_wz, p["step_max_wz"])
        if abs(err) > stop_turn:
            # on the steps, where the turn is limited to step_max_wz, turning in place does not get round: the real Go2
            # all but ignores 0.12 rad/s standing on steps (2026-12-02: 20 s, 4 degrees). Keep creeping on at
            # stair_creep while turning, so the turn is made walking; much further round than stair_creep_max_err
            # (wrong way round) it still turns in place
            creep = p["stair_creep"]
            speed = 0.0
            if slow_turn and creep:
                if abs(err) <= p["stair_creep_max_err"]:
                    speed = float(min(creep, top))
                elif p["stair_back_max_err"] is not None and abs(err) <= p["stair_back_max_err"]:
                    speed = -float(min(creep, top))          # back off while turning (see stair_back_max_err)
        elif connector and p["stair_creep"] and 0.0 < speed < min(p["stair_creep"], top):
            # nor slower than that on a connector at all (never above the connector's own speed): the Go2's gait
            # stalls on the steps when slow (2026-12-02)
            speed = float(min(p["stair_creep"], top))
        if connector and speed != 0:
            if self.stall_ref is None or np.linalg.norm(xy - self.stall_ref[1]) > p["stall_move"]:
                self.stall_ref = (self.clock, xy)
                if self.stall_at is not None and np.linalg.norm(xy - self.stall_at) > p["stall_clear"]:
                    # got past the place: a later stall starts afresh
                    self.retries, self.recoveries, self.stall_at = 0, 0, None
            elif self.clock - self.stall_ref[0] > p["stall_s"]:
                if self.recoveries < p["stall_recover"]:
                    # first ask the gait to start afresh where it stands (the locomotion layer sees mode "recover":
                    # the real Go2 gets StopMove + BalanceStand), then go on; per place, like the retries
                    self.recoveries += 1
                    self.stall_at = xy if self.stall_at is None else self.stall_at
                    self.recover_until = self.clock + p["recover_s"]
                    self.stall_ref = None
                    return self._command(pose, mode="recover", message=f"卡住，重新站稳后再走（第 {self.recoveries} 次）")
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
        return self._command(pose, vx=-float(speed) if backward else float(speed), vy=vy,
                             wz=float(np.clip(err * p["turn_gain"], -max_wz, max_wz)),
                             mode="stairs" if connector else "walk")

    def _on_steps(self, path, i=None):
        """the route around the follower's progress (or point i) climbs or falls (steps), not a flat landing"""
        i = self.idx if i is None else i
        n = max(1, int(round(self.p["step_window"] / self.p["spacing"])))
        a, b = path[max(0, i - n)], path[min(len(path) - 1, i + n)]
        run = float(np.linalg.norm(b[:2] - a[:2]))
        return run > 1e-6 and abs(float(b[2] - a[2])) / run > self.p["step_grade"]

    def _steps_of(self, path):
        """per point of this segment's path: on the steps (cached)"""
        if self.seg not in self.steps:
            self.steps[self.seg] = np.array([self._on_steps(path, i) for i in range(len(path))])
        return self.steps[self.seg]

    def _flight_line(self, path):
        """unit direction (x, y) of the flight around the follower's progress: through the step points within
        2 * step_window either side of it (a landing's corner beyond the steps does not count), or None"""
        steps = self._steps_of(path)
        n = max(1, int(round(2 * self.p["step_window"] / self.p["spacing"])))
        i0, i1 = max(0, self.idx - n), min(len(path) - 1, self.idx + n)
        on = np.flatnonzero(steps[i0: i1 + 1]) + i0
        if len(on) < 2:
            return None
        # only the run the robot is on (a landing between two runs would join two flights)
        here = int(np.searchsorted(on, self.idx))
        lo = hi = min(here, len(on) - 1)
        while lo > 0 and on[lo - 1] == on[lo] - 1:
            lo -= 1
        while hi < len(on) - 1 and on[hi + 1] == on[hi] + 1:
            hi += 1
        d = path[on[hi], :2] - path[on[lo], :2]
        norm = float(np.linalg.norm(d))
        return d / norm if norm > 0.1 else None

    def _landing_turn(self, pose, path, facing, backward):
        """on a landing (flat, with a flight before it on this connector), near the next flight's centre line
        (landing_lateral) and within landing_align of its first step: first the turn on the spot that faces along
        that flight, then (faced) the walk along its line onto the first step; None elsewhere (the route is followed
        as usual). The flight's line is measured from 0.8 to 2.0 m into it: a surveyed route may reach the first
        step at an angle (2026-12-02, site_1027_stair_office: from the landing corner to the second flight at 146 deg,
        the flight itself at 180 deg -- faced along the first 0.8 m, the robot turned to ~140 deg and walked up the
        flight crooked, into its side)."""
        p = self.p
        steps = self._steps_of(path)
        if steps[self.idx] or not steps[: self.idx].any():     # on the steps, or before the first flight
            return None
        ahead = np.flatnonzero(steps[self.idx:])
        if not len(ahead):
            return None
        j = self.idx + int(ahead[0])                           # the next flight's first step
        if float(np.linalg.norm(np.diff(path[self.idx: j + 1, :2], axis=0), axis=1).sum()) > p["landing_align"]:
            return None
        run_end = j + int(np.argmin(steps[j:])) if not steps[j:].all() else len(path)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path[j:run_end, :2], axis=0), axis=1))])
        ia = j + int(np.searchsorted(s, min(0.8, 0.4 * s[-1])))
        ib = j + int(np.searchsorted(s, min(2.0, s[-1])))
        a, b = path[ia, :2], path[max(ib, ia + 1) if ia + 1 < len(path) else ia, :2]
        if np.linalg.norm(b - a) < 1e-6:
            return None
        d = math.atan2(b[1] - a[1], b[0] - a[0])
        u = (b - a) / np.linalg.norm(b - a)
        lateral = float(u[0] * (pose.y - a[1]) - u[1] * (pose.x - a[0]))        # left of the line > 0
        if abs(lateral) > p["landing_lateral"]:
            return None                         # not at the foot of the flight yet: follow the route there
        key = (self.seg, j)
        err = wrap(d + facing - pose.yaw)
        # once faced, only a clearly larger error turns it again (no stop-go at the tolerance)
        if abs(err) > p["landing_align_tol"] * (2.0 if key in self.landing_aligned else 1.0):
            self.landing_aligned.discard(key)
            self.stall_ref = None
            wz = float(np.clip(err * p["turn_gain"], -p["max_wz"], p["max_wz"]))
            if abs(wz) < p["min_turn"]:
                wz = math.copysign(p["min_turn"], err)
            return self._command(pose, mode="align", wz=wz,
                                 message="平台上背对下一段楼梯" if backward else "平台上对准下一段楼梯")
        self.landing_aligned.add(key)
        # faced: walk along the flight's line (steering back onto it) to the first step; on the steps the route
        # is followed as usual. (Following the route's look-ahead point here would turn it back off the line.)
        seg = self.segments[self.seg]
        top = p["stair_speed"] if seg["direction"] == "up" else \
            p["stair_back_speed"] if backward else p["stair_down_speed"]
        err = wrap(d - math.atan(1.5 * lateral) + facing - pose.yaw)
        speed = top * max(0.0, math.cos(err)) ** 3
        if p["stair_creep"]:
            speed = max(speed, float(min(p["stair_creep"], top)))
        self.stall_ref = None
        return self._command(pose, mode="stairs", vx=-float(speed) if backward else float(speed),
                             wz=float(np.clip(err * p["turn_gain"], -p["max_wz"], p["max_wz"])))
