"""Lidar processing for the Go2 (numpy only, no SDK): shared by the real robot, its recordings and the simulation.

    CloudBuffer     the last second of lidar clouds, each placed with the odometry pose *at the time it was taken*
                    (interpolated; the message stamp on the robot clock, or the arrival time when stamps are missing
                    or do not line up), then expressed in the body frame of the robot now. Several clouds together
                    see more wall than one, and the robot may move or turn between them.
    ObstacleGuard   is there something in front of the robot that is not ground? On flat floors the ground is the
                    floor; on stairs it is a plane tilted by the stair's grade, and the step edges are ignored.
    horizontal_slice  the 2D scan the scan matcher wants: points at wall height, levelled with roll and pitch.

Frames: body = x forward, y left, z up, at the base. "Levelled" body frame = rotated by roll and pitch so that z is
vertical (yaw unchanged).
"""

from __future__ import annotations

import bisect
import math
from collections import deque
from dataclasses import dataclass

import numpy as np


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rotation(roll, pitch, yaw=0.0):
    """body -> world rotation for roll, pitch, yaw (ZYX)"""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def level(points_body, roll, pitch):
    """body-frame points -> levelled body frame"""
    return np.asarray(points_body, float).reshape(-1, 3) @ rotation(roll, pitch).T


def horizontal_slice(points_body, roll, pitch, body_height=0.30, band=(0.25, 0.6), max_range=10.0):
    """3D lidar points in the body frame -> the 2D scan the matcher wants: level them with the IMU roll/pitch and
    keep those whose height above the floor is inside `band` (walls, not the floor and not the ceiling)."""
    p = level(points_body, roll, pitch)
    h = p[:, 2] + body_height
    r = np.hypot(p[:, 0], p[:, 1])
    return p[(h > band[0]) & (h < band[1]) & (r > 0.3) & (r < max_range), :2]


def voxel_downsample(points, size):
    """one point per `size` voxel (the first one met), so that dense close-range returns do not outvote the rest"""
    points = np.asarray(points, float)
    if points.ndim == 1:
        points = points.reshape(-1, 3)
    if len(points) == 0 or size <= 0:
        return points
    return points[voxel_first_index(points, size)]


def voxel_first_index(points, size):
    """indices (ascending) of the first point met in every `size` voxel. The three voxel coordinates are packed
    into one int64 key (21 bits each: +-1M voxels, +-52 km at 5 cm), so np.unique works on a 1-D array: the same
    answer as np.unique(..., axis=0), several times faster (2026-11-27, Orin NX: the lidar callback's main cost)."""
    v = np.floor(np.asarray(points, float) / size).astype(np.int64) + (1 << 20)
    if len(v) and (v.min() < 0 or v.max() >= 1 << 21):            # out of the packable range: the slow way
        _, first = np.unique(v, axis=0, return_index=True)
        return np.sort(first)
    key = (v[:, 0] << 42) | (v[:, 1] << 21) | v[:, 2]
    _, first = np.unique(key, return_index=True)
    return np.sort(first)


# ================================================================================================ cloud buffer
class CloudBuffer:
    """Recent clouds in the odometry frame. Feed it odometry and clouds as they arrive; ask for points at a pose.

    Every sample carries two times: the robot's own stamp (message header) and the local arrival time
    (time.monotonic()). A cloud is placed with the odometry interpolated at its robot stamp when the odometry history
    covers that stamp; otherwise (no stamps, or the lidar clock does not match the odometry clock) with the
    odometry at its arrival time, which is late by the transport latency. `stats` counts which one was used."""

    def __init__(self, window=4.0, history=6.0, voxel=0.05, max_gap=0.15):
        self.window, self.history, self.voxel, self.max_gap = window, history, voxel, max_gap
        self.odom = deque()                  # (robot_t, local_t, position[3], rpy[3])
        self.clouds = deque()                # (local_t, points in the odometry frame)
        self.stats = {"clouds": 0, "robot_clock": 0, "local_clock": 0, "dropped": 0, "clock_offset": None}

    def add_odometry(self, robot_t, local_t, position, rpy):
        if self.odom and local_t < self.odom[-1][1]:
            return                                              # out of order: ignore
        self.odom.append((robot_t, float(local_t), np.asarray(position, float), np.asarray(rpy, float)))
        while self.odom and self.odom[0][1] < local_t - self.history:
            self.odom.popleft()

    def _pose_at(self, t, key):
        if not self.odom or t is None:
            return None
        times = [o[key] for o in self.odom]
        if key == 0 and (any(v is None or v <= 0 for v in (times[0], times[-1])) or times[-1] < times[0]):
            return None
        if t < times[0] - self.max_gap or t > times[-1] + self.max_gap:
            return None
        i = bisect.bisect_left(times, t)
        if i <= 0:
            return self.odom[0][2], self.odom[0][3]
        if i >= len(times):
            return self.odom[-1][2], self.odom[-1][3]               # no extrapolation past the newest sample
        a, b = self.odom[i - 1], self.odom[i]
        span = times[i] - times[i - 1]
        w = 0.0 if span <= 0 else (t - times[i - 1]) / span
        rpy = np.array([a[3][k] + w * wrap(b[3][k] - a[3][k]) for k in range(3)])
        return a[2] + w * (b[2] - a[2]), rpy

    def add_cloud(self, robot_t, local_t, points_body, frame="body"):
        """-> True if the cloud was placed. frame "odom": the points are already in the odometry frame."""
        if frame == "odom":
            pts = voxel_downsample(np.asarray(points_body, float).reshape(-1, 3), self.voxel)
            self.clouds.append((float(local_t), pts))
            while self.clouds and self.clouds[0][0] < local_t - self.window:
                self.clouds.popleft()
            self.stats["clouds"] += 1
            return True
        pose = self._pose_at(robot_t, 0) if robot_t else None
        used = "robot_clock"
        if pose is None:
            pose, used = self._pose_at(local_t, 1), "local_clock"
        if pose is None:
            self.stats["dropped"] += 1
            return False
        if robot_t and self.odom and self.odom[-1][0]:
            self.stats["clock_offset"] = float(local_t - robot_t)    # arrival minus stamp: latency + clock offset
        position, rpy = pose
        pts = voxel_downsample(np.asarray(points_body, float).reshape(-1, 3), self.voxel)
        self.clouds.append((float(local_t), pts @ rotation(*rpy).T + position))
        while self.clouds and self.clouds[0][0] < local_t - self.window:
            self.clouds.popleft()
        self.stats["clouds"] += 1
        self.stats[used] += 1
        return True

    def points(self, position, rpy, window=1.0):
        """-> (the clouds of the last `window` seconds in the body frame of the robot at this odometry pose,
        newest arrival time). A longer window sees more (turn on the spot to see all around) but odometry drift
        accumulates in it."""
        if not self.clouds:
            return None
        newest = self.clouds[-1][0]
        pts = np.vstack([c[1] for c in self.clouds if c[0] >= newest - window])
        return (pts - np.asarray(position, float)) @ rotation(*rpy), self.clouds[-1][0]


# ================================================================================================ obstacle guard
def arc_coordinates(x, y, curvature):
    """(distance along, offset to the left of) the circular arc that starts at the robot heading along +x"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if abs(curvature) < 1e-3:
        return x, y
    sign = 1.0 if curvature > 0 else -1.0
    r = 1.0 / abs(curvature)
    y = y * sign                                                 # a right turn is a mirrored left turn
    phi = np.arctan2(x, r - y)                                   # angle swept from the robot around the centre (0, r)
    s = np.where(phi >= 0, r * phi, -1.0)                        # behind the robot: not on the way
    return s, sign * (r - np.hypot(x, r - y))
@dataclass
class Obstacle:
    state: str              # clear | slow | stop | blind
    distance: float = math.inf
    points: int = 0
    message: str = ""
    kind: str = ""          # obstacle | drop (ground lower than expected) | hole (no ground seen)
    stop_at: float = 0.0    # the distance at which this kind of hazard stops the robot
    source: str = ""        # lidar | depth (set by the navigator)
    lateral: float = 0.0    # obstacles: where across the corridor the nearest points are (m, left > 0, body frame)


@dataclass
class ObstacleGuard:
    """A corridor ahead of the robot. Obstacles: points above the ground it is about to walk on and below its own
    height. Drops: points well below that ground (a step down, a stairwell seen past its edge). Holes: on level
    ground, a stretch of the corridor with no ground at all (past a deep edge the lidar sees nothing nearby)."""
    half_width: float = 0.25            # Go2 half width ~0.15 m + margin
    stop_distance: float = 0.75         # from the base centre; the D435i's front is ~0.50 m ahead of it (on the robot
                                        # 2026-11-27 a 0.55 m stop left ~5 cm to the camera at 0.18 m/s)
    slow_distance: float = 1.2
    min_height: float = 0.10            # above the expected ground; lower than this is ground (thresholds, cables)
    slope_margin: float = 0.08          # more on stairs and ramps: there the body sits a few centimetres lower or
                                        # higher over the slope than its walking height, and the slope's start is
                                        # not exactly at the base
    max_height: float = 0.55            # higher than this the robot passes under it
    min_points: int = 5                 # fewer is noise
    body_height: float = 0.30           # base above the ground when walking
    stale_s: float = 0.5                # lidar older than this: blind
    drop_check: bool = True             # look for drops and holes as well
    drop_height: float = 0.12           # this much below the expected ground (beyond the stairs allowance) is a drop
    drop_stop_distance: float = 0.75    # earlier than for obstacles: the edge is nearer than the lower ground the
                                        # lidar sees past it, and the front feet are ~0.2 m ahead of the base
    hole_range: tuple = (0.35, 0.85)    # where the L1 sees the floor densely enough to notice that it is missing (the
                                        # emulated one's rings thin out beyond ~0.85 m at a 0.37 m stance)
    hole_bin: float = 0.1
    min_ground: int = 2                 # points per bin for "ground seen" (after the 5 cm voxel filter)
    min_speed: float = 0.20             # slowest forward speed while slowing: below 0.2 m/s the Go2's gait is
                                        # unreliable (measured 2026-11-27, built-in avoidance on and off: 0.10-0.18
                                        # m/s often stall within 2 s, 0.20 kept walking), so a slower command may
                                        # never reach the stop
    max_curvature: float = 1.5          # drops and holes are looked for along the arc the robot is turning on
    near: float = 0.20                  # obstacles and drops count from this far ahead of the base: nearer is the
                                        # robot's own front legs and the lidar's near-field noise under its head (it
                                        # cannot see the floor there). 2026-12-02 at 0.6 m/s: 13 obstacles appearing
                                        # out of nothing at 0.27 m while walking (0.4 m/s: 1) and 364 steps of
                                        # "drop at 0.30 m" following the robot down the corridor (0.4 m/s: 3); up the
                                        # corridor it stood still 48% of the time. Anything real is stopped for at
                                        # stop_distance (0.75 m), well before it gets this near. First 0.40 m;
                                        # 0.20 m since the evening of 2026-12-02 (operator's choice: less blind)

    def check(self, points_level, cloud_age=0.0, grade=0.0, riser=0.0, curvature=0.0, arc=False) -> Obstacle:
        """points_level: levelled body frame. grade: rise per metre ahead (stairs up > 0, down < 0); riser: step
        height, so that the step edges, which stand up to one riser above the stair's mean slope, are not obstacles.
        curvature: wz / vx of the command (1/m, left > 0).
        arc: obstacles are looked for along the arc of the turn AS WELL AS in the straight corridor (the union:
        never less than without it). The navigator sets it while it follows a local detour.

        Drops and holes are looked for on level ground only (grade 0). On stairs and ramps the lidar sees the floor
        below through the gaps between the steps and past the side of the flight, and the treads ahead hide each
        other; there the robot follows the surveyed stair centre line and the edge it walks to is the one the route
        means it to take."""
        if points_level is None or cloud_age > self.stale_s:
            return Obstacle("blind", message="雷达数据中断", kind="blind")
        p = np.asarray(points_level, float).reshape(-1, 3)
        x, y = p[:, 0], p[:, 1]
        hz = p[:, 2] + self.body_height                          # height above the ground under the robot
        found = []
        corridor = (x >= self.near) & (x < self.slow_distance) & (np.abs(y) < self.half_width)
        allowance = riser + self.slope_margin if grade else 0.0
        # going up, the steps ahead rise with the grade; going down the ground ahead is the floor or below it
        h = hz - np.maximum(grade * np.maximum(x, 0.0), 0.0)
        tall = (h > self.min_height + allowance) & (h < self.max_height)
        ahead = corridor & tall
        along = x
        if arc and abs(curvature) >= 1e-3:
            s, lateral = arc_coordinates(x, y, float(np.clip(curvature, -self.max_curvature, self.max_curvature)))
            on_arc = (s >= self.near) & (s < self.slow_distance) & (np.abs(lateral) < self.half_width) & tall
            along = np.where(ahead, np.minimum(x, np.where(on_arc, s, np.inf)), s)   # the nearer of the two readings
            ahead = ahead | on_arc
        if ahead.sum() >= self.min_points:
            order = np.argsort(along[ahead])
            d = float(along[ahead][order[self.min_points - 1]])     # robust: the min_points-th nearest
            hit = self._hazard(d, int(ahead.sum()), "obstacle", self.stop_distance, f"前方 {d:.2f} m 有障碍")
            hit.lateral = float(np.median(y[ahead][order[:self.min_points]]))
            found.append(hit)
        if self.drop_check and grade == 0.0:
            s, lateral = arc_coordinates(x, y, float(np.clip(curvature, -self.max_curvature, self.max_curvature)))
            path = (s > 0.05) & (s < self.slow_distance) & (np.abs(lateral) < self.half_width)
            drop = path & (s >= self.near) & (hz < -self.drop_height)
            if drop.sum() >= self.min_points:
                d = float(np.sort(s[drop])[self.min_points - 1])
                found.append(self._hazard(d, int(drop.sum()), "drop", self.drop_stop_distance,
                                          f"前方 {d:.2f} m 地面下陷"))
            seen = path & (hz >= -self.drop_height)                   # ground, or anything standing on it
            left, right = s[seen & (lateral >= 0)], s[seen & (lateral < 0)]   # each side of the robot: one pair of legs
            for x0 in np.arange(self.hole_range[0], self.hole_range[1] - 1e-9, self.hole_bin):
                n = min(int(((side >= x0) & (side < x0 + self.hole_bin)).sum()) for side in (left, right))
                if n < self.min_ground:
                    found.append(self._hazard(float(x0), n, "hole", self.drop_stop_distance,
                                              f"前方 {x0:.2f} m 看不到地面"))
                    break
        if not found:
            return Obstacle("clear")
        return min(found, key=lambda o: (o.state != "stop", o.distance))

    def _hazard(self, d, n, kind, stop_at, message):
        return Obstacle("stop" if d < stop_at else "slow", d, n, message, kind, stop_at)

    def speed(self, obstacle: Obstacle, vx):
        """forward speed allowed: zero when stopped or blind, scaled down when something is ahead"""
        if vx <= 0 or obstacle.state == "clear":
            return vx
        if obstacle.state in ("stop", "blind"):
            return 0.0
        stop_at = obstacle.stop_at or self.stop_distance
        scale = (obstacle.distance - stop_at) / max(1e-6, self.slow_distance - stop_at)
        return min(vx, max(self.min_speed, vx * min(1.0, max(0.25, scale))))
