"""D435i depth for the Go2's obstacle guard (numpy only, no ROS, no SDK).

The camera on the Go2's nose sees what the L1 lidar under the chin misses or sees thinly: chair legs, table edges,
boxes, people, at 0.3-3 m in front. Its depth goes through the same ObstacleGuard as the lidar (go2_lidar), as a
second, independent check; the navigator stops for whichever of the two sees the worse hazard.

    DepthCamera      intrinsics + extrinsic (data/go2/d435i_extrinsic.json, from the hand-eye calibration):
                     a depth image (mm) -> 3D points in the body frame
    DepthObstacles   the newest frame plus a memory of what went out of view, in the odometry frame. The memory
                     matters: the camera sits 0.47 m ahead of the base, 0.43 m up, pitched 6 deg down, so it sees
                     the floor only from ~1.07 m ahead of the base, and a 10 cm high box only until it is ~0.95 m
                     ahead. Between there and the stop distance (0.55 m) the box is known from earlier frames.
    camera_guard()   an ObstacleGuard for the camera: obstacles and drops, no "hole" test (that one wants the floor
                     right in front of the feet, which the camera never sees; the lidar does)
    worse()          of two guard answers, the one to obey
    DepthFeed        pulls raw depth from go2_d435i_stream.py (/depth.u16, long poll) into a DepthObstacles

Frames: body = x forward, y left, z up, at the base; camera optical = x right, y down, z forward.
"""

from __future__ import annotations

import json
import math
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from go2_lidar import CloudBuffer, Obstacle, ObstacleGuard, rotation, voxel_first_index

DEFAULT_EXTRINSIC = Path(__file__).resolve().parents[2] / "data/go2/d435i_extrinsic.json"


@dataclass
class DepthCamera:
    fx: float
    fy: float
    cx: float
    cy: float
    R: np.ndarray                      # body <- camera optical
    t: np.ndarray                      # camera centre in the body frame (m)
    width: int = 848                   # the size K belongs to; decimated images scale K by their own width
    height: int = 480

    @classmethod
    def from_json(cls, path=DEFAULT_EXTRINSIC):
        d = json.loads(Path(path).read_text())
        K = np.asarray(d["depth_K"], float)
        size = d.get("depth_size", [848, 480])
        return cls(K[0, 0], K[1, 1], K[0, 2], K[1, 2], np.asarray(d["R_body_from_cam_optical"], float),
                   np.asarray(d["t_body_cam_m"], float), int(size[0]), int(size[1]))

    def points(self, depth_mm, stride=1, min_m=0.25, max_m=3.0):
        """depth image (uint16 mm, full size or decimated by an integer factor) -> N x 3 body-frame points.
        0 = no data. Beyond max_m the D435i's error grows with the square of the range (~3 cm at 3 m): not used."""
        d = np.asarray(depth_mm)
        h, w = d.shape
        s = self.width / w                                       # decimation of the image itself
        d = d[::stride, ::stride].astype(np.float32) / 1000.0
        v, u = np.mgrid[0:h:stride, 0:w:stride]
        u = (u + 0.5) * s - 0.5                                  # pixel centres in full-size coordinates
        v = (v + 0.5) * s - 0.5
        ok = (d > min_m) & (d < max_m)
        z = d[ok]
        cam = np.stack([(u[ok] - self.cx) / self.fx * z, (v[ok] - self.cy) / self.fy * z, z], axis=1)
        return cam @ self.R.T + self.t


class DepthObstacles:
    """The newest depth frame plus a memory of what the camera cannot see any more; thread-safe.

    Each frame is placed in the odometry frame with the odometry at the time it was taken. When a new frame comes,
    the points remembered so far (and the previous frame) are checked against it: a point the new frame looks at
    and sees past (valid depth at its pixel, not nearer than the point) is forgotten, since the new frame says
    what is there now; points it cannot vouch for (below or beside its view, closer than the camera's minimum
    range, behind something) are kept for max_age. Points on pixels that now have no depth (glare, black cloth,
    or open space beyond the camera's range) are kept for blank_age only. So a low box that went out of view under
    the nose stays known while the robot stands in front of it, and a person who walked away is forgotten as soon
    as the camera sees the floor where they stood. Points farther than keep_range from the robot are dropped
    (odometry drift; the guard looks 1.2 m ahead). Right under the nose the lidar is the guard that sees now."""

    def __init__(self, camera: DepthCamera, max_age=10.0, blank_age=2.0, voxel=0.04, stride=1, max_m=3.0,
                 keep_x=2.0, keep_y=1.2, keep_range=2.0, see_margin=0.15):
        """stride: on top of the stream's own decimation (go2_d435i_stream --raw-step 4 -> 212 x 120 already). 2 halves
        the cost but loses low obstacles: a 12 cm box keeps too few points above the 10 cm threshold.
        keep_x / keep_y: only points of a new frame this far ahead / to the side are used (the rest only costs
        time on the Jetson)."""
        self.camera, self.stride, self.max_m, self.voxel = camera, stride, max_m, voxel
        self.max_age, self.blank_age, self.keep_x, self.keep_y, self.keep_range, self.see_margin = \
            max_age, blank_age, keep_x, keep_y, keep_range, see_margin
        self.odom = CloudBuffer(history=6.0)                    # used for its odometry interpolation only
        self.lock = threading.Lock()
        self.frame = None                                        # (local_t, points in the odometry frame)
        self.memory, self.memory_t = np.zeros((0, 3)), np.zeros(0)
        self.arrivals = deque(maxlen=60)
        self.stats_ = {"frames": 0, "dropped": 0, "memory": 0}

    def add_odometry(self, robot_t, local_t, position, rpy):
        with self.lock:
            self.odom.add_odometry(robot_t, local_t, position, rpy)

    def add_depth(self, local_t, depth_mm):
        """local_t: time.monotonic() at which the frame was taken (arrival minus its age). -> placed?"""
        depth_mm = np.asarray(depth_mm)
        body = self.camera.points(depth_mm, self.stride, max_m=self.max_m)
        body = voxel_first(body[(body[:, 0] < self.keep_x) & (np.abs(body[:, 1]) < self.keep_y)], self.voxel)[0]
        with self.lock:
            pose = self.odom._pose_at(local_t, 1)
            if pose is None:
                self.stats_["dropped"] += 1
                return False
            position, rpy = np.asarray(pose[0], float), pose[1]
            world_from_body = rotation(*rpy)
            pts = body @ world_from_body.T + position
            mem, mem_t = self.memory, self.memory_t
            if self.frame is not None:
                mem = np.vstack([self.frame[1], mem])            # newest first: the voxel filter keeps it
                mem_t = np.concatenate([np.full(len(self.frame[1]), self.frame[0]), mem_t])
            if len(mem):
                seen, blank = self._seen(mem, position, world_from_body, depth_mm)
                age = local_t - mem_t
                keep = (age < self.max_age) & (np.hypot(*(mem[:, :2] - position[:2]).T) < self.keep_range) \
                    & ~seen & ~(blank & (age >= self.blank_age))
                mem, idx = voxel_first(mem[keep], self.voxel)
                mem_t = mem_t[keep][idx]
            self.memory, self.memory_t = mem, mem_t
            self.frame = (float(local_t), pts)
            self.arrivals.append(time.monotonic())
            self.stats_["frames"] += 1
            self.stats_["memory"] = len(mem)
            return True

    def _seen(self, pts, position, world_from_body, depth_mm):
        """-> (seen, blank): which odometry-frame points the camera at this pose looks at and sees past in this
        image, and which fall on its pixels without depth"""
        c = self.camera
        cam = (((pts - position) @ world_from_body) - c.t) @ c.R          # world -> body -> optical
        h, w = depth_mm.shape
        s = c.width / w
        z = cam[:, 2]
        front = z > 0.05
        u = np.full(len(z), -1, int)
        v = np.full(len(z), -1, int)
        u[front] = np.round(((c.fx * cam[front, 0] / z[front] + c.cx) + 0.5) / s - 0.5).astype(int)
        v[front] = np.round(((c.fy * cam[front, 1] / z[front] + c.cy) + 0.5) / s - 0.5).astype(int)
        inside = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        seen, blank = np.zeros(len(z), bool), np.zeros(len(z), bool)
        d = depth_mm[v[inside], u[inside]].astype(np.float32) / 1000.0
        seen[inside] = (d > 0) & (d > z[inside] - self.see_margin)
        blank[inside] = d == 0
        return seen, blank

    def points(self, position, rpy, window=None, memory=True):
        """-> (newest frame + memory in the body frame at this odometry pose, time the newest frame was taken) or
        None. window: unused (the lidar's signature). memory=False: the newest frame only. On stairs the memory is
        wrong: the step faces it holds stand right in front of a robot that climbs them, while the odometry
        height lags (2026-11-30: "0.22 m ahead", where the camera 0.47 m ahead of the base cannot see, held the
        robot on the first step)."""
        with self.lock:
            if self.frame is None:
                return None
            pts = np.vstack([self.frame[1], self.memory]) if memory else self.frame[1]
            return (pts - np.asarray(position, float)) @ rotation(*rpy), self.frame[0]

    def rate(self, span=2.0):
        now = time.monotonic()
        with self.lock:
            return sum(1 for t in self.arrivals if now - t <= span) / span

    def stats(self):
        with self.lock:
            s = dict(self.stats_)
            last = None if self.frame is None else self.frame[0]
        s.update(hz=round(self.rate(), 1), age_s=None if last is None else round(time.monotonic() - last, 2))
        return s


def voxel_first(points, size):
    """-> (one point per voxel, the first met; their indices)"""
    points = np.asarray(points, float).reshape(-1, 3)
    if len(points) == 0:
        return points, np.zeros(0, int)
    first = voxel_first_index(points, size)          # packed 1-D keys: ~8x faster than np.unique(axis=0)
    return points[first], first


def camera_guard(body_height=0.30, **kw) -> ObstacleGuard:
    """the lidar guard's corridor and thresholds, without the hole test; a few more points per hazard (the depth
    image is dense: 5 points of 4 cm are a speck of noise, 8 are a hand's width)"""
    kw = {"hole_range": (0.0, 0.0), "min_points": 8, **kw}
    return ObstacleGuard(body_height=body_height, **kw)


def worse(a: Obstacle | None, b: Obstacle | None) -> Obstacle | None:
    """the answer to obey: stop/blind before slow before clear; then the nearer"""
    if a is None or b is None:
        return a if b is None else b
    rank = {"blind": 0, "stop": 0, "slow": 1, "clear": 2}
    return min((a, b), key=lambda o: (rank.get(o.state, 0), o.distance))


def tagged(obstacle: Obstacle | None, source: str) -> Obstacle | None:
    if obstacle is None:
        return None
    msg = obstacle.message
    if source == "depth" and msg:
        msg = "深度相机数据中断" if obstacle.state == "blind" else "相机：" + msg
    return replace(obstacle, message=msg, source=source)


# ================================================================================================ remote feed
def decode_u16(body: bytes, headers) -> tuple:
    """/depth.u16 reply -> (depth uint16 H x W, seq, age_s)"""
    w, h = int(headers["X-Width"]), int(headers["X-Height"])
    depth = np.frombuffer(body, "<u2", count=w * h).reshape(h, w)
    return depth, int(headers["X-Seq"]), float(headers["X-Age"])


class DepthFeed:
    """Pulls frames from go2_d435i_stream.py (/depth.u16?after=SEQ blocks until a newer frame) and adds them to a
    DepthObstacles. The stream node says how old each frame is (now - ROS stamp, on its own clock), so the frame is
    placed at arrival - age - half the transfer on this computer's clock: no clock sync needed."""

    def __init__(self, url, sink: DepthObstacles, timeout=2.0, max_hz=7.5):
        """max_hz: frames used per second (the camera gives 15; every other one halves the CPU, and at 0.4 m/s the
        robot moves 5 cm between frames used)"""
        self.url, self.sink, self.timeout = url.rstrip("/"), sink, timeout
        self.period = 1.0 / max_hz if max_hz and max_hz > 0 else 0.0
        self.error = ""
        self.frames = 0

    def run(self, stop: threading.Event):
        seq, last = -1, -math.inf
        while not stop.is_set():
            try:
                if time.monotonic() - last < self.period:
                    stop.wait(self.period - (time.monotonic() - last))
                last = sent = time.monotonic()
                with urllib.request.urlopen(f"{self.url}/depth.u16?after={seq}", timeout=self.timeout) as r:
                    body = r.read()
                    if r.status != 200:
                        raise OSError(f"HTTP {r.status}")
                    depth, seq, age = decode_u16(body, r.headers)
                got = time.monotonic()
                transfer = got - sent
                self.sink.add_depth(got - age - min(transfer, 0.2) / 2, depth)
                self.frames += 1
                self.error = ""
            except Exception as exc:                 # the stream is down: the guard goes blind after stale_s
                self.error = repr(exc)
                stop.wait(0.5)


# ================================================================================================ live check
def main():
    """read-only check on the robot: what the camera guard sees now, for a robot standing still and level. Moves
    nothing; needs go2_d435i_stream.py running.

        python3 scripts/local/go2_depth.py --url http://127.0.0.1:8090
    """
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--extrinsic", type=Path, default=DEFAULT_EXTRINSIC)
    ap.add_argument("--body-height", type=float, default=0.318, help="sportmodestate body_height when standing")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0: until Ctrl-C)")
    ap.add_argument("--period", type=float, default=0.5)
    a = ap.parse_args()
    from go2_lidar import level

    dep = DepthObstacles(DepthCamera.from_json(a.extrinsic))
    guard = camera_guard(body_height=a.body_height)
    stop = threading.Event()
    feed = DepthFeed(a.url, dep)
    threading.Thread(target=feed.run, args=(stop,), daemon=True).start()
    t0 = time.monotonic()
    try:
        while not a.seconds or time.monotonic() - t0 < a.seconds:
            now = time.monotonic()
            dep.add_odometry(None, now - 1.0, (0, 0, 0), (0, 0, 0))   # standing still: odometry = origin
            dep.add_odometry(None, now + 1.0, (0, 0, 0), (0, 0, 0))
            got = dep.points((0, 0, 0), (0, 0, 0))
            if got is None:
                print("没有深度帧", feed.error, flush=True)
            else:
                pts, newest = got
                hz = pts[:, 2] + a.body_height
                floor = hz[(np.abs(hz) < 0.05) & (pts[:, 0] < 2.0)]
                o = guard.check(level(pts, 0, 0), now - newest)
                dist = "" if not math.isfinite(o.distance) else f" {o.distance:.2f} m"
                print(f"{o.state:5s} {o.kind or '-':8s}{dist:8s} {o.points:4d} 点 | 地面高 "
                      f"{np.median(floor) if len(floor) else float('nan'):+.3f} m | 帧龄 {now - newest:.2f} s | "
                      f"{dep.rate():.1f} 帧/秒 | 记忆 {len(dep.memory)} 点", flush=True)
            time.sleep(a.period)
    except KeyboardInterrupt:
        pass
    stop.set()


if __name__ == "__main__":
    main()
