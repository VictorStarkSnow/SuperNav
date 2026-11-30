"""Record the Go2's raw state and lidar, and replay a recording through the navigation offline.

On the robot (go2_multifloor_real.py --record DIR) or in the simulation (go2_multifloor_sim.py --record DIR) the same
folder is written:

    meta.json       where it came from, lidar frame, body height, start/goal, whether ground truth is included
    states.jsonl    one line per odometry sample: robot stamp, arrival time, position, roll/pitch/yaw, error code
                    (+ "truth": map x, y, ground z, yaw in a simulation recording)
    clouds.jsonl    one line per lidar cloud: robot stamp, arrival time, frame, offset and count in clouds.bin
    clouds.bin      the points, float16 x/y/z (1 mm at 1 m, 8 mm at 10 m)

Replay feeds a recording to the real-robot Navigator (go2_multifloor_real.py) in a dry run, on the recording's clock:
start-up localization, scan matching, floor changes, the obstacle guard and the commands it *would* send, all
exactly as on the robot. Change a parameter and replay again, no robot needed.

    python scripts/local/go2_record.py replay --recording DIR --building data/go2/site/building \
        --start F1 --goal F3 1.3 2.0 --out DIR/replay
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from go2_lidar import CloudBuffer, wrap

ROOT = Path(__file__).resolve().parents[2]


# ================================================================================================ writing
class Recorder:
    def __init__(self, folder, **meta):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.states = (self.folder / "states.jsonl").open("w")
        self.index = (self.folder / "clouds.jsonl").open("w")
        self.bin = (self.folder / "clouds.bin").open("wb")
        self.offset = 0
        self.counts = {"states": 0, "clouds": 0}
        self.meta = {"format": 1, **meta}
        self._write_meta()

    def _write_meta(self):
        (self.folder / "meta.json").write_text(json.dumps({**self.meta, **self.counts}, ensure_ascii=False, indent=1))

    def state(self, robot_t, local_t, position, rpy, error_code=None, mode=0, truth=None, body_height=None, gyro=None):
        """error_code: the Go2's motion state number (None: the source has none, e.g. the simulation)"""
        line = {"robot_t": robot_t, "t": float(local_t), "position": [float(v) for v in position],
                "rpy": [float(v) for v in rpy], "error_code": None if error_code is None else int(error_code),
                "mode": int(mode)}
        if body_height is not None:
            line["body_height"] = float(body_height)
        if gyro is not None:
            line["gyro"] = [float(v) for v in gyro]
        if truth is not None:
            line["truth"] = [float(v) for v in truth]
        with self.lock:
            self.states.write(json.dumps(line) + "\n")
            self.counts["states"] += 1

    def cloud(self, robot_t, local_t, points, frame="body"):
        data = np.asarray(points, np.float16).reshape(-1, 3).tobytes()
        with self.lock:
            self.index.write(json.dumps({"robot_t": robot_t, "t": float(local_t), "frame": frame,
                                         "offset": self.offset, "count": len(data) // 6}) + "\n")
            self.bin.write(data)
            self.offset += len(data)
            self.counts["clouds"] += 1

    def close(self):
        with self.lock:
            for f in (self.states, self.index, self.bin):
                f.close()
            self._write_meta()


# ================================================================================================ reading
class Recording:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "meta.json").read_text())
        self.states = [json.loads(line) for line in (self.folder / "states.jsonl").open() if line.strip()]
        self.clouds = [json.loads(line) for line in (self.folder / "clouds.jsonl").open() if line.strip()]
        self.data = np.memmap(self.folder / "clouds.bin", dtype=np.float16, mode="r") \
            if (self.folder / "clouds.bin").stat().st_size else np.zeros(0, np.float16)
        if not self.states:
            raise ValueError("记录里没有机器人状态")

    def points(self, entry):
        start = entry["offset"] // 2
        return np.asarray(self.data[start: start + 3 * entry["count"]], float).reshape(-1, 3)

    @property
    def start_time(self):
        return self.states[0]["t"]

    @property
    def end_time(self):
        return self.states[-1]["t"]


class ReplayGo2:
    """A robot backend for Navigator that plays a recording on a clock you advance. It moves nothing: move(), stop()
    and set_gait() are only counted."""

    def __init__(self, recording: Recording, time_source="auto", **buffer):
        from go2_multifloor_real import RobotState

        self.rec, self.RobotState = recording, RobotState
        self.buffer = CloudBuffer(**buffer)
        self.time_source = time_source            # auto: robot stamps when they line up; arrival: arrival times only
        self.t = recording.start_time
        self.i = self.j = 0
        self.state = self.truth = None
        self.commands = {"move": 0, "stop": 0, "gaits": []}

    def advance(self, t):
        self.t = t
        states, clouds = self.rec.states, self.rec.clouds
        while self.i < len(states) and states[self.i]["t"] <= t:
            s = states[self.i]
            # recordings of the simulation (source "sim") wrote error_code 0 before it meant anything: no state code
            code = s.get("error_code") if self.rec.meta.get("source") == "go2" else None
            self.state = self.RobotState(s["t"], tuple(s["position"]), tuple(s["rpy"]), code, s.get("mode", 0),
                                         s.get("body_height"), gyro=tuple(s["gyro"]) if s.get("gyro") else None)
            self.truth = s.get("truth")
            robot_t = s["robot_t"] if self.time_source == "auto" else None
            self.buffer.add_odometry(robot_t, s["t"], s["position"], s["rpy"])
            self.i += 1
        while self.j < len(clouds) and clouds[self.j]["t"] <= t:
            c = clouds[self.j]
            robot_t = c["robot_t"] if self.time_source == "auto" else None
            self.buffer.add_cloud(robot_t, c["t"], self.rec.points(c), frame=c.get("frame", "body"))
            self.j += 1
        return self.i < len(states)

    def read(self):
        return self.state

    def scan(self, state=None, window=1.0):
        state = state or self.state
        return None if state is None else self.buffer.points(state.position, state.rpy, window)

    def move(self, vx, vy, wz):
        self.commands["move"] += 1

    def stop(self):
        self.commands["stop"] += 1

    def set_gait(self, name):
        self.commands["gaits"].append(name)


def replay(folder, building, start, goal, out=None, rate=20.0, time_source="auto", allow_stairs=True, **navigator):
    """run the Navigator over a recording in a dry run -> summary dict (and log/plot files in `out`)"""
    from go2_multifloor_real import Navigator, SafetyGate

    rec = Recording(folder)
    robot = ReplayGo2(rec, time_source)
    navigator.setdefault("body_height", rec.meta.get("body_height", 0.30))
    gate = SafetyGate(allow_walk=False, allow_stairs=allow_stairs)
    robot.advance(rec.start_time)
    nav = Navigator(robot, building, start, goal, gate, clock=lambda: robot.t, **navigator)
    log, errors, t = [], [], rec.start_time
    while robot.advance(t) and not nav.finished():
        o = nav.step()
        if robot.truth is not None and o.get("pose"):
            tx, ty, tz, tyaw = robot.truth
            o["truth"] = robot.truth
            o["error"] = [math.hypot(o["pose"][0] - tx, o["pose"][1] - ty), abs(wrap(o["pose"][3] - tyaw)),
                          o["pose"][2] - tz]
            errors.append(o["error"])
        log.append(o)
        t += 1.0 / rate
    loc = nav.localizer.stats
    floors_seen = []
    for o in log:
        if o.get("floor") and (not floors_seen or floors_seen[-1] != o["floor"]):
            floors_seen.append(o["floor"])
    stops = [o for o in log if o.get("obstacle", {}).get("state") in ("stop", "blind")]
    summary = {
        "recording": str(folder), "duration_s": rec.end_time - rec.start_time, "steps": len(log),
        "finished": bool(nav.follower and nav.follower.finished),
        "final_progress": next((o["progress"] for o in reversed(log) if "progress" in o), 0.0), "fault": nav.failed or (nav.follower and nav.follower.fault) or "",
        "start": loc.get("init") or "given", "floors": floors_seen,
        "scans": {k: loc[k] for k in ("scans", "accepted", "rejected", "max_shift", "max_turn")},
        "z_drift_removed": loc["z_drift_removed"], "cloud_buffer": robot.buffer.stats,
        "obstacle_stop_steps": len(stops),
        "obstacle_stops_at": [[round(v, 2) for v in o["pose"][:2]] + [o["floor"]] for o in stops[:: max(1, len(stops) // 10)]],
        "commands_sent": robot.commands,
    }
    last = next((o for o in reversed(log) if o.get("pose")), None)
    if last is not None and nav.route:
        summary["goal_distance_m"] = math.dist(last["pose"][:2], nav.route["goal"]["position"][:2])
    if errors:
        e = np.array(errors)
        summary["localization_error"] = {"mean_m": float(e[:, 0].mean()), "max_m": float(e[:, 0].max()),
                                         "max_yaw_deg": math.degrees(float(e[:, 1].max())),
                                         "max_z_m": float(np.abs(e[:, 2]).max())}
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "replay.jsonl").open("w") as f:
            for o in log:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
        (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        plot(log, building, out / "replay.png")
    return summary


def plot(log, building, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    floors = list(building.floors.values())
    fig, axes = plt.subplots(1, len(floors) + 1, figsize=(5 * (len(floors) + 1), 4.2))
    for ax, f in zip(axes, floors):
        nx, ny = f.free.shape
        extent = [f.origin[0], f.origin[0] + nx * f.resolution, f.origin[1], f.origin[1] + ny * f.resolution]
        img = np.where(f.free.T, 0.95, 0.6) if f.walls is None else np.where(f.free.T, 0.95, np.where(f.walls.T, 0.2, 0.6))
        ax.imshow(img, cmap="gray", origin="lower", extent=extent, vmin=0, vmax=1)
        here = [o for o in log if o.get("pose") and (o.get("floor") == f.id)]
        if here:
            ax.plot([o["pose"][0] for o in here], [o["pose"][1] for o in here], ".", ms=1.5, color="#1f77b4", label="estimate")
            truth = [o["truth"] for o in here if o.get("truth")]
            if truth:
                ax.plot([t[0] for t in truth], [t[1] for t in truth], ".", ms=1, color="#2ca02c", label="truth")
            bad = [o for o in here if o.get("scan") and not o["scan"]["ok"]]
            ax.plot([o["pose"][0] for o in bad], [o["pose"][1] for o in bad], "x", color="#d62728", ms=4, label="scan refused")
            stop = [o for o in here if o.get("obstacle", {}).get("state") == "stop"]
            ax.plot([o["pose"][0] for o in stop], [o["pose"][1] for o in stop], "o", color="#ff7f0e", ms=4, mfc="none",
                    label="obstacle stop")
        ax.set_title(f.id)
        ax.set_aspect("equal")
    for ax in axes[:-1]:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, loc="lower left")
            break
    ax = axes[-1]
    timed = [o for o in log if o.get("error")]
    if timed:
        t0 = log[0]["t"]
        ax.plot([o["t"] - t0 for o in timed], [o["error"][0] for o in timed], label="position error (m)")
        ax.plot([o["t"] - t0 for o in timed], [math.degrees(o["error"][1]) / 10 for o in timed], label="yaw error (10 deg)")
        ax.legend(fontsize=7)
    ax.set_xlabel("time (s)")
    ax.set_title("localization vs ground truth" if timed else "no ground truth in this recording")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="action", required=True)
    r = sub.add_parser("replay", help="run the navigation over a recording (dry run)")
    r.add_argument("--recording", type=Path, required=True)
    r.add_argument("--building", type=Path, required=True)
    r.add_argument("--start", nargs="+", required=True, metavar="FLOOR [X Y YAW_DEG]")
    r.add_argument("--goal", nargs=3, required=True, metavar=("FLOOR", "X", "Y"))
    r.add_argument("--search-radius", type=float)
    r.add_argument("--init-timeout", type=float, default=60.0)
    r.add_argument("--time-source", choices=["auto", "arrival"], default="auto",
                   help="auto: place clouds with the robot stamps when they line up; arrival: arrival times only")
    r.add_argument("--no-relocalize", action="store_true")
    r.add_argument("--policy", help="plan with this simulated policy's limits (moe/rough), as the simulation did")
    r.add_argument("--out", type=Path)
    a = p.parse_args()
    from multifloor_map import Building

    b = Building.load(a.building)
    if a.policy:
        b.for_policy(a.policy)
    start = (a.start[0], None, None) if len(a.start) == 1 else \
        (a.start[0], [float(a.start[1]), float(a.start[2])], math.radians(float(a.start[3])))
    s = replay(a.recording, b, start, (a.goal[0], [float(a.goal[1]), float(a.goal[2])]), a.out or a.recording / "replay",
               time_source=a.time_source, relocalize=not a.no_relocalize, search_radius=a.search_radius,
               init_timeout=a.init_timeout)
    print(json.dumps(s, ensure_ascii=False, indent=1))
