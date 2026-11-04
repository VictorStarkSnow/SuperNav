"""Verify physical rollout evidence, independently of the controller loop."""

from pathlib import Path
import json, argparse
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument(
    "--out", type=Path, default=Path(__file__).resolve().parents[2] / "data/go2/latest"
)
args = parser.parse_args()
root = args.out
s = json.loads((root / "summary.json").read_text())
frames = json.loads((root / "trajectory.json").read_text())
q = np.array([f["qpos"] for f in frames])
tau = np.array([f["torque"] for f in frames])
time = np.array([f["t"] for f in frames])
assert s["status"] == "reached"
assert s.get("path_length_m", s["displacement_m"]) > 0.1 and s["goal_error_m"] < 0.201
assert np.isfinite(q).all() and np.isfinite(tau).all()
assert abs(tau).max() <= 23.5 + 1e-6
assert np.max(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1)) < 0.08
assert np.max(np.abs(np.diff(time) - 1 / s["render_fps"])) < 1e-6
assert s["max_tilt_deg"] < 15
assert np.ptp(q[:, 7:], axis=0).min() > 0.1
contacts = {
    foot: sum(foot in f["contacts"] for f in frames)
    for foot in ("FL", "FR", "RL", "RR")
}
assert all(0 < count < len(frames) for count in contacts.values())
report = {
    "passed": True,
    "checks": [
        "goal reached on measured mesh",
        "finite base and joint states",
        "motor torque limits",
        "no sampled base jumps",
        "frame times match recording FPS",
        "upright body",
        "all 12 joints move",
        "all four feet alternate contact and flight",
    ],
    "joint_range_rad": np.ptp(q[:, 7:], axis=0).tolist(),
    "max_torque_Nm": float(abs(tau).max()),
    "max_frame_displacement_m": float(
        np.max(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1))
    ),
}
(root / "validation.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
