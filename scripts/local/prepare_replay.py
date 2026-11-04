"""Index existing RGB frames with saved live metadata; never rerun simulation."""

import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
visuals = root / "data/reproduction/habitat/bridge-visuals"
for folder in sorted(visuals.iterdir()):
    if not folder.is_dir():
        continue
    source = root / "data/nav_artifacts/live" / f"{folder.name}.json"
    if not source.exists():
        continue
    live = json.loads(source.read_text())
    frames = sorted(folder.glob("step*_color_sensor.png"))
    if not frames:
        continue
    doc = {
        k: live.get(k)
        for k in ["session_id", "scene", "status", "started_at", "ended_at"]
    }
    doc.update(
        trajectory_points=live.get("trajectory", []),
        end_pose=live.get("pose"),
        trajectory=[{"step_count": live.get("step"), "pose": live.get("pose")}],
        provenance={
            "source": str(source),
            "kind": "index of saved frames and sampled live trajectory",
            "frame_pose_alignment": "not available",
        },
    )
    doc["events"] = [
        {
            "tool": e.get("action"),
            "event": e.get("phase"),
            "ts": e.get("timestamp"),
            "step_count": e.get("step"),
        }
        for e in live.get("events", [])
    ]
    target = visuals / f"{folder.name}.trajectory.json"
    target.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    print(folder.name, len(frames), "RGB frames")
