"""Assemble a building folder from per-floor grids and a hand-written description of the stairs.

    python scripts/local/multifloor_build.py --spec site.json --out data/go2/site/building

site.json (paths relative to the file; all coordinates in one common map frame, metres, Z up):
    {"name": "办公楼",
     "floors": [{"id": "F1", "level": 1, "elevation": 0.0, "map": "f1.npz", "name": "1 层"}, ...],
     "connectors": [{"id": "S12", "kind": "stairs", "lower": "F1", "upper": "F2", "width": 1.2,
                     "riser": 0.15, "tread": 0.30,
                     "path": [[x, y, z], ...]}],          # centre line, lower portal -> upper portal, with the
                                                          # corners of every landing; portals ~0.6 m off the steps
     "limits": {"max_riser": 0.16}}                       # optional, see multifloor_map.RobotLimits
Each floor .npz: free (bool [nx, ny]), origin ([x, y] of cell 0,0), resolution (m); optional: height, and walls
(bool [nx, ny], obstacles at lidar height, not inflated) which enables lidar relocalization on that floor.
"""

from pathlib import Path
import argparse, json, sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from multifloor_map import Building, Connector, Floor, RobotLimits


def build(spec_path):
    spec_path = Path(spec_path)
    spec = json.loads(spec_path.read_text())
    floors = []
    for f in spec["floors"]:
        d = np.load(spec_path.parent / f["map"])
        free = np.asarray(d["free"], bool)
        height = np.asarray(d["height"], np.float32) if "height" in d else np.full(free.shape, f["elevation"], np.float32)
        floors.append(Floor(f["id"], int(f["level"]), float(f["elevation"]), free, height,
                            tuple(map(float, d["origin"])), float(d["resolution"]), f.get("name", ""),
                            np.asarray(d["walls"], bool) if "walls" in d else None))
    limits = dict(spec.get("limits", {}))
    if "kinds" in limits:
        limits["kinds"] = tuple(limits["kinds"])
    return Building(floors, [Connector(**c) for c in spec["connectors"]], RobotLimits(**limits), spec.get("name", ""),
                    spec.get("meta"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    b = build(a.spec)
    b.save(a.out)
    for c in b.connectors.values():
        for d in ("up", "down"):
            why = b.limits.refuses(c, d)
            print(f"{c.id} {c.lower}<->{c.upper} {d}: {'拒绝：' + why if why else '可走'}  "
                  f"(长 {c.length:.1f} m, 升 {c.rise:.2f} m, 最大坡度 {c.max_slope_deg:.0f}°)")
    print("saved", a.out, {f.id: int(f.free.sum()) for f in b.floors.values()})
