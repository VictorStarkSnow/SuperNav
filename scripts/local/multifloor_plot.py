"""Draw a multi-floor run: one top-down panel per floor (free space, planned route, walked track) + height over time.

    python scripts/local/multifloor_plot.py --run data/go2/multifloor/runs/demo
"""

from pathlib import Path
import argparse, json, sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from multifloor_map import Building

ROOT = Path(__file__).resolve().parents[2]


def plot(run, building_dir, out=None):
    run = Path(run)
    building = Building.load(building_dir)
    route = json.loads((run / "plan.json").read_text())
    track = json.loads((run / "trajectory.json").read_text()) if (run / "trajectory.json").exists() else []
    floors = list(building.floors.values())
    fig, axes = plt.subplots(1, len(floors) + 1, figsize=(5.2 * (len(floors) + 1), 4.2))
    for ax, f in zip(axes, floors):
        nx, ny = f.free.shape
        extent = [f.origin[0] - f.resolution / 2, f.origin[0] + (nx - 0.5) * f.resolution,
                  f.origin[1] - f.resolution / 2, f.origin[1] + (ny - 0.5) * f.resolution]
        ax.imshow(np.where(f.free.T, 0.93, 0.55), cmap="gray", vmin=0, vmax=1, origin="lower", extent=extent)
        for c in building.connectors.values():
            if f.id in (c.lower, c.upper):
                p = np.array(c.path)
                ax.plot(p[:, 0], p[:, 1], color="#c58b3a", lw=5, alpha=0.35, solid_capstyle="round")
        for s in route["segments"]:
            p = np.array(s["path"])
            if s["type"] == "floor" and s["floor"] == f.id:
                ax.plot(p[:, 0], p[:, 1], color="#1f77b4", lw=1.6)
            elif s["type"] == "connector" and f.id in (s["from_floor"], s["to_floor"]):
                ax.plot(p[:, 0], p[:, 1], color="#1f77b4", lw=1.6, ls="--")
        pts = np.array([fr["qpos"][:2] for fr in track if fr.get("floor") == f.id])
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=2, color="#d62728", zorder=3)
        for key, marker in (("start", "o"), ("goal", "*")):
            if route[key]["floor"] == f.id:
                ax.plot(*route[key]["position"][:2], marker, color="k", ms=11, mfc="#2ca02c" if key == "start" else "#ffbf00")
        ax.set_title(f"{f.id}  z = {f.elevation:.1f} m")
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
    ax = axes[-1]
    if track:
        t = [fr["t"] for fr in track]
        ax.plot(t, [fr["qpos"][2] for fr in track], color="#d62728")
        for f in floors:
            ax.axhline(f.elevation + 0.4, color="gray", lw=0.6, ls=":")
            ax.text(t[-1], f.elevation + 0.45, f.id, ha="right", fontsize=8)
    ax.set_xlabel("sim time (s)")
    ax.set_ylabel("base height (m)")
    ax.set_title("height")
    fig.suptitle(f"route {' -> '.join(route['floors'])}: blue = plan, red = walked, brown = stairs")
    fig.tight_layout()
    out = Path(out or run / "route.png")
    fig.savefig(out, dpi=110)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--building", type=Path, default=ROOT / "data/go2/multifloor/building")
    a = p.parse_args()
    print(plot(a.run, a.building))
