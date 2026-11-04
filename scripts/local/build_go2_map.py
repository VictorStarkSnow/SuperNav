"""Sample the validated floor NavMesh; preserve disconnected and unobserved space."""

from pathlib import Path
import json
import numpy as np
import habitat_sim as hs

root = Path(__file__).resolve().parents[2]
assets = root / "data/scanner/zoulang"
pf = hs.PathFinder()
assert pf.load_nav_mesh(str(assets / "zoulang.navmesh"))
vertices = np.asarray(pf.build_navmesh_vertices())
origin = np.floor(vertices[:, [0, 2]].min(axis=0) * 10) / 10 - 0.2
upper = vertices[:, [0, 2]].max(axis=0) + 0.2
res = 0.1
shape = np.ceil((upper - origin) / res).astype(int) + 1
reference = json.loads((assets / "validation.json").read_text())
y = reference["start"][1]
free = np.zeros(shape, dtype=bool)
height = np.zeros(shape, dtype=np.float32)
for i in range(shape[0]):
    for j in range(shape[1]):
        x, z = origin + np.array([i, j]) * res
        q = np.array([x, y, z])
        s = np.array(pf.snap_point(q))
        if (
            np.isfinite(s).all()
            and np.linalg.norm(s[[0, 2]] - q[[0, 2]]) < 0.035
            and abs(s[1] - y) < 0.4
        ):
            free[i, j] = True
            height[i, j] = s[1]
np.savez_compressed(
    root / "data/go2/map.npz",
    free=free,
    height=height,
    origin=origin,
    resolution=res,
    start=reference["start"],
    goal=reference["goal"],
)
print("Map", shape, "navigable cells", free.sum())
