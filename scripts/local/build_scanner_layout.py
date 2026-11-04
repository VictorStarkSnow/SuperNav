"""SLAM-derived occupancy slice + measured trajectory + collision-derived NavMesh."""

from supernav.local_runtime import environment_python
from pathlib import Path
import json, subprocess
import numpy as np
import open3d as o3d

root = Path(__file__).resolve().parents[2]
assets = root / "data/scanner/zoulang"
frame = json.loads((assets / "alignment.json").read_text())
source = Path(frame["source"]).parents[2] / "export/sparse/0/points3D.ply"
xyz = np.asarray(o3d.io.read_point_cloud(str(source)).points)
T = np.array(frame["original_to_habitat"])
xyz = xyz @ T[:3, :3].T + T[:3, 3]
proc = subprocess.run(
    [
        environment_python("habitat-gs"),
        "-m",
        "supernav.web.navigation_worker",
        "layout",
        "--assets",
        str(assets),
    ],
    cwd=root,
    capture_output=True,
    text=True,
    check=True,
)
result = json.loads(proc.stdout.strip().splitlines()[-1])
assert result["ok"], result
nav = result["result"]
verts = np.array(nav["vertices"])
# Omit upper disconnected surfaces from the selectable ground layout.
faces = np.array(nav["triangles"])
valid = np.all(np.abs(verts[faces, 1]) < 0.5, axis=1)
faces = faces[valid]
nav["triangles"] = faces.tolist()
occupied = xyz[(xyz[:, 1] > 0.35) & (xyz[:, 1] < 1.6)]
cell = 0.1
cells, counts = np.unique(
    np.floor(occupied[:, [0, 2]] / cell).astype(int), axis=0, return_counts=True
)
cells = cells[counts >= 3]
trajectory = np.loadtxt(assets / "body_trajectory_habitat.txt")[:, 1:4]
ref = json.loads((assets / "validation.json").read_text())
used = verts[np.unique(faces)]
layout = {
    "scene": "走廊 · SLAM 布局估计",
    "coordinate_frame": "Habitat +Y up; X/Z ground plane; meters",
    "source": "实测 LiDAR 高度切片 + SLAM 轨迹 + 碰撞网格生成的 NavMesh；不是建筑 CAD 真值",
    "cell_size_m": cell,
    "occupied_cells": cells.tolist(),
    "navmesh": nav,
    "bounds": [
        [float(used[:, 0].min() - 1), float(used[:, 2].min() - 1)],
        [float(used[:, 0].max() + 1), float(used[:, 2].max() + 1)],
    ],
    "slam_trajectory": trajectory[::5].tolist(),
    "start": ref["start"],
    "robot": {"navigation_radius_m": 0.2, "navigation_height_m": 1.2},
    "limitations": "灰色区域未确认可通行；墙体为实测点估计，玻璃与缺测区域可能有误差。点击后由 NavMesh 再次验证可达性。",
}
(assets / "layout.json").write_text(json.dumps(layout, ensure_ascii=False))
print(
    {
        "obstacle_cells": len(cells),
        "navmesh_triangles": len(faces),
        "output": str(assets / "layout.json"),
    }
)
