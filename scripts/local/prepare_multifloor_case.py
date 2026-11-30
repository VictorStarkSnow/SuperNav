"""Import a downloaded building (point cloud / mesh) as a multi-floor test case: map + MuJoCo collision scene.

    python scripts/local/prepare_multifloor_case.py --input data/go2/multifloor/cases/pct_building/building2_9.pcd

writes, next to the input:  building/ (map, see multifloor_import.py)  and  scene.xml (Go2 + collision boxes).
The collision world is the voxel model the map was made from: every standable surface voxel becomes part of a
box (10 cm cells, 5 cm height steps; neighbouring cells merged); everything else that is occupied (walls, stair
sides, furniture, ceilings) becomes wall boxes in 0.5 m layers. It is a
blocky approximation of the scan, good for testing navigation, not a faithful contact model.
"""

from pathlib import Path
import argparse, json, sys, xml.etree.ElementTree as E

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from multifloor_import import import_building, read_scan, standable, voxelize
from prepare_multifloor_sim import COLORS, SCENE_GROUP, WALL_GROUP, robot_xml


def rectangles(mask):
    """cover a 2D bool mask with axis-aligned rectangles (i0, i1, j0, j1), merging equal runs of adjacent rows"""
    out, open_runs = [], {}
    for i in range(mask.shape[0] + 1):
        row = mask[i] if i < mask.shape[0] else np.zeros(mask.shape[1], bool)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
        runs = set(zip(edges[::2].tolist(), edges[1::2].tolist()))
        for run in list(open_runs):
            if run not in runs:
                out.append((open_runs.pop(run), i, run[0], run[1]))
        for run in runs:
            open_runs.setdefault(run, i)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--name", default="")
    p.add_argument("--resolution", type=float, default=0.1)
    p.add_argument("--note", default="碰撞场景是扫描的体素近似（10 cm 方块）", help="shown on the web page")
    a = p.parse_args()
    folder, res, dz = a.input.parent, a.resolution, 0.05
    points, upward = read_scan(a.input)
    building = import_building(points, a.name or folder.name, res, dz, upward=upward)
    building.meta["note"] = a.note
    building.save(folder / "building")
    if upward is None:
        (occ, origin), up = voxelize(points, res, dz), None
    else:
        occ, origin, up = voxelize(points, res, dz, upward)
    surface = standable(occ, dz, up=up)
    r = robot_xml()
    w = r.find("worldbody")
    count = 0

    def add(kind, group, i0, i1, j0, j1, z0, z1):
        nonlocal count
        E.SubElement(w, "geom", name=f"{kind}_{count}", type="box", group=str(group),
                     pos=f"{origin[0] + (i0 + i1) / 2 * res:.4f} {origin[1] + (j0 + j1) / 2 * res:.4f} {(z0 + z1) / 2:.4f}",
                     size=f"{(i1 - i0) * res / 2:.4f} {(j1 - j0) * res / 2:.4f} {(z1 - z0) / 2:.4f}",
                     rgba=COLORS[kind], friction=".8 .02 .01")
        count += 1

    for k in np.flatnonzero(surface.any(axis=(0, 1))):
        top = origin[2] + (k + 1) * dz
        # single-cell pits (cells the sparse cloud left without a surface) trap a foot: close them
        for i0, i1, j0, j1 in rectangles(ndimage.binary_closing(surface[:, :, k], np.ones((3, 3), bool)) | surface[:, :, k]):
            add("slab", SCENE_GROUP, i0, i1, j0, j1, top - 0.3, top)
    # Everything that is occupied and is not ground: walls, the sides of a stairwell, furniture, ceilings.
    # The height scan needs them as much as the contacts do: without the walls beside a narrow staircase it sees
    # a drop on both sides. Voxels just under a standable surface (the body of a step or slab) are ground.
    # 0.55 m below .. 0.15 m above a surface: the underside of a floor slab must not come back as a box that the
    # 0.5 m layering then lifts above the floor
    # ... in the column itself or a neighbouring one: the riser of a step is a vertical face whose own column
    # may have no upward-facing surface, and as a 0.5 m "wall" it would fence off every step
    ground = ndimage.binary_dilation(surface, structure=np.ones((3, 3, 15), bool), origin=(0, 0, 4))
    solid = occ & ~ground
    slab = int(round(0.5 / dz))
    for k0 in range(0, solid.shape[2], slab):
        layer = solid[:, :, k0: k0 + slab]
        if not layer.any():
            continue
        z0, z1 = origin[2] + k0 * dz, origin[2] + min(k0 + slab, solid.shape[2]) * dz
        for i0, i1, j0, j1 in rectangles(layer.any(axis=2)):
            add("wall", WALL_GROUP, i0, i1, j0, j1, z0, z1)
    E.ElementTree(r).write(folder / "scene.xml")
    (folder / "scene.json").write_text(json.dumps({**building.meta, "boxes": count}, ensure_ascii=False, indent=1))
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(folder / "scene.xml"))
    print("scene:", folder / "scene.xml", model.ngeom, "geoms;", "default route:", building.meta.get("start"), "->",
          building.meta.get("goal"))


if __name__ == "__main__":
    main()
