"""Turn a scan of a multi-storey building (point cloud or mesh, metres, Z up) into a building map.

    points ─► voxels (10 cm x 10 cm x 5 cm) ─► standable surfaces: the top of every vertical run of occupied voxels
            that has free room for the robot above it
    floors      heights where a large standable area lies (peaks of area over height)
    per floor   free grid (standable at that height, away from obstacles), wall grid (occupied at body height)
    connectors  the standable voxels *between* two consecutive floors (steps, landings, ramps), grouped into
                connected staircases; each one that touches both floors gets a centre line (shortest path that
                prefers the middle), its portals on the two floors, and the step height measured along it

The idea of slicing a cloud by height and connecting slices where the ground continues is PCT Planner's (tomogram);
the floor detection by height histogram follows HOV-SG. This is an independent numpy/scipy implementation: no code
from either (PCT Planner is GPL-2.0).

    python scripts/local/multifloor_import.py --input scan.pcd --out data/go2/multifloor/cases/<name>/building
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

sys.path.insert(0, str(Path(__file__).resolve().parent))
from multifloor_map import Building, Connector, Floor, RobotLimits, suggest_route

NEIGHBOURS = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)]


# ----------------------------------------------------------------------------------------------- input
def read_pcd(path):
    """x, y, z of a PCD v0.7 file (ascii or binary; not binary_compressed)"""
    with open(path, "rb") as f:
        header = {}
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            if not line or line.startswith("#"):
                continue
            key, *values = line.split()
            header[key] = values
            if key == "DATA":
                break
        fields, sizes, counts = header["FIELDS"], list(map(int, header["SIZE"])), list(map(int, header.get("COUNT", ["1"] * len(header["FIELDS"]))))
        types = header["TYPE"]
        n = int(header["POINTS"][0])
        if header["DATA"][0] == "ascii":
            data = np.loadtxt(f, dtype=float, ndmin=2)
            return np.stack([data[:, fields.index(k)] for k in "xyz"], axis=1)
        if header["DATA"][0] != "binary":
            raise ValueError("只支持 ascii 和 binary 的 PCD")
        code = {("F", 4): "<f4", ("F", 8): "<f8", ("U", 1): "u1", ("U", 2): "<u2", ("U", 4): "<u4", ("I", 1): "i1",
                ("I", 2): "<i2", ("I", 4): "<i4"}
        dtype = np.dtype([(name, code[(t, s)], (c,)) for name, t, s, c in zip(fields, types, sizes, counts)])
        raw = np.frombuffer(f.read(n * dtype.itemsize), dtype=dtype, count=n)
        return np.stack([raw[k][:, 0].astype(float) for k in "xyz"], axis=1)


def read_scan(path, spacing=0.03):
    """-> (points, upward). Points of a .pcd, or points sampled every ~`spacing` m on the surface of a mesh
    (.ply/.obj/.glb...). `upward` (mesh only, else None): whether the surface at each point faces up. A scanned
    mesh is a shell, so the back of a ceiling is a flat surface with room above it, exactly like a floor; the
    face normal is what tells them apart."""
    path = Path(path)
    upward = None
    if path.suffix.lower() == ".pcd":
        pts = read_pcd(path)
    else:
        import trimesh

        mesh = trimesh.load(path, force="mesh", process=False, skip_materials=True)
        if len(mesh.faces) == 0:
            pts = np.asarray(mesh.vertices, float)
        else:
            count = int(min(2e7, max(1e4, mesh.area / spacing ** 2)))
            pts, face = trimesh.sample.sample_surface(mesh, count, seed=0)
            pts = np.asarray(pts, float)
            upward = np.asarray(mesh.face_normals)[face, 2] > 0.3
    keep = np.isfinite(pts).all(axis=1)
    return pts[keep], (None if upward is None else upward[keep])


def read_points(path, spacing=0.03):
    return read_scan(path, spacing)[0]


# ----------------------------------------------------------------------------------------------- geometry
def voxelize(points, res=0.1, dz=0.05, upward=None):
    """-> (occupancy, origin), and with `upward` also the voxels that hold an upward-facing surface"""
    lo = np.floor(points.min(axis=0) / [res, res, dz]) * [res, res, dz] - [res, res, dz]
    idx = np.floor((points - lo) / [res, res, dz]).astype(int)
    shape = idx.max(axis=0) + 2
    occ = np.zeros(shape, bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    if upward is None:
        return occ, lo
    up = np.zeros(shape, bool)
    up[idx[upward, 0], idx[upward, 1], idx[upward, 2]] = True
    return occ, lo, up


def standable(occ, dz, step=0.2, headroom=0.5, up=None):
    """voxels the robot can stand on: top of a vertical run (gaps up to `step` closed) with `headroom` free above;
    with `up` (voxels holding an upward-facing surface) the top must be such a surface, not the back of a ceiling"""
    gap, room = int(round(step / dz)), int(round(headroom / dz))
    closed = ndimage.binary_closing(occ, structure=np.ones((1, 1, gap + 1), bool))
    closed |= occ
    above = np.zeros_like(closed)
    above[:, :, :-1] = closed[:, :, 1:]
    top = closed & ~above
    blocked = np.zeros_like(closed)
    for k in range(1, room + 1):                         # anything within the headroom above the top
        blocked[:, :, :-k] |= closed[:, :, k:]
    surface = top & ~blocked
    if up is not None:
        near = ndimage.binary_dilation(up, structure=np.ones((1, 1, 3), bool))     # within one voxel in height
        surface &= near
    return surface


def find_floors(surface, dz, z0, min_fraction=0.25, min_gap=1.5):
    """heights (voxel index) of the storeys: peaks of standable area over height, largest first, >= min_gap apart"""
    area = surface.sum(axis=(0, 1)).astype(float)
    smooth = np.convolve(area, np.ones(3), mode="same")
    floors = []
    for k in np.argsort(-smooth):
        if smooth[k] < min_fraction * smooth.max():
            break
        if all(abs(k - f) * dz >= min_gap for f in floors):
            near = np.arange(max(0, k - 1), min(len(area), k + 2))
            floors.append(int(near[area[near].argmax()]))          # the layer that really holds the floor
    return sorted(floors)


def simplify(points, eps):
    """Douglas-Peucker on a 3D polyline"""
    points = np.asarray(points, float)
    if len(points) < 3:
        return points
    a, b = points[0], points[-1]
    ab = b - a
    t = np.clip((points - a) @ ab / max(ab @ ab, 1e-12), 0, 1)
    d = np.linalg.norm(points - (a + t[:, None] * ab), axis=1)
    i = int(d.argmax())
    if d[i] <= eps:
        return np.array([a, b])
    return np.vstack([simplify(points[: i + 1], eps)[:-1], simplify(points[i:], eps)])


def measure_riser(points, xyz, res):
    """step height of a staircase from the raw points near its centre line: treads are horizontal, so the heights
    of the points pile up at the tread levels; the riser is the usual spacing of those piles. 0.0 = no steps (ramp)."""
    from scipy.signal import find_peaks
    from scipy.spatial import cKDTree

    near = cKDTree(xyz[:, :2]).query(points[:, :2], distance_upper_bound=2.5 * res)[0] < np.inf
    z = points[near, 2]
    z = z[(z > xyz[:, 2].min() - 0.1) & (z < xyz[:, 2].max() + 0.1)]
    if len(z) < 200:
        return 0.0
    hist, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + 0.01, 0.01))
    smooth = ndimage.gaussian_filter1d(hist.astype(float), 1.0)
    floor_level = np.median(smooth[smooth > 0])                # what a slope or scattered points look like
    peaks, _ = find_peaks(smooth, distance=6, prominence=1.5 * floor_level)   # stands out locally
    gaps = np.diff(edges[peaks])
    gaps = gaps[gaps < 0.35]                                   # consecutive treads, not landing-to-landing
    if len(gaps) < 4:
        return 0.0
    riser = float(np.median(gaps))
    return riser if np.mean(np.abs(gaps - riser) < 0.03) > 0.6 else 0.0   # evenly spaced, else it is not stairs


def smooth_heights(xyz, window=1.2):
    """heights along a path averaged over `window` metres of travel: steps become the slope of the flight"""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1))])
    out = xyz.copy()
    for n in range(len(xyz)):
        out[n, 2] = xyz[np.abs(s - s[n]) <= window / 2, 2].mean()
    return out


def connectors_between(surface, lower_k, upper_k, tol, dz, res, origin, step, name, min_half_width=0.25):
    """staircases / ramps joining two consecutive floors: [(path voxels (i, j, k) from lower to upper, info)]"""
    nx, ny, nz = surface.shape
    band = np.zeros_like(surface)
    band[:, :, lower_k + tol + 1: upper_k - tol] = surface[:, :, lower_k + tol + 1: upper_k - tol]
    near_low = np.zeros_like(surface)
    near_low[:, :, max(0, lower_k - tol): lower_k + tol + 1] = surface[:, :, max(0, lower_k - tol): lower_k + tol + 1]
    near_up = np.zeros_like(surface)
    near_up[:, :, upper_k - tol: upper_k + tol + 1] = surface[:, :, upper_k - tol: upper_k + tol + 1]
    clearance = ndimage.distance_transform_edt((band | near_low | near_up).any(axis=2)) * res
    # the robot needs width: a sloping beam, a handrail or the rim of a slab is connected ground one cell wide,
    # so a connector voxel must have ground within a step of its own height in most of the cells around it
    reach = int(round(step / dz))
    lo, hi = max(0, lower_k - tol - reach), min(nz, upper_k + tol + reach + 1)
    ground = ndimage.binary_dilation(surface[:, :, lo:hi], structure=np.ones((1, 1, 2 * reach + 1), bool))
    size = 2 * int(round(min_half_width / res)) + 1
    support = ndimage.uniform_filter(ground.astype(np.float32), size=(size, size, 1), mode="constant")
    band[:, :, lo:hi] &= support >= 0.8                       # ground at about this height nearly all around
    del ground, support
    # distance to the edge of the stairs themselves. The floor under and around a staircase is ground too, so
    # clearance in the floor plan says nothing here; without this the centre line hugs the side of the flight.
    lane = ndimage.distance_transform_edt(band.any(axis=2)) * res
    nodes = np.argwhere(band)
    if len(nodes) == 0:
        return []
    ident = -np.ones(surface.shape, np.int64)
    ident[band] = np.arange(len(nodes))
    reach = int(round(step / dz))
    rows, cols, costs = [], [], []
    touches_low, touches_up = np.zeros(len(nodes), bool), np.zeros(len(nodes), bool)
    i, j, k = nodes.T
    for di, dj in NEIGHBOURS:
        for dk in range(-reach, reach + 1):
            i2, j2, k2 = i + di, j + dj, k + dk
            ok = (i2 >= 0) & (i2 < nx) & (j2 >= 0) & (j2 < ny) & (k2 >= 0) & (k2 < nz)
            a = np.flatnonzero(ok)
            touches_low[a[near_low[i2[a], j2[a], k2[a]]]] = True
            touches_up[a[near_up[i2[a], j2[a], k2[a]]]] = True
            b = ident[i2[a], j2[a], k2[a]]
            keep = b >= 0
            a, b = a[keep], b[keep]
            rows.append(a)
            cols.append(b)
            costs.append(math.hypot(di, dj) * res * (1 + 0.18 / np.maximum(lane[i[b], j[b]], 0.05) ** 2))
    graph = coo_matrix((np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))), shape=(len(nodes),) * 2).tocsr()
    count, label = connected_components(graph, directed=False)
    found = []
    for c in range(count):
        members = np.flatnonzero(label == c)
        starts, ends = members[touches_low[members]], members[touches_up[members]]
        if len(starts) == 0 or len(ends) == 0:
            continue
        dist, pred, _ = dijkstra(graph, directed=True, indices=starts, return_predecessors=True, min_only=True)
        end = ends[dist[ends].argmin()]
        if not np.isfinite(dist[end]):
            continue
        chain = [end]
        while pred[chain[-1]] >= 0:
            chain.append(pred[chain[-1]])
        cells = nodes[chain[::-1]]
        width = 2 * float(np.percentile(lane[cells[:, 0], cells[:, 1]], 75))
        found.append((cells, {"width": width, "cells": int(len(members))}))
    return found


# ----------------------------------------------------------------------------------------------- main
def import_building(points, name="", res=0.1, dz=0.05, inflate=0.25, step=0.2, headroom=0.5, min_fraction=0.25,
                    limits: RobotLimits | None = None, log=print, upward=None):
    if upward is None:
        (occ, origin), up = voxelize(points, res, dz), None
    else:
        occ, origin, up = voxelize(points, res, dz, upward)
    surface = standable(occ, dz, step, headroom, up)
    tol = 2                                                    # a floor is flat within +-10 cm
    levels = find_floors(surface, dz, origin[2], min_fraction)
    if not levels:
        raise ValueError("没有找到楼层")
    height_of = lambda k: float(origin[2] + (k + 0.5) * dz)   # centre of voxel k: within dz/2 of the surface  # noqa: E731
    centre = lambda i, j: (origin[0] + (i + 0.5) * res, origin[1] + (j + 0.5) * res)  # noqa: E731
    grid_origin = (float(origin[0] + res / 2), float(origin[1] + res / 2))
    floors, masks = [], []
    for n, kf in enumerate(levels, 1):
        slab = surface[:, :, max(0, kf - tol): kf + tol + 1]
        on_floor = slab.any(axis=2)
        height = np.where(on_floor, origin[2] + (max(0, kf - tol) + slab.argmax(axis=2) + 0.5) * dz, height_of(kf))
        on_floor = ndimage.binary_closing(on_floor, np.ones((3, 3), bool)) | on_floor       # pinholes of the scan
        walls = occ[:, :, kf + int(round(0.2 / dz)): kf + int(round(0.5 / dz)) + 1].any(axis=2)
        open_space = on_floor & ~walls
        free = ndimage.distance_transform_edt(open_space) * res > inflate
        labels, count = ndimage.label(free, structure=np.ones((3, 3)))
        if count:                                                 # drop specks (table tops, scan noise)
            sizes = ndimage.sum(free, labels, range(1, count + 1))
            free = np.isin(labels, 1 + np.flatnonzero(sizes * res * res >= 1.0))
        floors.append(Floor(f"F{n}", n, height_of(kf), free, height.astype(np.float32), grid_origin, res, f"{n} 层",
                            walls))
        masks.append(open_space)
        log(f"F{n}: z = {height_of(kf):.2f} m, 可行走 {free.sum() * res * res:.0f} m²")
    connectors = []
    for a, b, ka, kb in zip(floors, floors[1:], levels, levels[1:]):
        found = connectors_between(surface, ka, kb, tol, dz, res, origin, step, name)
        for cells, info in sorted(found, key=lambda f: -f[1]["cells"]):
            xyz = np.array([[*centre(i, j), height_of(k)] for i, j, k in cells])
            info["riser"] = measure_riser(points, xyz, res)
            info["kind"] = "stairs" if info["riser"] > 0 else "ramp"
            line = simplify(smooth_heights(xyz), 0.12)
            portals = []
            for floor, end, towards in ((a, xyz[0], xyz[min(len(xyz) - 1, 6)]), (b, xyz[-1], xyz[max(0, len(xyz) - 7)])):
                free_cells = np.argwhere(floor.free)
                if len(free_cells) == 0:
                    break
                pos = np.asarray(floor.origin) + free_cells * res
                away = end[:2] - towards[:2]                       # step back from the stairs onto the floor
                away /= max(np.linalg.norm(away), 1e-6)
                d = np.linalg.norm(pos - (end[:2] + 0.5 * away), axis=1)
                best = int(d.argmin())
                if d[best] > 1.5:
                    break
                portals.append([float(pos[best, 0]), float(pos[best, 1]), floor.elevation])
            if len(portals) < 2:
                log(f"  {a.id}-{b.id}: 一处连接（{info['cells']} 格，两端 {xyz[0].round(1).tolist()} / "
                    f"{xyz[-1].round(1).tolist()}）的出入口 1.5 m 内没有可行走区域，已忽略")
                continue
            cid = f"S{a.level}{b.level}" + ("" if not any(c.lower == a.id for c in connectors) else
                                           "abcdefgh"[sum(c.lower == a.id for c in connectors)])
            path = [portals[0]] + [[float(v) for v in p] for p in line] + [portals[1]]
            c = Connector(cid, info["kind"], a.id, b.id, path, width=round(info["width"], 2),
                          riser=round(info["riser"], 3), name=f"{a.level}–{b.level} 层{'楼梯' if info['kind'] == 'stairs' else '坡道'}")
            connectors.append(c)
            log(f"  {cid}: {info['kind']} {a.id}→{b.id}, 长 {c.length:.1f} m, 踏步高 {c.riser:.2f} m, "
                f"宽约 {c.width:.1f} m, 最大坡度 {c.max_slope_deg:.0f}°")
    meta = {"imported": True, "resolution_m": res, "voxel_height_m": dz, "points": int(len(points))}
    building = Building(floors, connectors, limits, name, meta)
    route = suggest_route(building)
    if route:
        building.meta.update(route)
    return building


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--input", type=Path, required=True, help=".pcd point cloud or a mesh; metres, Z up")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", default="")
    p.add_argument("--resolution", type=float, default=0.1)
    p.add_argument("--inflate", type=float, default=0.25, help="keep the robot centre this far from obstacles (m)")
    p.add_argument("--min-floor-fraction", type=float, default=0.25,
                   help="a storey has at least this fraction of the largest storey's standable area")
    p.add_argument("--map3d", type=float, default=0.05, metavar="SPACING",
                   help="also keep the scan itself, one point per SPACING m voxel, as the 3D map the robot localizes "
                        "against on stairs (building/map3d.npz); 0: no 3D map")
    a = p.parse_args()
    pts, upward = read_scan(a.input)
    print(f"{len(pts)} points, bbox {pts.min(0).round(2).tolist()} .. {pts.max(0).round(2).tolist()}")
    b = import_building(pts, a.name or a.input.stem, a.resolution, inflate=a.inflate, min_fraction=a.min_floor_fraction,
                        upward=upward)
    if a.map3d > 0:
        from go2_lidar import voxel_downsample

        b.cloud = voxel_downsample(pts, a.map3d)
    b.save(a.out)
    print(json.dumps(b.meta, ensure_ascii=False))
