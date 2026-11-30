"""A procedural multi-storey test building: one description gives both the navigation map and the collision boxes.

    footprint   13.1 m x 8 m per floor, storeys 3.0 m apart, a partition wall with a doorway on every floor
    stairwell   in the corner x >= 9, y <= 2.5: a switchback staircase per storey
                  lane 1 (y 0..1.2)   flight A, going +x, 10 risers up to the half landing
                  landing             x 11.7..13.1, full stairwell width
                  lane 2 (y 1.3..2.5) flight B, going -x, 10 risers up to the next floor
    stairs      riser 0.15 m, tread 0.30 m (26.6 degrees), 1.2 m wide: inside Unitree's stated Go2 limits

It is a synthetic building, not a scan. build_demo() needs only numpy/scipy; the MuJoCo scene is written by
prepare_multifloor_sim.py from the same boxes.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt

from multifloor_map import Building, Connector, Floor, RobotLimits

X, Y = 13.1, 8.0                 # footprint
STOREY = 3.0
XS = 9.0                         # stairwell starts here
LANE = 1.2
RES = 0.1
INFLATE = 0.3                    # keep the robot centre this far from walls and edges
SLAB = 0.2
WALL = 0.1


def stair_dims(riser=0.15, tread=0.30, storey=STOREY):
    n = int(round(storey / 2 / riser))                 # risers per flight
    if abs(n * riser * 2 - storey) > 1e-6:
        raise ValueError("层高必须是两段楼梯踏步高的整数倍")
    return n, (n - 1) * tread                          # the last riser lands on the landing / the slab


def box(x0, x1, y0, y1, z0, z1, kind):
    return {"center": [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2],
            "half": [(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2], "kind": kind}


def partitions(level):
    """interior walls of one floor as (x0, x1, y0, y1); each leaves a doorway"""
    return {1: [(5.0, 5.1, 0.0, 5.2)], 2: [(5.0, 5.1, 3.4, 8.0)], 3: [(4.0, 4.1, 0.0, 4.6), (0.0, 2.6, 4.6, 4.7)]}.get(
        level, [(5.0, 5.1, 0.0, 5.2)] if level % 2 else [(5.0, 5.1, 3.4, 8.0)])


def build_demo(levels=3, riser=0.15, tread=0.30, limits: RobotLimits | None = None):
    """-> (Building, boxes, meta). boxes: collision geometry, world frame, Z up."""
    n, run = stair_dims(riser, tread)
    landing_x0, landing_x1 = XS + run, XS + run + 1.4
    if landing_x1 > X + 1e-9:
        raise ValueError("楼梯间放不下这组踏步尺寸")
    top = levels * STOREY
    boxes = [
        box(-WALL, 0, -WALL, Y + WALL, 0, top, "wall"), box(X, X + WALL, -WALL, Y + WALL, 0, top, "wall"),
        box(0, X, -WALL, 0, 0, top, "wall"), box(0, X, Y, Y + WALL, 0, top, "wall"),
        box(XS, X, 2.5, 2.6, 0, top, "wall"),                                   # stairwell | floor
        box(XS, landing_x0, LANE, LANE + 0.1, 0, top - STOREY + 1.0, "wall"),    # between the two lanes
        box(0, X, 0, Y, -SLAB, 0, "slab"),
    ]
    nx, ny = int(round(X / RES)) + 1, int(round(Y / RES)) + 1
    xs, ys = np.meshgrid(np.arange(nx) * RES, np.arange(ny) * RES, indexing="ij")
    floors, connectors = [], []
    lane1, lane2 = LANE / 2, LANE + 0.1 + LANE / 2
    for level in range(1, levels + 1):
        z = (level - 1) * STOREY
        fid = f"F{level}"
        if level > 1:                                                          # slab with the stairwell hole
            boxes += [box(0, XS, 0, Y, z - SLAB, z, "slab"), box(XS, X, 2.5, Y, z - SLAB, z, "slab")]
        walls = partitions(level)
        boxes += [box(x0, x1, y0, y1, z, z + 2.5, "wall") for x0, x1, y0, y1 in walls]
        blocked = [(XS, X, 0.0, 2.6)] + walls                                    # the stairwell is not floor
        if level < levels:
            for k in range(1, n):                                              # flight A (+x), then flight B (-x)
                boxes.append(box(XS + (k - 1) * tread, XS + k * tread, 0, LANE,
                                 z + k * riser - max(riser, 0.2), z + k * riser, "step"))
                boxes.append(box(landing_x0 - k * tread, landing_x0 - (k - 1) * tread, LANE + 0.1, 2.5,
                                 z + (n + k) * riser - max(riser, 0.2), z + (n + k) * riser, "step"))
            boxes.append(box(landing_x0, landing_x1, 0, 2.5, z + n * riser - SLAB, z + n * riser, "slab"))
            mid = (landing_x0 + landing_x1) / 2
            zl, zu = z + n * riser, z + STOREY
            connectors.append(Connector(
                id=f"S{level}{level + 1}", kind="stairs", lower=fid, upper=f"F{level + 1}", width=LANE,
                riser=riser, tread=tread, name=f"{level}–{level + 1} 层楼梯",
                path=[[XS - 0.6, lane1, z], [XS, lane1, z], [landing_x0, lane1, zl], [mid, lane1, zl],
                      [mid, lane2, zl], [landing_x0, lane2, zl], [XS, lane2, zu], [XS - 0.6, lane2, zu]]))
        else:
            boxes.append(box(XS, XS + 0.1, 0, LANE, z, z + 2.5, "wall"))       # top floor: close the open lane
        if level == 1:
            boxes.append(box(XS, XS + 0.1, LANE + 0.1, 2.5, 0, STOREY - 0.3, "wall"))   # no way under flight B
        occupied = np.zeros((nx, ny), bool)
        for x0, x1, y0, y1 in blocked:
            occupied |= (xs >= x0 - 1e-9) & (xs <= x1 + 1e-9) & (ys >= y0 - 1e-9) & (ys <= y1 + 1e-9)
        padded = np.pad(occupied, 1, constant_values=True)                     # the outer walls
        clearance = distance_transform_edt(~padded)[1:-1, 1:-1] * RES
        free = clearance > INFLATE
        floors.append(Floor(fid, level, z, free, np.full((nx, ny), z, np.float32), (0.0, 0.0), RES, f"{level} 层"))
    for f in floors:                                   # what a lidar at body height sees on each floor
        band = (f.elevation + 0.3, f.elevation + 0.5)
        walls = np.zeros((nx, ny), bool)
        for b in boxes:
            (cx, cy, cz), (hx, hy, hz) = b["center"], b["half"]
            if cz - hz < band[1] and cz + hz > band[0]:
                walls |= (xs >= cx - hx - RES / 2) & (xs <= cx + hx + RES / 2) & (ys >= cy - hy - RES / 2) & (ys <= cy + hy + RES / 2)
        f.walls = walls
    meta = {"synthetic": True, "footprint_m": [X, Y], "storey_m": STOREY, "risers_per_flight": n,
            "riser_m": riser, "tread_m": tread, "start": {"floor": "F1", "position": [1.5, 6.5]},
            "goal": {"floor": f"F{levels}", "position": [1.3, 2.0]}}
    return Building(floors, connectors, limits, "演示楼（程序生成）", meta), boxes, meta
