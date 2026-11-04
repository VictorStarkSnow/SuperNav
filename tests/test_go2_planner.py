"""Planning must not cut occupied corners or bridge disconnected floor components."""

import importlib.util
from pathlib import Path
import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy.ndimage import distance_transform_edt

spec = importlib.util.spec_from_file_location(
    "go2_planner_test",
    Path(__file__).resolve().parents[1] / "scripts/local/go2_planner.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def planner(free):
    p = module.Planner.__new__(module.Planner)
    p.free = np.array(free, dtype=bool)
    p.raw = p.free
    p.h = np.zeros(p.free.shape)
    p.origin = np.zeros(2)
    p.res = 0.1
    p.start = np.array([0.1, 0, 0.1])
    p.obstacles = []
    p.distance = distance_transform_edt(p.free) * p.res
    return p


def test_no_diagonal_corner_cutting():
    free = np.ones((12, 12), dtype=bool)
    free[5, :9] = False
    p = planner(free)
    r = p.plan([0.9, 0.1])
    points = np.array(r["path"])[:, [0, 2]]
    assert points[:, 1].max() >= 0.9
    for a, b in zip(points, points[1:]):
        assert p.clear_line(p.cell(a), p.cell(b))
        ca, cb = p.cell(a), p.cell(b)
        if ca[0] != cb[0] and ca[1] != cb[1]:
            assert p.free[ca[0], cb[1]] and p.free[cb[0], ca[1]]


def test_reject_disconnected_floor_and_invalid_segments():
    free = np.ones((12, 12), dtype=bool)
    free[5, :] = False
    p = planner(free)
    with pytest.raises(ValueError, match="不连通"):
        p.plan([0.9, 0.1])
    assert not p.clear_line((-1, 0), (2, 2))
    assert not p.clear_line((1, 1), (20, 20))
    with pytest.raises(ValueError):
        p.plan([50, 50])
