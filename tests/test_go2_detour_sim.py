"""The detour cases of go2_detour_sim.py (kinematic robot, ray-cast L1, the real Navigator), and the web service's
snapshot fields for the local map, the detour and 路被堵."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/local"))
from go2_detour_sim import KinematicGo2, case_world, run_case  # noqa: E402


@pytest.fixture(scope="module")
def results():
    return {}


def result(results, name):
    if name not in results:
        results[name] = run_case(name)
    return results[name]


def safe(r):
    """the guards were never overridden and the body never touched anything"""
    assert r["violations"] == 0 and r["sweep_violations"] == 0
    assert r["min_clear_obstacle"] > 0.1 and r["min_clear_wall"] > 0.1
    assert r["fault"] is None


def test_box_in_the_corridor_is_passed_and_the_route_rejoined(results):
    r = result(results, "box")
    safe(r)
    assert r["arrived"] and r["goal_error"] < 0.3
    assert r["detours"] >= 1 and any("回到原路线" in n for n in r["notes"])
    assert r["max_off_route_after_rejoin"] < 0.15
    # held: 3.5 s with the 0.55 m stop; 6.05 s since the stop is at 0.75 m and the slowest speed 0.2 m/s (2026-11-27)
    assert r["held_s"] < 7.0 and r["blocked_s"] == 0.0


def test_a_person_standing_in_a_narrow_corridor_blocks_then_leaves_no_ghost(results):
    r = result(results, "person_leaves")
    safe(r)
    assert r["detours"] == 0 and r["blocked_s"] > 1.0                  # waited and said so
    assert any("路被堵" in n for n in r["notes"])
    assert r["ghost_cells"] == 0                                         # cleared once the person left
    assert r["arrived"]


def test_a_person_crossing_only_holds_the_robot_briefly(results):
    r = result(results, "crossing")
    safe(r)
    assert r["arrived"] and r["detours"] == 0 and r["held_s"] < 2.5


def test_a_gap_too_narrow_is_never_squeezed_through(results):
    r = result(results, "narrow_gap")
    safe(r)
    assert not r["arrived"] and r["max_x"] < 5.8 - 0.35                 # the nose never reached the boxes
    assert r["blocked_s"] > 10.0 and any("路被堵" in n for n in r["notes"])


def test_two_boxes_two_detours_each_rejoining(results):
    r = result(results, "slalom")
    safe(r)
    assert r["arrived"] and r["detours"] >= 2
    assert sum("回到原路线" in n for n in r["notes"]) == 2
    assert r["max_off_route_after_rejoin"] < 0.15


def test_the_service_snapshot_carries_the_local_map_and_the_blocked_message():
    from go2_lidar import ObstacleGuard
    from go2_multifloor_real import SafetyGate
    from go2_multifloor_service import ARM_WORD, Service

    world, start, goal, _, _ = case_world("narrow_gap")
    robot = KinematicGo2(world, *start)
    gate = SafetyGate(allow_walk=True)
    s = Service(robot, world.building(), gate, clock=lambda: robot.t, guard=lambda: ObstacleGuard(body_height=0.37),
                nav_options={"relocalize": False, "body_height": 0.37})
    s.set_start({"floor": "F1", "position": list(start[:2]), "yaw_deg": 0.0})
    s.tick()
    s.arm({"confirm": ARM_WORD})
    s.go({"goal": {"floor": "F1", "position": list(goal)}})
    snap = None
    for _ in range(600):
        s.touch()
        s.tick()                                                         # also advances the robot
        snap = s.snapshot()
        if snap["blocked"]:
            break
    assert snap["blocked"].startswith("路被堵")
    assert snap["local_map"]["cells"] and snap["local_map"]["margin"]
    assert snap["local_map"]["floor"] == "F1" and snap["detour"] is None
    assert any("路被堵" in e["text"] for e in snap["events"])
