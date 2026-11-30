"""Multi-floor map, cross-floor planning and the route follower (no simulator, no robot)."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/local"))
from multifloor_demo import build_demo  # noqa: E402
from multifloor_map import Building, Connector, Floor, RobotLimits  # noqa: E402
from multifloor_nav import Pose, RouteFollower, wrap  # noqa: E402

START, GOAL = ("F1", [1.5, 6.5]), ("F3", [1.3, 2.0])


@pytest.fixture(scope="module")
def demo():
    return build_demo()[0]


def open_floor(fid, level, z, size=(60, 40)):
    free = np.ones(size, bool)
    free[[0, -1], :] = free[:, [0, -1]] = False
    return Floor(fid, level, z, free, np.full(size, z, np.float32), (0.0, 0.0), 0.1)


def stairs(cid, lower, upper, x, z0, z1, **kw):
    return Connector(cid, kw.pop("kind", "stairs"), lower, upper,
                     [[x, 1.0, z0], [x, 2.0, z0 + (z1 - z0) / 2], [x, 3.0, z1]], **kw)


def test_route_from_first_to_third_floor_takes_both_staircases(demo):
    route = demo.plan(START, GOAL)
    assert route["floors"] == ["F1", "F2", "F3"]
    assert [s["type"] for s in route["segments"]] == ["floor", "connector", "floor", "connector", "floor"]
    assert [s["connector"] for s in route["segments"] if s["type"] == "connector"] == ["S12", "S23"]
    assert route["climb_m"] == pytest.approx(6.0)
    # the pieces join: every segment starts where the previous one ended (within one grid cell)
    for a, b in zip(route["segments"], route["segments"][1:]):
        assert math.dist(a["path"][-1], b["path"][0]) < 0.11
    assert route["goal"]["position"][2] == pytest.approx(6.0)
    assert route["distance_m"] == pytest.approx(sum(s["distance_m"] for s in route["segments"]))


def test_route_down_is_the_reverse_floor_sequence(demo):
    route = demo.plan(GOAL, START)
    assert route["floors"] == ["F3", "F2", "F1"]
    assert all(s["direction"] == "down" and s["rise_m"] == pytest.approx(-3.0)
               for s in route["segments"] if s["type"] == "connector")


def test_same_floor_route_uses_no_connector(demo):
    route = demo.plan(("F2", [1.5, 6.5]), ("F2", [7.0, 6.0]))
    assert route["floors"] == ["F2"] and len(route["segments"]) == 1 and route["climb_m"] == 0


def test_floor_paths_stay_on_free_cells_of_their_floor(demo):
    for seg in demo.plan(START, GOAL)["segments"]:
        if seg["type"] == "floor":
            planner = demo.floors[seg["floor"]].planner
            assert all(planner.free[planner.cell(p[:2])] for p in seg["path"])
            assert all(p[2] == pytest.approx(demo.floors[seg["floor"]].elevation) for p in seg["path"])


def test_stairs_beyond_the_robot_limits_are_refused():
    building = build_demo(limits=RobotLimits(max_riser=0.12))[0]
    with pytest.raises(ValueError, match="踏步高"):
        building.plan(START, GOAL)
    assert building.plan(("F1", [1.5, 6.5]), ("F1", [7.0, 6.0]))["floors"] == ["F1"]   # the floor itself still works


def test_down_can_be_forbidden_while_up_is_allowed():
    building = build_demo(limits=RobotLimits(allow_down=False))[0]
    assert building.plan(START, GOAL)["floors"] == ["F1", "F2", "F3"]
    with pytest.raises(ValueError, match="下行"):
        building.plan(GOAL, START)


def test_cheaper_connector_wins_and_elevator_needs_permission():
    floors = [open_floor("A", 1, 0.0), open_floor("B", 2, 1.0)]
    near = stairs("near", "A", "B", 1.0, 0, 1)
    far = stairs("far", "A", "B", 5.0, 0, 1)
    lift = stairs("lift", "A", "B", 1.5, 0, 1, kind="elevator", cost_factor=0.1)
    b = Building(floors, [near, far, lift])
    assert [s["connector"] for s in b.plan(("A", [1.0, 0.5]), ("B", [1.0, 3.5]))["segments"] if s["type"] == "connector"] == ["near"]
    assert [s["connector"] for s in b.plan(("A", [5.0, 0.5]), ("B", [5.0, 3.5]))["segments"] if s["type"] == "connector"] == ["far"]
    with_lift = Building(floors, [near, far, lift], RobotLimits(kinds=("stairs", "ramp", "elevator")))
    assert [s["connector"] for s in with_lift.plan(("A", [1.0, 0.5]), ("B", [1.0, 3.5]))["segments"] if s["type"] == "connector"] == ["lift"]


def test_unreachable_goal_and_bad_inputs_are_errors(demo):
    floors = [open_floor("A", 1, 0.0), open_floor("B", 2, 3.0)]
    with pytest.raises(ValueError, match="没有机器人可走的路线"):
        Building(floors, []).plan(("A", [1.0, 1.0]), ("B", [1.0, 1.0]))
    with pytest.raises(ValueError, match="不存在"):
        demo.plan(("F9", [1, 1]), GOAL)
    with pytest.raises(ValueError, match="可行走区域"):
        demo.plan(START, ("F3", [11.0, 1.0]))          # inside the stairwell
    with pytest.raises(ValueError, match="出入口"):
        Building(floors, [Connector("x", "stairs", "A", "B", [[20.0, 20.0, 0], [1.0, 1.0, 3.0]])])


def test_save_and_load_give_the_same_routes(demo, tmp_path):
    demo.save(tmp_path / "b")
    again = Building.load(tmp_path / "b")
    assert list(again.floors) == list(demo.floors) and list(again.connectors) == list(demo.connectors)
    a, b = demo.plan(START, GOAL), again.plan(START, GOAL)
    assert a["floors"] == b["floors"] and a["distance_m"] == pytest.approx(b["distance_m"])
    assert again.limits == demo.limits and again.meta["goal"] == demo.meta["goal"]


def test_floor_at_height(demo):
    assert demo.floor_at(0.05) == "F1" and demo.floor_at(3.2) == "F2" and demo.floor_at(5.9) == "F3"
    assert demo.floor_at(1.5) is None                    # on the half landing


# ----------------------------------------------------------------------------- follower
def drive(follower, pose, seconds=400.0, dt=0.02, z_of=None, hold=lambda t, cmd: cmd):
    """a unicycle that does exactly what it is told; its height is the route's (or z_of(pose))"""
    log, t = [], 0.0
    while t < seconds:
        cmd = hold(t, follower.update(pose, t))
        log.append(cmd)
        if cmd.mode in ("done", "fault"):
            break
        yaw = wrap(pose.yaw + cmd.wz * dt)
        x, y = pose.x + cmd.vx * math.cos(yaw) * dt, pose.y + cmd.vx * math.sin(yaw) * dt
        z = follower.paths[follower.seg][follower.idx, 2] if z_of is None else z_of(x, y)
        pose = Pose(x, y, float(z), yaw)
        t += dt
    return log, pose


def test_follower_walks_the_whole_route_and_reports_floors(demo):
    route = demo.plan(START, GOAL)
    log, pose = drive(RouteFollower(route, demo), Pose(1.5, 6.5, 0.0, 0.0))
    assert log[-1].mode == "done" and log[-1].floor == "F3" and log[-1].progress == pytest.approx(1.0, abs=0.02)
    assert math.dist([pose.x, pose.y], GOAL[1]) < 0.25
    floors = [c.floor for c in log]
    assert [f for i, f in enumerate(floors) if i == 0 or f != floors[i - 1]] == ["F1", None, "F2", None, "F3"]
    assert all(c.gait == "stairs" for c in log if c.mode in ("align", "stairs"))
    assert all(c.gait == "walk" for c in log if c.mode == "walk")
    progress = [c.progress for c in log]
    assert all(b >= a - 1e-9 for a, b in zip(progress, progress[1:]))


def test_follower_faces_the_stairs_before_stepping_on(demo):
    route = demo.plan(START, GOAL)
    log, _ = drive(RouteFollower(route, demo), Pose(1.5, 6.5, 0.0, 0.0))
    modes = [c.mode for c in log]
    first_stairs = modes.index("stairs")
    assert modes[first_stairs - 1] == "align"
    assert all(c.vx == 0 for c in log if c.mode == "align")       # turning in place only


def test_follower_stays_clear_of_walls(demo):
    route = demo.plan(START, GOAL)
    follower = RouteFollower(route, demo)
    pose, t, worst = Pose(1.5, 6.5, 0.0, 0.0), 0.0, math.inf
    while t < 400:
        cmd = follower.update(pose, t)
        if cmd.mode == "done":
            break
        if cmd.floor:
            planner = demo.floors[cmd.floor].planner
            worst = min(worst, float(planner.clearance[planner.cell([pose.x, pose.y])]))
        yaw = wrap(pose.yaw + cmd.wz * 0.02)
        pose = Pose(pose.x + cmd.vx * math.cos(yaw) * 0.02, pose.y + cmd.vx * math.sin(yaw) * 0.02,
                    float(follower.paths[follower.seg][follower.idx, 2]), yaw)
        t += 0.02
    assert cmd.mode == "done" and worst > 0.0                    # never on an inflated-wall cell


def test_height_that_disagrees_with_the_route_is_a_fault(demo):
    route = demo.plan(START, GOAL)
    log, _ = drive(RouteFollower(route, demo), Pose(1.5, 6.5, 0.0, 0.0), z_of=lambda x, y: 0.0)   # never climbs
    assert log[-1].mode == "fault" and "高度" in log[-1].message and log[-1].vx == 0 and log[-1].wz == 0
    log, _ = drive(RouteFollower(route, demo, z_check=False), Pose(1.5, 6.5, 0.0, 0.0), z_of=lambda x, y: 0.0)
    assert log[-1].mode == "done"                                # the check can be turned off (drifting odometry)


def test_far_from_the_route_is_a_fault(demo):
    follower = RouteFollower(demo.plan(START, GOAL), demo)
    assert follower.update(Pose(6.0, 2.0, 0.0, 0.0), 0.0).mode == "fault"
    assert follower.update(Pose(1.5, 6.5, 0.0, 0.0), 1.0).mode == "fault"      # a fault latches


def stuck_on_stairs(t, cmd):
    """the robot does not move while it is told to go forward on the stairs"""
    if cmd.mode == "stairs":
        cmd.vx = 0.0
        cmd.wz = 0.0
    return cmd


def test_stall_on_stairs_is_a_fault_by_default(demo):
    follower = RouteFollower(demo.plan(START, GOAL), demo)
    log, _ = drive(follower, Pose(1.5, 6.5, 0.0, 0.0), hold=stuck_on_stairs)
    assert log[-1].mode == "fault" and "停滞" in log[-1].message


def test_stall_recovery_backs_off_a_limited_number_of_times(demo):
    follower = RouteFollower(demo.plan(START, GOAL), demo, stall_retries=2)
    log, _ = drive(follower, Pose(1.5, 6.5, 0.0, 0.0), hold=stuck_on_stairs)
    modes = [c.mode for c in log]
    backoffs = sum(1 for a, b in zip(modes, modes[1:]) if b == "backoff" and a != "backoff")
    assert backoffs == 2 and modes[-1] == "fault"
    back = [c.vx for c in log if c.mode == "backoff"]
    assert all(v <= 0 for v in back) and back[0] == 0 and min(back) < 0     # stands still first, then backs off


def test_stall_retries_count_per_place_and_come_back_to_one_side(demo):
    """a robot that gets stuck at every third metre of stairs gets its retries back after each place"""
    follower = RouteFollower(demo.plan(START, GOAL), demo, stall_retries=1)
    state = {"stuck_at": None, "freed": 0, "nudges": set()}

    def sticky(t, cmd):
        if cmd.mode == "stairs":
            if cmd.vy:
                state["nudges"].add(math.copysign(1, cmd.vy))
            here = follower.idx // 60                          # every 3 m of the staircase
            if state["stuck_at"] != here and follower.retries == 0:
                state["stuck_at"] = here
            if state["stuck_at"] == here and follower.retries == 0:
                cmd.vx = cmd.wz = cmd.vy = 0.0                 # stuck until the follower has backed off once
        return cmd

    log, _ = drive(follower, Pose(1.5, 6.5, 0.0, 0.0), hold=sticky)
    modes = [c.mode for c in log]
    assert modes[-1] == "done"
    assert sum(1 for a, b in zip(modes, modes[1:]) if b == "backoff" and a != "backoff") >= 3   # more than 1 in total
    assert state["nudges"] == {1.0}                            # first retry at a place goes to the left


def test_unknown_follower_parameter_is_rejected(demo):
    with pytest.raises(TypeError):
        RouteFollower(demo.plan(START, GOAL), demo, stairs_speed=1.0)


def test_building_can_be_assembled_from_floor_grids_and_a_stairs_description(tmp_path):
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location(
        "multifloor_build", Path(__file__).resolve().parents[1] / "scripts/local/multifloor_build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    free = np.ones((60, 40), bool)
    free[[0, -1], :] = free[:, [0, -1]] = False
    for name in ("f1", "f2"):
        np.savez(tmp_path / f"{name}.npz", free=free, origin=[10.0, 20.0], resolution=0.1)
    (tmp_path / "site.json").write_text(json.dumps({
        "name": "site",
        "floors": [{"id": "F1", "level": 1, "elevation": 0.0, "map": "f1.npz"},
                   {"id": "F2", "level": 2, "elevation": 1.2, "map": "f2.npz"}],
        "connectors": [{"id": "S12", "kind": "stairs", "lower": "F1", "upper": "F2", "riser": 0.15, "tread": 0.3,
                        "path": [[11.0, 21.0, 0.0], [11.0, 23.4, 1.2]]}],
        "limits": {"max_riser": 0.16},
    }))
    building = module.build(tmp_path / "site.json")
    route = building.plan(("F1", [14.0, 22.0]), ("F2", [14.0, 22.0]))
    assert route["floors"] == ["F1", "F2"] and route["goal"]["position"][2] == pytest.approx(1.2)


def test_importing_a_point_cloud_of_the_demo_building_recovers_floors_and_stairs():
    """sample the demo building's boxes as a scan would see them, import, and compare with the known building"""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "multifloor_import", Path(__file__).resolve().parents[1] / "scripts/local/multifloor_import.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    truth, boxes, _ = build_demo()
    rng = np.random.default_rng(0)
    pts = []
    for b in boxes:                                              # points on all six faces, ~3 cm apart
        c, h = np.array(b["center"]), np.array(b["half"])
        for axis in range(3):
            u, v = [k for k in range(3) if k != axis]
            n = int(4 * h[u] * h[v] / 0.03 ** 2) + 1
            for sign in (-1, 1):
                if b["kind"] == "step" and axis == 2 and sign == -1:
                    continue                                     # treads and risers, not the hollow underside
                p = np.empty((n, 3))
                p[:, axis] = c[axis] + sign * h[axis]
                p[:, u] = rng.uniform(c[u] - h[u], c[u] + h[u], n)
                p[:, v] = rng.uniform(c[v] - h[v], c[v] + h[v], n)
                pts.append(p)
    building = module.import_building(np.vstack(pts), "demo scan", log=lambda *_: None)
    assert [f.elevation for f in building.floors.values()] == pytest.approx([0.0, 3.0, 6.0], abs=0.05)
    stairs = [c for c in building.connectors.values() if c.kind == "stairs"]
    assert sorted((c.lower, c.upper) for c in stairs) == [("F1", "F2"), ("F2", "F3")]
    for c in stairs:
        assert c.riser == pytest.approx(0.15, abs=0.02) and c.rise == pytest.approx(3.0, abs=0.1)
        assert 20 < c.max_slope_deg < 40 and building.limits.refuses(c, "up") is None
        ours = truth.connectors[f"S{c.lower[1]}{c.upper[1]}"]
        assert math.dist(c.path[0][:2], ours.path[0][:2]) < 1.0 and math.dist(c.path[-1][:2], ours.path[-1][:2]) < 1.0
    route = building.plan(("F1", [1.5, 6.5]), ("F3", [1.3, 2.0]))
    assert route["floors"] == ["F1", "F2", "F3"]
    for f, g in zip(building.floors.values(), truth.floors.values()):   # free area agrees with the generator's
        assert abs(f.free.sum() - g.free.sum()) < 0.15 * g.free.sum()
    assert RouteFollower(route, building)                         # and the route is followable


def test_importer_does_not_take_the_back_of_a_ceiling_for_a_floor():
    """a scanned mesh is a shell: with face directions the ceiling's upper side is not a storey"""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "multifloor_import", Path(__file__).resolve().parents[1] / "scripts/local/multifloor_import.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(0)

    def sheet(z, n=60000):
        return np.column_stack([rng.uniform(0, 8, n), rng.uniform(0, 6, n), np.full(n, z)])

    floor, ceiling, roof = sheet(0.0), sheet(2.6), sheet(5.4)
    walls = np.column_stack([np.repeat([0.0, 8.0], 20000), rng.uniform(0, 6, 40000), rng.uniform(0, 5.4, 40000)])
    pts = np.vstack([floor, ceiling, roof, walls])
    upward = np.concatenate([np.ones(len(floor), bool), np.zeros(len(ceiling) + len(roof) + len(walls), bool)])
    blind = module.import_building(pts, log=lambda *_: None)
    assert len(blind.floors) == 3                                  # without directions every sheet looks like a floor
    seen = module.import_building(pts, log=lambda *_: None, upward=upward)
    assert [f.elevation for f in seen.floors.values()] == pytest.approx([0.0], abs=0.05)


def test_align_turns_at_least_at_the_minimum_rate(demo):
    route = demo.plan(START, GOAL)
    slow, _ = drive(RouteFollower(route, demo), Pose(1.5, 6.5, 0.0, 0.0))
    fast, _ = drive(RouteFollower(route, demo, min_turn=0.5), Pose(1.5, 6.5, 0.0, 0.0))
    assert min(abs(c.wz) for c in slow if c.mode == "align") < 0.5
    assert min(abs(c.wz) for c in fast if c.mode == "align") >= 0.5 and fast[-1].mode == "done"


def test_planning_limits_follow_the_simulated_policy_but_never_tighten_the_map():
    from multifloor_map import POLICY_LIMITS, suggest_route

    tall = build_demo(riser=0.1875, tread=0.30)[0]                # 18.75 cm steps: above the real-robot limit
    with pytest.raises(ValueError, match="踏步高"):
        tall.plan(START, GOAL)
    assert suggest_route(tall) is None                             # nothing usable: no default route
    assert build_demo(riser=0.1875, tread=0.30)[0].for_policy("rough").limits.max_riser == 0.16
    moe = build_demo(riser=0.1875, tread=0.30)[0].for_policy("moe")
    assert moe.limits.max_riser == POLICY_LIMITS["moe"]["max_riser"] and moe.plan(START, GOAL)["floors"] == ["F1", "F2", "F3"]
    route = suggest_route(moe)
    assert route["start"]["floor"] == "F1" and route["goal"]["floor"] == "F3"
    assert moe.plan((route["start"]["floor"], route["start"]["position"]), (route["goal"]["floor"], route["goal"]["position"]))
    generous = build_demo(limits=RobotLimits(max_riser=0.3))[0].for_policy("moe")
    assert generous.limits.max_riser == 0.3                        # a map that allows more keeps its own limit
    assert build_demo()[0].for_policy(None).limits.max_riser == 0.16
