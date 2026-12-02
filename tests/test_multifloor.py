"""Multi-floor map, cross-floor planning and the route follower (no simulator, no robot)."""

import dataclasses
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


def test_held_back_by_a_guard_on_the_stairs_is_not_a_stall(demo):
    """2026-11-30: the depth camera held the robot on the first step for 7 s; the follower, seeing no progress,
    faulted it as stalled. Steps the navigator held back (hold()) start the stall timer afresh; once let go a
    real stall is still a fault."""
    follower = RouteFollower(demo.plan(START, GOAL), demo)
    held = {"since": None}

    def guarded(t, cmd):
        if cmd.mode == "stairs":
            held["since"] = t if held["since"] is None else held["since"]
            if t - held["since"] < 10.0:                       # the guard holds it for 10 s, then lets it walk
                cmd.vx = cmd.wz = 0.0
                follower.hold()
        return cmd
    log, _ = drive(follower, Pose(1.5, 6.5, 0.0, 0.0), hold=guarded)
    assert log[-1].mode == "done"
    follower = RouteFollower(demo.plan(START, GOAL), demo)
    log, _ = drive(follower, Pose(1.5, 6.5, 0.0, 0.0), hold=stuck_on_stairs)    # not held: stuck
    assert log[-1].mode == "fault" and "停滞" in log[-1].message


def test_turning_on_the_steps_is_limited_but_not_on_a_landing(demo):
    """step_max_wz: on the steps (route grade > step_grade) the turn is at most that; on a flat landing of the same
    connector (where a U-shaped staircase turns round) it is not"""
    route = demo.plan(START, GOAL)
    f = RouteFollower(route, demo, step_max_wz=0.12)
    seg = next(i for i, s in enumerate(f.segments) if s["type"] == "connector")
    f.seg, f.idx, f.phase = seg, 40, "follow"
    path = f.paths[seg]
    assert f._on_steps(path)
    p = path[f.idx]
    off = Pose(float(p[0]), float(p[1]) + 0.3, float(p[2]), 0.0)           # 0.3 m off the centre line
    cmd = f.update(off, 0.0)
    free = RouteFollower(route, demo)
    free.seg, free.idx, free.phase = seg, 40, "follow"
    assert abs(free.update(off, 0.0).wz) > 0.12 >= abs(cmd.wz) > 0
    flat = path.copy()
    flat[:, 2] = flat[0, 2]                                              # the same place, level: a landing
    assert not f._on_steps(flat)


def test_backward_stair_descent_faces_up_the_stairs_and_walks_backwards(demo):
    """stair_down_facing="backward" (Unitree's stair mode 1 goes down this way): on a down flight the robot first
    turns its back to the stairs, then walks backwards (vx < 0, at most stair_back_speed) along the centre line,
    facing up them; the floors in between and the route up are unchanged"""
    route = demo.plan(GOAL, START)
    f = RouteFollower(route, demo, stair_down_facing="backward")
    pose = Pose(GOAL[1][0], GOAL[1][1], 6.0, 0.0)
    seen = []
    log, pose = drive(f, pose, hold=lambda t, cmd: (seen.append((f.seg, cmd)), cmd)[1])
    assert log[-1].mode == "done" and math.dist([pose.x, pose.y], START[1]) < 0.25
    on_stairs = [(s, c) for s, c in seen if c.mode == "stairs"]
    assert on_stairs and all(-0.15 - 1e-9 <= c.vx <= 0 for _, c in on_stairs)
    assert sum(c.vx < 0 for _, c in on_stairs) > 0.9 * len(on_stairs)
    assert any(c.mode == "align" and c.message == "背对楼梯" for _, c in seen)
    assert all(c.vx >= 0 for _, c in seen if c.mode == "walk")


def test_backward_stair_descent_heads_with_its_back_along_the_stairs(demo):
    """mid-flight, the body faces up the stairs: the heading error is measured from the tail"""
    route = demo.plan(GOAL, START)
    f = RouteFollower(route, demo, stair_down_facing="backward")
    seg = next(i for i, s in enumerate(f.segments) if s["type"] == "connector")
    f.seg, f.idx, f.phase = seg, 40, "follow"
    path = f.paths[seg]
    down = math.atan2(path[50, 1] - path[40, 1], path[50, 0] - path[40, 0])
    p = path[40]
    facing_up = f.update(Pose(float(p[0]), float(p[1]), float(p[2]), wrap(down + math.pi)), 0.0)
    assert facing_up.vx < 0 and abs(facing_up.wz) < 0.2
    facing_down = f.update(Pose(float(p[0]), float(p[1]), float(p[2]), down), 0.0)
    assert facing_down.vx == 0 and abs(facing_down.wz) > 0.5      # wrong way round: turn first


def test_backward_only_changes_the_way_down(demo):
    up = RouteFollower(demo.plan(START, GOAL), demo, stair_down_facing="backward")
    log, _ = drive(up, Pose(1.5, 6.5, 0.0, 0.0))
    assert log[-1].mode == "done" and all(c.vx >= 0 for c in log)


def test_stair_off_path_allows_more_room_on_stairs_only(demo):
    """stair_off_path: on a connector the fault distance is that (2026-12-02: 0.81 m off on the landing faulted
    the real Go2); on a floor off_path still applies"""
    route = demo.plan(START, GOAL)
    seg = next(i for i, s in enumerate(RouteFollower(route, demo).segments) if s["type"] == "connector")

    def at_stairs(**kw):
        f = RouteFollower(route, demo, **kw)
        f.seg, f.idx, f.phase = seg, 40, "follow"
        p = f.paths[seg][40]
        return f.update(Pose(float(p[0]), float(p[1]) + 1.0, float(p[2]), 0.0), 0.0)

    assert at_stairs().mode == "fault"                           # 1.0 m > 0.8
    assert at_stairs(stair_off_path=1.2).mode != "fault"
    assert at_stairs(stair_off_path=0.9).mode == "fault"
    f = RouteFollower(route, demo, stair_off_path=1.2)            # on the floor: 0.8 as before
    p = f.paths[0][20]
    assert f.update(Pose(float(p[0]), float(p[1]) + 1.0, float(p[2]), 0.0), 0.0).mode == "fault"


def _stuck_turner(t, cmd):
    """the real Go2 on steps (2026-12-02): standing, it ignores a turn of 0.12 rad/s; walking, it turns"""
    if cmd.mode == "stairs" and cmd.vx == 0 and abs(cmd.wz) <= 0.12 + 1e-9:
        return dataclasses.replace(cmd, wz=0.0)
    return cmd


def _off_line_on_steps(demo, **kw):
    route = demo.plan(START, GOAL)
    f = RouteFollower(route, demo, step_max_wz=0.12, **kw)
    seg = next(i for i, s in enumerate(f.segments) if s["type"] == "connector")
    f.seg, f.idx, f.phase = seg, 20, "follow"
    path = f.paths[seg]
    up = math.atan2(path[30, 1] - path[20, 1], path[30, 0] - path[20, 0])
    side = np.array([-math.sin(up), math.cos(up)])
    p = path[20, :2] + 0.4 * side                           # 0.4 m to the left of the centre line ...
    return f, seg, Pose(float(p[0]), float(p[1]), float(path[20, 2]), wrap(up + 0.15))   # ... heading a bit left


def test_on_the_steps_a_large_heading_error_is_turned_walking_not_standing(demo):
    """2026-12-02, real Go2: 0.4 m off the centre line mid-flight, the heading error was above stair_stop_turn;
    standing still and turning at step_max_wz the robot never got round (20 s). With stair_creep it walks on
    slowly while turning and finishes the flight"""
    f, seg, pose = _off_line_on_steps(demo)
    cmd = f.update(pose, 0.0)
    assert cmd.mode == "stairs" and cmd.vx == 0 and 0 < abs(cmd.wz) <= 0.12     # the old behaviour: turn standing
    log, _ = drive(f, pose, seconds=30.0, hold=_stuck_turner)
    assert f.seg == seg and all(c.vx == 0 for c in log)                          # ... and stuck there

    f, seg, pose = _off_line_on_steps(demo, stair_creep=0.1)
    cmd = f.update(pose, 0.0)
    assert cmd.mode == "stairs" and cmd.vx == pytest.approx(0.1) and 0 < abs(cmd.wz) <= 0.12
    log, _ = drive(f, pose, seconds=120.0, hold=_stuck_turner)
    assert f.seg > seg and not f.fault                                           # off the flight, no fault


def test_stair_creep_still_turns_in_place_when_the_wrong_way_round(demo):
    f, seg, _ = _off_line_on_steps(demo, stair_creep=0.1)
    p = f.paths[seg][20]
    up = math.atan2(f.paths[seg][30, 1] - p[1], f.paths[seg][30, 0] - p[0])
    cmd = f.update(Pose(float(p[0]), float(p[1]), float(p[2]), wrap(up + math.pi)), 0.0)     # facing down a flight up
    assert cmd.vx == 0 and cmd.wz != 0


def _on_landing(demo, yaw_off, **kw):
    """the demo's U-shaped stairs: on the landing 0.3 m (along the route) before the second flight's first step,
    turned yaw_off from that flight's direction"""
    f = RouteFollower(demo.plan(START, GOAL), demo, step_max_wz=0.12, stair_creep=0.3, **kw)
    seg = next(i for i, s in enumerate(f.segments) if s["type"] == "connector")
    path = f.paths[seg]
    f.seg, f.phase = seg, "follow"
    first = next(i for i in range(70, len(path)) if f._on_steps(path, i))          # the second flight's first step
    f.idx = first - 6
    flight = math.atan2(path[first + 16, 1] - path[first, 1], path[first + 16, 0] - path[first, 0])
    p = path[f.idx]
    return f, seg, Pose(float(p[0]), float(p[1]), float(p[2]), wrap(flight + yaw_off)), flight


def test_on_the_landing_the_robot_faces_the_next_flight_before_stepping_on(demo):
    """2026-12-02, real Go2: it left the landing 50 deg short of the second flight's direction, walked up it crooked
    (turning at most step_max_wz on the steps) into the side. landing_align: stop on the landing and turn there, at
    the full max_wz, until facing along the flight"""
    # 0.4 rad off the flight; the look-ahead point is nearer ahead, so following it the robot walks on turning
    f, seg, pose, flight = _on_landing(demo, 0.4)
    cmd = f.update(pose, 0.0)
    assert cmd.mode == "stairs" and cmd.vx > 0                                   # without: walks on, still turning
    f, seg, pose, flight = _on_landing(demo, 0.4, landing_align=0.5)
    cmd = f.update(pose, 0.0)
    assert cmd.mode == "align" and cmd.vx == 0 and abs(cmd.wz) > 0.12 and cmd.message == "平台上对准下一段楼梯"
    seen = []
    log, _ = drive(f, pose, seconds=60.0,
                   hold=lambda t, c: (f.seg == seg and seen.append((f.idx, f._on_steps(f.paths[seg]), c)), c)[1])
    assert f.seg > seg and not f.fault
    first_step = next(c for i, on, c in seen if on and c.mode == "stairs" and i > 100)
    assert first_step.vx > 0                                                     # faced: walks straight up
    assert not any(c.mode == "align" for i, on, c in seen if on)                 # never turns on the spot on steps
    # facing the flight already: no stop on the landing
    f, seg, pose, _ = _on_landing(demo, 0.05, landing_align=0.5)
    assert f.update(pose, 0.0).mode == "stairs"
    # before the first flight (the start of the connector) the segment's own align phase is unchanged
    f = RouteFollower(demo.plan(START, GOAL), demo, landing_align=0.5)
    log, _ = drive(f, Pose(1.5, 6.5, 0.0, 0.0))
    assert log[-1].mode == "done"
    assert sum(c.message == "平台上对准下一段楼梯" for c in log) >= 1


def test_on_the_landing_backward_descent_turns_its_back_to_the_next_flight(demo):
    route = demo.plan(GOAL, START)
    f = RouteFollower(route, demo, stair_down_facing="backward", step_max_wz=0.12, stair_creep=0.3,
                      landing_align=0.5)
    log, pose = drive(f, Pose(GOAL[1][0], GOAL[1][1], 6.0, 0.0), hold=_stuck_turner)
    assert log[-1].mode == "done" and math.dist([pose.x, pose.y], START[1]) < 0.25
    assert any(c.message == "平台上背对下一段楼梯" for c in log)


def test_on_the_steps_facing_the_side_the_robot_backs_off_while_turning(demo):
    """2026-12-02, real Go2, second flight going up: 0.48 m off the centre line, facing the side (~75 deg off); told to
    turn standing at 0.12 rad/s it did not move for 13 s. stair_back_max_err: back off at stair_creep while turning
    (away from the side, towards the line), then walk on"""
    def facing_the_side(**kw):
        f, seg, pose = _off_line_on_steps(demo, stair_creep=0.3, **kw)
        return f, seg, Pose(pose.x, pose.y, pose.z, wrap(pose.yaw + 0.85))     # 0.4 m left, turned 1 rad left

    f, seg, pose = facing_the_side()
    cmd = f.update(pose, 0.0)
    assert cmd.vx == 0 and 0 < abs(cmd.wz) <= 0.12                               # the old behaviour: turn standing
    log, _ = drive(f, pose, seconds=30.0, hold=_stuck_turner)
    assert f.seg == seg and all(c.vx == 0 for c in log)                          # ... and stuck
    f, seg, pose = facing_the_side(stair_back_max_err=2.0)
    cmd = f.update(pose, 0.0)
    assert cmd.mode == "stairs" and cmd.vx == pytest.approx(-0.3) and 0 < abs(cmd.wz) <= 0.12
    log, _ = drive(f, pose, seconds=120.0, hold=_stuck_turner)
    assert f.seg > seg and not f.fault
    # the wrong way round altogether (beyond stair_back_max_err): still turns standing
    f, seg, pose = _off_line_on_steps(demo, stair_creep=0.3, stair_back_max_err=2.0)
    assert f.update(Pose(pose.x, pose.y, pose.z, wrap(pose.yaw + math.pi)), 0.0).vx == 0


# site_1027_stair_office's U-shaped stairs (connector S12) as surveyed until 2026-12-02: the route reaches each flight
# from the landing at an angle; and as squared off since (each flight met along its own centre line, y 16.05 / 17.45)
S12_DIAGONAL = [[-5.25, 16.05, -0.27], [-4.75, 16.05, 0.03], [-4.15, 16.05, 0.18], [-2.35, 16.05, 1.23],
                [-1.65, 16.45, 1.43], [-1.65, 17.15, 1.43], [-2.25, 17.55, 1.64], [-3.95, 17.45, 2.66],
                [-4.55, 17.45, 2.82], [-5.05, 17.45, 3.18]]
S12_SQUARE = [[-5.25, 16.05, -0.27], [-4.75, 16.05, 0.03], [-4.15, 16.05, 0.18], [-2.35, 16.05, 1.23],
              [-1.65, 16.05, 1.43], [-1.65, 17.45, 1.43], [-2.25, 17.45, 1.64], [-3.95, 17.45, 2.66],
              [-4.55, 17.45, 2.82], [-5.05, 17.45, 3.18]]


def _up_s12(path, **kw):
    """the real follower's stairs settings on S12 going up; -> the worst distance from the second flight's centre
    line (y 17.45) while on it (x < -2.6), and the log"""
    route = {"start": {"floor": "F1"}, "segments": [
        {"type": "connector", "kind": "stairs", "direction": "up", "path": path, "to_floor": "F2"}]}
    f = RouteFollower(route, None, stair_speed=0.45, max_wz=0.6, step_max_wz=0.12, stair_creep=0.3,
                      stair_back_max_err=2.0, stair_off_path=1.2, stall_s=6.0, **kw)
    worst = [0.0]

    def hold(t, cmd):
        return _stuck_turner(t, cmd)

    pose = Pose(-5.5, 16.05, -0.27, 0.0)
    log, t = [], 0.0
    while t < 120.0:
        cmd = hold(t, f.update(pose, t))
        log.append(cmd)
        if cmd.mode in ("done", "fault"):
            break
        yaw = wrap(pose.yaw + cmd.wz * 0.02)
        x, y = pose.x + cmd.vx * math.cos(yaw) * 0.02, pose.y + cmd.vx * math.sin(yaw) * 0.02
        if x < -2.6 and y > 16.8:
            worst[0] = max(worst[0], abs(y - 17.45))
        pose = Pose(x, y, float(f.paths[f.seg][f.idx, 2]), yaw)
        t += 0.02
    return worst[0], log


def test_s12_the_second_flight_is_walked_up_along_its_centre_line():
    """2026-12-02 (real Go2): faced along the start of the surveyed diagonal, the robot walked up the second flight
    crooked (~140 deg instead of 180) to its side and stuck there. Squared off, with landing_align it turns on the
    landing to face the flight and walks straight up it"""
    off_old, log = _up_s12(S12_DIAGONAL)
    assert log[-1].mode == "done" and off_old > 0.3                          # as on the robot: well off the line
    off, log = _up_s12(S12_SQUARE, landing_align=0.5)
    assert log[-1].mode == "done" and off < 0.12, off
    assert any(c.message == "平台上对准下一段楼梯" for c in log)
    # the diagonal survey with landing_align: never worse than without
    off_diag, log = _up_s12(S12_DIAGONAL, landing_align=0.5)
    assert log[-1].mode == "done" and off_diag <= off_old + 1e-6


def test_stair_exit_leaves_the_last_step_straight_before_the_floor_route_turns():
    """2026-12-02 (real Go2): switched to the floor route within portal_tol of the top, it was turned towards the goal
    with its hind legs still on the last step and stood there 29 s, tilted. stair_exit: the connector's route goes
    on straight past its end, so it walks off the steps in the stairs gait first"""
    off, log = _up_s12(S12_SQUARE, landing_align=0.5, stair_exit=0.4)
    assert log[-1].mode == "done"
    route = {"start": {"floor": "F1"}, "segments": [
        {"type": "connector", "kind": "stairs", "direction": "up", "path": S12_SQUARE, "to_floor": "F2"}]}
    f = RouteFollower(route, None, stair_exit=0.4)
    end = f.paths[0][-1]
    assert end[0] == pytest.approx(-5.45, abs=0.01) and end[1] == pytest.approx(17.45, abs=0.01)
    assert end[2] == pytest.approx(S12_SQUARE[-1][2])                         # level: the floor
    assert RouteFollower(route, None).paths[0][-1][0] == pytest.approx(-5.05)  # off by default


def test_stair_exit_stops_where_the_next_floor_is_not_free(demo):
    route = demo.plan(START, GOAL)
    seg = next(i for i, s in enumerate(route["segments"]) if s["type"] == "connector")
    plain = RouteFollower(route, demo).paths[seg]
    longer = RouteFollower(route, demo, stair_exit=0.4).paths[seg]
    walled = RouteFollower(route, demo, stair_exit=50.0).paths[seg]        # far past the floor's edge: shortened
    gone = lambda p: float(np.linalg.norm(p[-1, :2] - plain[-1, :2]))
    assert gone(longer) == pytest.approx(0.4, abs=0.01)
    assert gone(walled) < 50.0
    log, _ = drive(RouteFollower(route, demo, stair_exit=0.4), Pose(1.5, 6.5, 0.0, 0.0))
    assert log[-1].mode == "done"


def test_on_the_top_step_the_robot_walks_on_straight_not_round_the_landing_corner():
    """2026-12-02 (real Go2), top step of S12's first flight, 0.3 m before the landing's corner: the look-ahead point
    round the corner made a 37 deg "error", cut the speed to stair_creep (0.3) and the Go2 froze on the last step.
    stair_straight: on the steps it steers along the flight; the turn comes on the landing"""
    route = {"start": {"floor": "F1"}, "segments": [
        {"type": "connector", "kind": "stairs", "direction": "up", "path": S12_SQUARE, "to_floor": "F2"}]}

    def at_the_top(**kw):
        f = RouteFollower(route, None, stair_speed=0.45, max_wz=0.6, step_max_wz=0.12, stair_creep=0.3,
                          stair_back_max_err=2.0, landing_align=0.5, stair_exit=0.4, **kw)
        f.phase = "follow"
        for x in (-5.0, -4.5, -4.0, -3.5, -3.0, -2.5, -2.2, -2.0, -1.94):
            cmd = f.update(Pose(x, 16.04, float(f.paths[0][f.idx, 2]), 0.0), 0.0)
        assert f._on_steps(f.paths[0])
        return cmd

    old = at_the_top()
    assert old.vx == pytest.approx(0.3) and old.wz == pytest.approx(0.12)          # creeping, turning: froze
    new = at_the_top(stair_straight=True)
    assert new.vx == pytest.approx(0.45, abs=0.01) and abs(new.wz) < 0.06
    for path in (S12_SQUARE, S12_DIAGONAL):                                      # the whole climb still works
        off, log = _up_s12(path, landing_align=0.5, stair_exit=0.4, stair_straight=True)
        assert log[-1].mode == "done"
    assert _up_s12(S12_SQUARE, landing_align=0.5, stair_straight=True)[0] < 0.12
