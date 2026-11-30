"""The front camera's part in Go2 localization: telling apart the places an ambiguous lidar search finds, and
checking the tracked pose. The camera itself is a stand-in here (it "sees" the true pose); the visual map and
XFeat are exercised by go2_visual_loc.py on real pictures, not in these tests."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/local"))
pytest.importorskip("scipy")

from go2_camera import Go2Camera  # noqa: E402
from go2_multifloor_real import Navigator, RobotState, SafetyGate  # noqa: E402
from go2_visual_loc import VisualAssist, VisualLocalizer, angle_diff  # noqa: E402
from multifloor_localize import Localizer, ScanMatcher  # noqa: E402
from multifloor_map import Building, Floor  # noqa: E402
from multifloor_nav import wrap  # noqa: E402
from test_multifloor_localize import cast  # noqa: E402


def symmetric_box():
    """a plain 8 x 4 m room: every pose has a twin turned 180 degrees about the centre"""
    free = np.zeros((81, 41), bool)
    free[3:-3, 3:-3] = True
    walls = np.zeros_like(free)
    walls[[0, -1], :] = walls[:, [0, -1]] = True
    f = Floor("F1", 1, 0.0, free, np.zeros(free.shape, np.float32), (0.0, 0.0), 0.1, walls=walls)
    return Building([f], [])


class BoxGo2:
    """stands still at a true pose; odometry in its own frame; the lidar ray-casts the box"""

    def __init__(self, b, x, y, yaw):
        self.b, self.x, self.y, self.yaw, self.t = b, x, y, yaw, 0.0
        self.ox, self.oy, self.oyaw = 5.0, -3.0, 1.0
        self.sent = 0

    def read(self):
        return RobotState(self.t, (self.ox, self.oy, 0.31), (0.0, 0.0, self.oyaw), error_code=100, body_height=0.32)

    def scan(self, state=None, window=1.0):
        xy = cast(self.b.floors["F1"], self.x, self.y, self.yaw, rays=120)
        return np.column_stack([xy, np.zeros(len(xy))]), self.t

    def move(self, *a):
        self.sent += 1

    def stop(self):
        self.sent += 1

    def set_gait(self, name):
        pass


class SeeingCamera:
    """stand-in for VisualLocalizer: knows where the robot truly is, answers like the real one"""

    def __init__(self, robot, offset=(0.0, 0.0), blind=False):
        self.robot, self.offset, self.blind = robot, offset, blind

    def decode(self, jpeg):
        return jpeg

    def features(self, raw):
        return np.zeros((0, 2)), np.zeros((0, 64))

    def near(self, feats, body, attitude=None):
        self.attitudes = getattr(self, "attitudes", []) + [attitude]
        if self.blind:
            return {"ok": False, "inliers": 0}
        r = self.robot
        return {"ok": True, "x": r.x + self.offset[0], "y": r.y + self.offset[1], "yaw": r.yaw, "inliers": 120}

    def check(self, feats, poses, agree_m=2.0, agree_deg=25.0, attitude=None):
        res = []
        for x, y, yaw in poses:
            a = self.near(feats, (x, y, yaw), attitude)
            a["agree"] = bool(a["ok"] and math.hypot(a["x"] - x, a["y"] - y) <= agree_m
                              and math.degrees(angle_diff(a["yaw"], yaw)) <= agree_deg)
            res.append(a)
        good = [i for i, a in enumerate(res) if a["agree"]]
        return {"best": good[0] if len(good) == 1 else None, "results": res, "margin": None}


def run(nav, robot, seconds, dt=0.05):
    outs = []
    while robot.t < seconds and not nav.finished():
        outs.append(nav.step())
        robot.t += dt
        if nav.located and outs[-1].get("mode") != "localizing":
            break
    return outs


def test_the_lidar_search_returns_both_twins_of_a_symmetric_room():
    b = symmetric_box()
    f = b.floors["F1"]
    m = ScanMatcher(f.walls, f.origin, f.resolution)
    cells = np.argwhere(f.free)
    r = m.search(cast(f, 2.0, 1.5, 0.3), np.asarray(f.origin) + cells[::9] * f.resolution)
    assert not r.ok and len(r.rivals) == 2
    near = lambda x, y, yaw: any(math.hypot(a - x, c - y) < 0.2 and abs(wrap(d - yaw)) < math.radians(5) for a, c, d, _ in r.rivals)
    assert near(2.0, 1.5, 0.3) and near(8.0 - 2.0, 4.0 - 1.5, wrap(0.3 + math.pi))


@pytest.mark.parametrize("truth", [(2.0, 1.5, 0.3), (6.0, 2.5, 0.3 + math.pi)])
def test_the_camera_picks_the_right_twin_and_the_navigator_starts_there(truth):
    b = symmetric_box()
    robot = BoxGo2(b, *truth)
    vision = VisualAssist(frame=lambda: b"jpeg", localizer=SeeingCamera(robot), clock=lambda: robot.t)
    nav = Navigator(robot, b, ("F1", None, None), None, SafetyGate(), clock=lambda: robot.t, guard=False, vision=vision)
    outs = run(nav, robot, 30.0)
    assert nav.located, outs[-1]
    assert math.hypot(nav.pose.x - truth[0], nav.pose.y - truth[1]) < 0.15
    assert abs(wrap(nav.pose.yaw - truth[2])) < math.radians(3)
    assert any("正在用相机分辨" in o.get("reason", "") for o in outs)
    assert any("激光 + 相机" in n for n in nav.take_notes() + [o.get("reason", "") for o in outs])
    assert robot.sent == 0                                    # localizing never commands anything


def test_a_camera_that_cannot_tell_leaves_the_start_unknown():
    b = symmetric_box()
    robot = BoxGo2(b, 2.0, 1.5, 0.3)
    vision = VisualAssist(frame=lambda: b"jpeg", localizer=SeeingCamera(robot, blind=True), clock=lambda: robot.t)
    nav = Navigator(robot, b, ("F1", None, None), None, SafetyGate(), clock=lambda: robot.t, guard=False,
                    vision=vision, init_timeout=8.0)
    run(nav, robot, 10.0)
    assert not nav.located and "未能确定起点" in nav.failed
    assert any("相机未能分辨" in n for n in nav.take_notes())


def test_no_picture_no_question():
    b = symmetric_box()
    robot = BoxGo2(b, 2.0, 1.5, 0.3)
    vision = VisualAssist(frame=lambda: None, localizer=SeeingCamera(robot), clock=lambda: robot.t)
    assert not vision.ask("near", [(0.0, 0.0, 0.0)]) and not vision.busy


@pytest.mark.parametrize("offset, stop", [((0.0, 0.0), True), ((1.6, 0.0), False), ((1.6, 0.0), True)])
def test_the_running_check_reports_and_optionally_pauses_when_camera_and_lidar_disagree(offset, stop):
    b = symmetric_box()
    robot = BoxGo2(b, 2.0, 1.5, 0.0)
    vision = VisualAssist(frame=lambda: b"jpeg", localizer=SeeingCamera(robot, offset=offset), clock=lambda: robot.t)
    nav = Navigator(robot, b, ("F1", [2.0, 1.5], 0.0), None, SafetyGate(), clock=lambda: robot.t, guard=False,
                    relocalize=False, vision=vision, vision_period=1.0, vision_stop=stop)
    nav.step()
    nav.set_goal(("F1", [6.0, 1.5]))
    nav.resume()
    notes, outs = [], []
    while robot.t < 5.0:
        outs.append(nav.step())
        notes += nav.take_notes()
        robot.t += 0.05
    disagree = offset != (0.0, 0.0)
    assert any("不一致" in n for n in notes) == disagree
    assert nav.paused == (disagree and stop)
    v = outs[-1]["vision"]
    assert v["kind"] == "track" and v["agree"] == (not disagree)


def test_check_confirms_one_candidate_only_with_a_clear_margin():
    loc = VisualLocalizer.__new__(VisualLocalizer)
    answers = {}
    loc.near = lambda feats, c, attitude=None: dict(answers[c])
    cands = [(0.0, 0.0, 0.0), (5.0, 0.0, 0.0)]
    answers[cands[0]] = {"ok": True, "x": 0.2, "y": 0.0, "yaw": 0.05, "inliers": 90}
    answers[cands[1]] = {"ok": True, "x": 1.0, "y": 0.0, "yaw": 0.0, "inliers": 60}      # lands far from 5, 0
    assert loc.check(None, cands)["best"] == 0
    answers[cands[1]] = {"ok": True, "x": 5.1, "y": 0.0, "yaw": 0.0, "inliers": 80}      # both agree, close scores
    r = loc.check(None, cands)
    assert r["best"] is None and r["margin"] < 1.5


def test_camera_pose_and_body_pose_round_trip():
    cam = Go2Camera(forward=0.3, yaw_offset=math.radians(2.0), pitch=math.radians(-5))
    from go2_gs_render import look

    x, y, yaw = cam.camera_from_body(1.0, 2.0, 0.7)
    R = look(yaw, cam.pitch)
    bx, by, byaw = cam.body_from_camera(R, (x, y, 0.4))
    assert math.hypot(bx - 1.0, by - 2.0) < 1e-9 and abs(byaw - 0.7) < 1e-9
    assert abs(Go2Camera.heading(R)[1] - cam.pitch) < 1e-9


def test_localizer_accepts_a_rival_from_outside():
    b = symmetric_box()
    f = b.floors["F1"]
    loc = Localizer(b, "F1", confirm=1)
    loc.update((5.0, -3.0, 0.31), 1.0)
    m = loc.initialize(cast(f, 2.0, 1.5, 0.3))
    assert not m.ok and len(loc.rivals) == 2
    poses = loc.rival_poses((5.0, -3.0, 0.31), 1.0)
    i = min(range(2), key=lambda k: math.hypot(poses[k].x - 2.0, poses[k].y - 1.5))
    p = loc.accept(loc.rivals[i])
    assert loc.localized and math.hypot(p.x - 2.0, p.y - 1.5) < 0.15
    q = loc.update((6.0, -3.0, 0.31), 1.0)                     # odometry moves on: the map pose follows
    assert math.hypot(q.x - p.x, q.y - p.y) == pytest.approx(1.0, abs=1e-6)


def test_the_service_makes_a_visual_helper_per_site_and_closes_the_old_one(tmp_path):
    from go2_multifloor_service import FakeGo2, Service, visual_dirs

    a, b = symmetric_box(), symmetric_box()
    made, closed = [], []

    class Helper:
        busy = False

        def __init__(self, name):
            self.name = name

        def status(self):
            return {"enabled": True, "ready": True, "busy": False, "error": "", "last": None}

        def close(self):
            closed.append(self.name)

    def factory(name):
        made.append(name)
        return Helper(name) if name == "a" else None          # site b has no visual map
    s = Service(FakeGo2(a, "F1", 2.0, 1.5, 0.0), None, SafetyGate(), sites={"a": a, "b": b}, vision=factory)
    assert s.site == "a" and s.vision.name == "a" and s.flags()["vision"]
    s.select_site({"name": "b"})
    assert made == ["a", "b"] and closed == ["a"] and s.vision is None and not s.flags()["vision"]
    s.set_start({"floor": "F1", "position": [2.0, 1.5], "yaw_deg": 0.0})
    assert s.nav.vision is None
    # only sites with a built visual map get one
    (tmp_path / "x/visual").mkdir(parents=True)
    (tmp_path / "x/visual/db.npz").write_bytes(b"")
    (tmp_path / "y/visual").mkdir(parents=True)
    assert visual_dirs(["x", "y"], [tmp_path / "x/building", tmp_path / "y/building"]) == {"x": tmp_path / "x/visual"}


# ------------------------------------------------------------------------------------------------ the IMU's part
def test_a_scan_match_may_not_turn_the_pose_more_than_the_imu_heading_can_have_drifted():
    from multifloor_demo import build_demo

    demo = build_demo()[0]
    f = demo.floors["F1"]
    for turn_drift, accepted in [(None, True), ((math.radians(4.0), 0.03, math.radians(1.0)), False)]:
        loc = Localizer(demo, "F1", (3.0, 6.0), 0.4, turn_drift=turn_drift)
        loc.update((0.0, 0.0, 0.3), 0.0)
        loc.update((0.2, 0.0, 0.3), 0.0)                       # moved 0.2 m, not turned
        m = loc.scan(cast(f, 3.0 + 0.2 * math.cos(0.4), 6.0 + 0.2 * math.sin(0.4), 0.4 + math.radians(8)), "F1")
        assert m.ok == accepted, m.why
        if not accepted:
            assert "IMU" in m.why
    # after the body has turned a lot the allowance grows (0.03 rad per rad turned): a 6 degree fix is taken
    loc = Localizer(demo, "F1", (3.0, 6.0), 0.4)
    loc.update((0.0, 0.0, 0.3), 0.0)
    for k in range(1, 41):                                     # 40 x 0.5 rad back and forth
        loc.update((0.0, 0.0, 0.3), 0.5 * (k % 2))
    m = loc.scan(cast(f, 3.0, 6.0, 0.4 + math.radians(6)), "F1")
    assert m.ok, m.why


def test_after_one_wrong_fix_repeated_agreeing_matches_bring_the_pose_back():
    """2026-11-30, office: after a fast spin the pose was ~1 m and 12 degrees off and, the robot standing still, the
    drift bounds (0.2 m, 4 degrees) refused every right match for good. Four agreeing strong matches now win."""
    from multifloor_demo import build_demo

    demo = build_demo()[0]
    f = demo.floors["F1"]
    true = (3.0, 6.0, 0.4)
    loc = Localizer(demo, "F1", (3.3, 6.2), 0.4 + math.radians(8))        # believes a wrong pose
    loc.update((0.0, 0.0, 0.3), 0.0)
    for k in range(1, 5):
        loc.update((0.0, 0.0, 0.3), 0.0)                                  # standing still
        m = loc.scan(cast(f, *true), "F1")
        if k < 4:
            assert not m.ok and f"一致 {k}/4" in m.why, m.why
    assert m.ok and m.recovered and loc.stats["recovered"] == 1
    p = loc.update((0.0, 0.0, 0.3), 0.0)
    assert math.hypot(p.x - true[0], p.y - true[1]) < 0.1 and abs(wrap(p.yaw - true[2])) < math.radians(2)
    # once right, ordinary matches pass the bounds again
    m = loc.scan(cast(f, *true), "F1")
    assert m.ok and not m.recovered
    # without recovery the wrong pose stays
    loc = Localizer(demo, "F1", (3.3, 6.2), 0.4 + math.radians(8), recover=None)
    loc.update((0.0, 0.0, 0.3), 0.0)
    assert not any(loc.scan(cast(f, *true), "F1").ok for _ in range(6))


def test_no_scan_match_until_the_matched_window_is_clear_of_the_spin():
    b = symmetric_box()
    robot = SpinningGo2(b, 2.0, 1.5, 0.0)
    nav = Navigator(robot, b, ("F1", [2.0, 1.5], 0.0), None, SafetyGate(), clock=lambda: robot.t, guard=False)
    while robot.t < 3.0:
        nav.step()
        robot.t += 0.05
    robot.gyro = (0.0, 0.0, 0.1)                               # stopped at t = 3.0: the last second still smears
    while robot.t < 4.1:
        nav.step()
        robot.t += 0.05
    assert nav.localizer.stats["scans"] == 0
    while robot.t < 5.0:
        nav.step()
        robot.t += 0.05
    assert nav.localizer.stats["scans"] > 0


class SpinningGo2(BoxGo2):
    gyro = (0.0, 0.0, 1.2)                                     # rad/s: spinning on the spot

    def read(self):
        s = super().read()
        from dataclasses import replace
        return replace(s, gyro=self.gyro)


def test_no_scan_match_and_no_picture_while_the_imu_says_the_body_spins():
    b = symmetric_box()
    robot = SpinningGo2(b, 2.0, 1.5, 0.0)
    cam = SeeingCamera(robot)
    vision = VisualAssist(frame=lambda: b"jpeg", localizer=cam, clock=lambda: robot.t)
    nav = Navigator(robot, b, ("F1", [2.0, 1.5], 0.0), None, SafetyGate(), clock=lambda: robot.t, guard=False,
                    vision=vision, vision_period=0.5)
    while robot.t < 3.0:
        nav.step()
        robot.t += 0.05
    assert nav.localizer.stats["scans"] == 0 and not getattr(cam, "attitudes", [])
    robot.gyro = (0.0, 0.0, 0.1)                               # slow: both resume
    while robot.t < 6.0:
        nav.step()
        robot.t += 0.05
    assert nav.localizer.stats["scans"] > 0 and cam.attitudes and cam.attitudes[-1] == (0.0, 0.0)


def test_a_camera_solve_that_tilts_the_camera_against_the_imu_is_refused():
    from go2_gs_render import look

    loc = VisualLocalizer.__new__(VisualLocalizer)
    loc.camera, loc.min_inliers = Go2Camera(pitch=math.radians(2.0), forward=0.3), 30
    body_pitch = math.radians(-5.0)                            # nose up 5 degrees: the camera looks up 7
    good = {"ok": True, "inliers": 80, "R": look(0.3, math.radians(7.0)), "eye": np.array([1.0, 2.0, 0.1])}
    a = loc._answer(good, 0.0, attitude=(0.0, body_pitch))
    assert a["ok"] and a["pitch_err_deg"] < 0.1 and a["roll_err_deg"] < 0.1
    tilted = dict(good, R=look(0.3, math.radians(-10.0)))     # solved looking down: wrong
    a = loc._answer(tilted, 0.0, attitude=(0.0, body_pitch))
    assert not a["ok"] and "IMU" in a["why"]
    rolled = dict(good, R=look(0.3, math.radians(7.0), ) @ np.eye(3))
    c, s = math.cos(math.radians(15)), math.sin(math.radians(15))
    rolled["R"] = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]]) @ rolled["R"]     # camera rolled 15 degrees
    assert not loc._answer(rolled, 0.0, attitude=(0.0, body_pitch))["ok"]
    assert loc._answer(good, 0.0)["ok"]                        # without the IMU: no tilt check


def test_a_start_question_waits_for_a_fresh_picture_and_the_navigator_keeps_the_feed_warm():
    b = symmetric_box()
    robot = BoxGo2(b, 2.0, 1.5, 0.3)
    wanted = []

    def frame():                                               # like CameraFeed: a picture only after being wanted
        wanted.append(robot.t)
        return b"jpeg" if len(wanted) > 3 else None
    vision = VisualAssist(frame=frame, localizer=SeeingCamera(robot), clock=lambda: robot.t)
    assert vision.ask("check", [(0.0, 0.0, 0.0)], "start", wait_s=2.0) and vision.busy
    assert vision.poll() is None                               # still no picture: held
    rep = None
    while rep is None and robot.t < 1.0:
        robot.t += 0.05
        rep = vision.poll()
    assert rep is not None and rep["meta"] == "start" and not vision.busy
    late = VisualAssist(frame=lambda: None, localizer=SeeingCamera(robot), clock=lambda: robot.t)
    assert late.ask("check", [(0.0, 0.0, 0.0)], "start", wait_s=0.5)
    robot.t += 1.0
    r = late.poll()
    assert r["error"] and not late.busy and r["best"] is None
    # the navigator wants pictures on every step of the start search
    robot2 = BoxGo2(b, 2.0, 1.5, 0.3)
    calls = []
    v2 = VisualAssist(frame=lambda: calls.append(robot2.t) or b"jpeg", localizer=SeeingCamera(robot2), clock=lambda: robot2.t)
    nav = Navigator(robot2, b, ("F1", None, None), None, SafetyGate(), clock=lambda: robot2.t, guard=False, vision=v2)
    for _ in range(5):
        nav.step()
        robot2.t += 0.05
    assert len(calls) >= 5


def test_a_picture_held_before_a_long_search_answers_the_question_after_it():
    b = symmetric_box()
    robot = BoxGo2(b, 2.0, 1.5, 0.3)
    fresh = [True]
    vision = VisualAssist(frame=lambda: b"jpeg" if fresh[0] else None, localizer=SeeingCamera(robot), clock=lambda: robot.t)
    assert vision.hold()
    fresh[0] = False                                           # the long search starves the camera thread
    robot.t += 6.0
    assert vision.ask("check", [(2.0, 1.5, 0.3)], "start", held_s=15.0)
    rep = vision.poll()
    assert rep is not None and rep["best"] == 0
    robot.t += 20.0                                            # too old: not used
    assert not vision.ask("check", [(2.0, 1.5, 0.3)], "start", held_s=15.0)


def test_xfeat_in_pytorch_gives_the_keypoints_of_the_exported_onnx_model():
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    cv2 = pytest.importorskip("cv2")
    from go2_xfeat_torch import ONNX, XFEAT_SRC, load_xfeat

    if not (XFEAT_SRC / "weights/xfeat.pt").is_file() or not ONNX.is_file():
        pytest.skip("XFeat source / ONNX model not here")
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(0, 255, (288, 384, 3), dtype=np.uint8), (5, 5), 0)
    k1, d1 = load_xfeat(device="cuda" if torch.cuda.is_available() else "cpu")(img)
    k2, d2 = load_xfeat(device="onnx")(img)
    assert len(k1) == len(k2) > 100
    assert np.mean(np.linalg.norm(k1 - k2, axis=1) < 1.0) > 0.98
    assert np.median(np.sum(d1 * d2, axis=1)) > 0.999


# ------------------------------------------------------------------------------------- 3D matching on floors
def test_floor_matcher_3d_uses_scan3d_with_the_given_matcher_and_keeps_the_gates():
    from multifloor_localize import Match

    b = symmetric_box()
    b.cloud = np.zeros((10, 3))                               # any 3D map: the matcher below is a stand-in
    robot = BoxGo2(b, 2.0, 1.5, 0.0)
    calls = []

    class Matcher3D:
        def match(self, points, guess):
            calls.append(len(points))
            return Match(True, guess.x + 0.02, guess.y, guess.yaw, shift=0.02, turn=0.0, inliers=0.9, points=len(points),
                         z=guess.z)
    nav = Navigator(robot, b, ("F1", [2.0, 1.5], 0.0), None, SafetyGate(), clock=lambda: robot.t, guard=False,
                    floor_matcher="3d", matcher3d=Matcher3D())
    assert nav.floor_matcher == "3d" and nav.localizer.cloud_matcher is not None
    while robot.t < 3.0:
        nav.step()
        robot.t += 0.05
    st = nav.localizer.stats
    assert calls and st["scans3d"] > 0 and st["scans"] == 0 and st["accepted3d"] == st["scans3d"]
    # a correction larger than the odometry can have drifted is still refused (same _plausible gate); 2.5 m is also
    # beyond what repeated agreeing matches may recover (Localizer recover: 2 m)
    class Jumpy(Matcher3D):
        def match(self, points, guess):
            return Match(True, guess.x + 2.5, guess.y, guess.yaw, shift=2.5, turn=0.0, inliers=0.9, points=10, z=guess.z)
    nav2 = Navigator(robot, b, ("F1", [2.0, 1.5], 0.0), None, SafetyGate(), clock=lambda: robot.t, guard=False,
                     floor_matcher="3d", matcher3d=Jumpy())
    end = robot.t + 3.0
    while robot.t < end:
        nav2.step()
        robot.t += 0.05
    assert nav2.localizer.stats["scans3d"] > 0 and nav2.localizer.stats["accepted3d"] == 0


def test_floor_matcher_falls_back_to_2d_without_a_3d_map():
    from go2_multifloor_real import floor_matcher_options

    b = symmetric_box()
    robot = BoxGo2(b, 2.0, 1.5, 0.0)
    nav = Navigator(robot, b, ("F1", [2.0, 1.5], 0.0), None, SafetyGate(), clock=lambda: robot.t, guard=False,
                    floor_matcher="3d")
    assert nav.floor_matcher == "2d"
    assert floor_matcher_options("auto", b) == {"floor_matcher": "2d"}
    assert floor_matcher_options("2d", b) == {"floor_matcher": "2d"}



def test_the_start_search_runs_off_the_control_thread_with_a_real_clock():
    """with the real clock every control step returns at once while the (slow) start search runs on a worker"""
    import time as _time

    class RealTimeGo2(BoxGo2):
        @property
        def t(self):
            return _time.monotonic()

        @t.setter
        def t(self, value):
            pass

    b = symmetric_box()
    robot = RealTimeGo2(b, 2.0, 1.5, 0.3)
    nav = Navigator(robot, b, ("F1", [2.0, 1.5], None), None, SafetyGate(), guard=False, search_radius=1.0)
    assert nav.search_in_thread                                # the default with time.monotonic
    slow = nav.localizer.search_start

    def slow_search(*a, **k):
        _time.sleep(0.5)
        return slow(*a, **k)
    nav.localizer.search_start = slow_search
    worst, t_end = 0.0, _time.monotonic() + 8.0
    while not nav.located and _time.monotonic() < t_end:
        t0 = _time.monotonic()
        nav.step()
        worst = max(worst, _time.monotonic() - t0)
        _time.sleep(0.01)
    assert nav.located, nav.init_why
    assert math.hypot(nav.pose.x - 2.0, nav.pose.y - 1.5) < 0.15
    assert worst < 0.2                                         # no step waited for a 0.5 s search
    assert robot.sent == 0


# ------------------------------------------------------------------------- 2D candidates, told apart in 3D
class Fake3D:
    """a 3D matcher stand-in: fits `good` near the true place, `bad` elsewhere (and settles where it started)"""

    def __init__(self, truth, good=0.96, bad=0.88):
        self.truth, self.good, self.bad, self.calls = truth, good, bad, 0

    def match(self, points, guess):
        from multifloor_localize import Match

        self.calls += 1
        near = math.hypot(guess.x - self.truth[0], guess.y - self.truth[1]) < 0.5
        return Match(True, guess.x, guess.y, guess.yaw, shift=0.05, turn=0.01, rms=0.05,
                     inliers=self.good if near else self.bad, points=len(points), z=guess.z)


def _twin_search(truth, **fake):
    b = symmetric_box()
    b.cloud = np.zeros((10, 3))
    f = b.floors["F1"]
    loc = Localizer(b, "F1")
    loc.cloud_matcher = Fake3D(truth, **fake)
    loc.update((0.0, 0.0, 0.3), 0.0)
    return loc, loc.search_start(cast(f, *truth), cloud=np.zeros((50, 3)), body_height=0.37)[0]


def test_3d_tells_apart_the_twins_the_2d_slice_cannot():
    truth = (2.0, 1.5, 0.3)
    loc, m = _twin_search(truth)
    assert m.ok and math.hypot(m.x - truth[0], m.y - truth[1]) < 0.2 and abs(wrap(m.yaw - truth[2])) < 0.1
    assert loc.cloud_matcher.calls == 2 and loc.stats["verify3d"]["rivals"] == 2


def test_twins_that_fit_as_well_in_3d_stay_rivals_for_the_camera():
    loc, m = _twin_search((2.0, 1.5, 0.3), bad=0.94)               # within the 0.04 margin
    assert not m.ok and len(m.rivals) == 2 and "三维核对" in m.why


def test_without_a_3d_map_the_2d_rivals_are_left_as_they_are():
    b = symmetric_box()
    loc = Localizer(b, "F1")
    loc.update((0.0, 0.0, 0.3), 0.0)
    m = loc.search_start(cast(b.floors["F1"], 2.0, 1.5, 0.3), cloud=np.zeros((50, 3)))[0]
    assert not m.ok and len(m.rivals) == 2


@pytest.mark.parametrize("truth", [(2.0, 1.5, 0.3), (6.0, 2.5, 0.3 + math.pi)])
def test_the_navigator_starts_from_the_3d_check_without_a_camera(truth):
    b = symmetric_box()
    b.cloud = np.zeros((10, 3))
    robot = BoxGo2(b, *truth)
    nav = Navigator(robot, b, ("F1", None, None), None, SafetyGate(), clock=lambda: robot.t, guard=False,
                    floor_matcher="3d", matcher3d=Fake3D(truth))
    outs = run(nav, robot, 30.0)
    assert nav.located, outs[-1]
    assert math.hypot(nav.pose.x - truth[0], nav.pose.y - truth[1]) < 0.15
    assert abs(wrap(nav.pose.yaw - truth[2])) < math.radians(3)
