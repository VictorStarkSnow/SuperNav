"""go2_listen: spoken text → navigation commands, the microphone resampling, and the calls made to the service."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "local"))
import go2_listen as gl  # noqa: E402

PLACES = {"终点一": {"floor": "F1", "position": [1.0, 2.0]},
          "终点二": {"floor": "F2", "position": [3.0, 4.0]},
          "二楼会议室": {"floor": "F2", "position": [5.0, 6.0]}}


def test_normalize_numbers_punctuation_and_wake_soundalikes():
    assert gl.normalize("小苟，去终点一。") == "小狗去终点1"
    assert gl.normalize("去 二楼！") == "去2楼"


def test_stop_needs_no_wake_word():
    assert gl.parse_command("停下！", PLACES)[0] == "stop"
    assert gl.parse_command("小狗停", PLACES)[0] == "stop"


def test_other_commands_need_the_wake_word():
    assert gl.parse_command("去终点一。", PLACES) == (None, "", False)
    assert gl.parse_command("小狗，去终点一。", PLACES) == ("go", ["终点一"], True)
    # said within the awake window after "小狗"
    assert gl.parse_command("去终点一。", PLACES, awake=True) == ("go", ["终点一"], False)


def test_just_the_wake_word_waits_for_the_command():
    assert gl.parse_command("小狗。", PLACES) == (None, "", True)


def test_several_places_in_order():
    assert gl.parse_command("小狗先去终点二再去终点一", PLACES)[:2] == ("go", ["终点二", "终点一"])
    assert gl.parse_command("小狗去终点一然后去二楼会议室", PLACES)[:2] == ("go", ["终点一", "二楼会议室"])


def test_longest_place_name_wins():
    places = dict(PLACES, 会议室={"floor": "F1", "position": [0.0, 0.0]})
    assert gl.parse_command("小狗去二楼会议室", places)[:2] == ("go", ["二楼会议室"])


def test_unknown_place_is_said_not_guessed():
    cmd, why, _ = gl.parse_command("小狗去厨房", PLACES)
    assert cmd is None and "厨房" in why


def test_resume_where_battery_and_nonsense():
    assert gl.parse_command("小狗继续", PLACES)[0] == "resume"
    assert gl.parse_command("小狗你在哪一层", PLACES)[0] == "where"
    assert gl.parse_command("小狗还有多少电", PLACES)[0] == "battery"
    cmd, why, _ = gl.parse_command("小狗唱首歌", PLACES)
    assert cmd is None and why.startswith("没听懂")


class FakeService:
    def __init__(self, state=None):
        self.posts, self._state = [], state or {}

    def state(self):
        return self._state

    def post(self, name, data=None):
        self.posts.append((name, data))


def test_dry_run_sends_nothing():
    s = FakeService({"goal": {"floor": "F1", "position": [1, 2]}})
    for cmd, arg in (("stop", None), ("go", ["终点一"]), ("resume", None)):
        assert "演练" in gl.execute(cmd, arg, PLACES, s, act=False)
    assert s.posts == []


def test_act_sends_the_web_pages_calls():
    s = FakeService({"goal": {"floor": "F1", "position": [1, 2]}, "then": [{"floor": "F2", "position": [3, 4]}]})
    gl.execute("go", ["终点二", "终点一"], PLACES, s, act=True)
    gl.execute("stop", None, PLACES, s, act=True)
    gl.execute("resume", None, PLACES, s, act=True)
    assert s.posts == [("go", {"goal": PLACES["终点二"], "then": [PLACES["终点一"]]}),
                       ("stop", None),
                       ("go", {"goal": {"floor": "F1", "position": [1, 2]},
                               "then": [{"floor": "F2", "position": [3, 4]}]})]


def test_resume_without_a_goal_and_status_answers():
    assert gl.execute("resume", None, PLACES, FakeService(), act=True) == "还没有终点。"
    assert "F2" in gl.execute("where", None, PLACES, FakeService({"floor": "F2"}), act=False)
    assert "71" in gl.execute("battery", None, PLACES, FakeService({"robot": {"battery": 71}}), act=False)


def test_mark_here_and_load_places(tmp_path):
    path = tmp_path / "places.json"
    with pytest.raises(ValueError):
        gl.mark_here("门口", path, {"located": False})
    gl.mark_here("门口", path, {"located": True, "floor": "F1", "pose": [1.23456, -2.0, 0.1, 0.5]})
    gl.mark_here("楼上", path, {"located": True, "floor": "F2", "pose": [0, 0, 3.0, 0]})
    assert gl.load_places(path) == {"门口": {"floor": "F1", "position": [1.235, -2.0]},
                                    "楼上": {"floor": "F2", "position": [0.0, 0.0]}}
    path.write_text(json.dumps({"坏": {"floor": "F1"}}))
    with pytest.raises(ValueError):
        gl.load_places(path)
    assert gl.load_places(tmp_path / "none.json") == {}


def test_to_16k_mono_halves_channels_and_thirds_the_rate():
    t = np.arange(960) / 48000                          # one 20 ms packet
    tone = (10000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16)
    out = gl.to_16k_mono(np.stack([tone, tone], axis=1).ravel())
    assert out.dtype == np.float32 and len(out) == 320
    assert abs(np.abs(out).max() - 10000 / 32768) < 0.02
