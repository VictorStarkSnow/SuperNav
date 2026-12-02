"""go2_voice.Announcer: speech off the control loop, in order, failures contained."""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "local"))

from go2_voice import Announcer, ObstacleCalls  # noqa: E402


def test_say_returns_at_once_and_speaks_in_order():
    gate, spoken = threading.Event(), []

    def speak(text):
        gate.wait(5)                                    # a slow synthesis + playback
        spoken.append(text)

    a = Announcer(speak, backlog=5, log=lambda m: None)
    t0 = time.monotonic()
    a.say("一")
    a.say("二")
    assert time.monotonic() - t0 < 0.1                  # the control loop does not wait
    gate.set()
    a.queue.join()
    assert spoken == ["一", "二"]
    a.close()


def test_a_failure_is_kept_and_later_texts_are_still_spoken():
    def speak(text):
        if text == "坏":
            raise RuntimeError("no speaker")

    logged = []
    a = Announcer(speak, log=logged.append)
    a.say("坏")
    a.say("好")
    a.queue.join()
    assert a.spoken == ["好"] and "no speaker" in a.error and logged
    a.close()


def test_a_backlog_drops_the_oldest():
    gate = threading.Event()
    a = Announcer(lambda t: gate.wait(5), backlog=2, log=lambda m: None)
    a.say("x")                                          # being spoken (the worker took it)
    time.sleep(0.1)
    for t in ("1", "2", "3"):
        a.say(t)
    assert list(a.queue.queue) == ["2", "3"]
    gate.set()
    a.queue.join()
    a.close()


def _run_calls(calls, frames, moving=True, dt=0.05):
    """frames: list of (seconds, out); returns [(t, text)]"""
    t, said = 0.0, []
    for seconds, out in frames:
        for _ in range(int(round(seconds / dt))):
            text = calls.update(out, t, moving)
            if text:
                said.append((round(t, 2), text))
            t += dt
    return said


def test_a_person_walking_past_is_not_asked():
    said = _run_calls(ObstacleCalls(), [(1.0, {"held": True}), (2.0, {})])
    assert said == []


def test_held_asks_repeats_then_escalates_and_thanks():
    said = _run_calls(ObstacleCalls(hold_s=1.5, repeat_s=12, long_s=20), [(25.0, {"held": True}), (1.0, {})])
    texts = [x for _, x in said]
    assert texts == ["前方有障碍，请让一下。", "前方有障碍，请让一下。", "前方一直被挡住，请帮我清开路线。", "谢谢。"]
    assert said[0][0] == 1.5 and said[1][0] == 13.5 and said[2][0] == 20.0


def test_blind_guard_and_detour_and_blocked_way():
    assert _run_calls(ObstacleCalls(), [(2.0, {"held": True, "obstacle": {"state": "blind"}})])[0][1] == \
        "看不清前方，原地等一下。"
    said = _run_calls(ObstacleCalls(), [(1.0, {}), (1.0, {"detour": {"since": 5.0}}), (1.0, {"blocked": "路被堵：x"})])
    assert [x for _, x in said] == ["正在绕行。", "路被堵住了，请帮我清开路线。"]


def test_nothing_is_said_unless_moving():
    calls = ObstacleCalls()
    assert _run_calls(calls, [(5.0, {"held": True, "detour": {"since": 1.0}, "blocked": "路被堵：x"})],
                      moving=False) == []
    # what was there before moving is not news afterwards
    assert _run_calls(calls, [(1.0, {"detour": {"since": 1.0}, "blocked": "路被堵：x"})]) == []


def test_nothing_the_robot_announces_is_a_voice_command():
    """2026-12-02: the robot said "看不清前方，停下等待。" on the stairs and the voice listener (go2_listen: "停下"
    stops without the wake word) heard it and stopped the robot. Nothing ObstacleCalls says may parse as a command"""
    from go2_listen import parse_command

    said = _run_calls(ObstacleCalls(hold_s=1.5, repeat_s=12, long_s=20),
                      [(25.0, {"held": True}), (1.0, {}), (25.0, {"held": True, "obstacle": {"state": "blind"}}),
                       (1.0, {}), (5.0, {"detour": {"since": 5.0}}), (1.0, {"blocked": "路被堵：x"})])
    texts = {x for _, x in said} | {"正在绕行。"}
    assert "看不清前方，原地等一下。" in texts and len(texts) == 6
    for text in texts:
        assert parse_command(text, {}, awake=True)[0] is None, text


def test_the_speaking_mark_is_shared_through_a_file(tmp_path):
    from go2_voice import mark_speaking, speaking_until

    path = tmp_path / "speaking"
    assert speaking_until(path) == 0.0                                  # nothing said yet
    mark_speaking(1234.5, path)
    assert speaking_until(path) == 1234.5
    path.write_text("garbage")
    assert speaking_until(path) == 0.0
    mark_speaking(1.0, tmp_path / "no" / "such" / "dir")               # never raises
