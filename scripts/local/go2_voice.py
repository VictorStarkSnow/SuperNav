"""Spoken announcements on the Go2's own speaker, for the navigation service.

Announcer(speak) runs a worker thread: say(text) only queues the text and returns at once, so the 20 Hz control loop
never waits for speech synthesis (~1-3 s) or playback. speak(text) does the work; robot_speaker() makes one that keeps
the offline TTS voice loaded (go2_say.make_tts) and plays through megaphone mode (AudioHubClient.Megaphone: uploaded
speech plays only its first word, see go2_say.py). It needs ChannelFactoryInitialize done (Go2Robot does it)."""
from __future__ import annotations

import os
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# While the robot's speaker plays, this file holds the time (time.time()) until which it may still be heard. The voice
# command listener (go2_listen.py, a process of its own on the same dock) ignores the microphone until then:
# 2026-12-02 the navigation service said "看不清前方，停下等待。" on the stairs and the listener, hearing "停下",
# stopped the robot.
SPEAKING = Path("/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()) / "supernav-go2-speaking"
TAIL_S = 1.0                    # the room's echo and the microphone stream's delay after the playback call returns


def mark_speaking(until: float, path: Path = SPEAKING):
    """the speaker is (or may be) heard until `until` (time.time()); never raises"""
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(f"{until:.3f}")
        os.replace(tmp, path)                           # atomic: a reader never sees half a number
    except OSError:
        pass


def speaking_until(path: Path = SPEAKING) -> float:
    """until when the robot's own speaker may be heard (0.0: not speaking, or unknown)"""
    try:
        return float(path.read_text())
    except (OSError, ValueError):
        return 0.0


class Announcer:
    """say(text): queued, spoken in order on a thread of its own; at most `backlog` waiting (older ones dropped: an
    announcement minutes late is worse than none). A failure is printed and kept in `error`; speech never stops
    navigation."""

    def __init__(self, speak, backlog=3, log=print):
        self.speak, self.log, self.error, self.spoken = speak, log, "", []
        self.queue = queue.Queue(maxsize=backlog)
        self.thread = threading.Thread(target=self._run, daemon=True, name="announcer")
        self.thread.start()

    def say(self, text):
        while True:
            try:
                self.queue.put_nowait(text)
                return
            except queue.Full:
                try:
                    self.queue.get_nowait()             # drop the oldest
                    self.queue.task_done()              # it will never be spoken (else join() waits for it forever)
                except queue.Empty:
                    pass

    def _run(self):
        while True:
            text = self.queue.get()
            if text is None:
                return
            try:
                self.speak(text)
                self.spoken.append(text)
            except Exception as exc:                    # noqa: BLE001 -- never let speech take the service down
                self.error = f"播报失败：{exc!r}"
                self.log(self.error)
            finally:
                self.queue.task_done()

    def close(self, timeout=10.0):
        self.queue.put(None)
        self.thread.join(timeout)


def robot_speaker(voice=None, threads=2):
    """speak(text) on the robot: TTS loaded once, played in megaphone mode"""
    sys.path.insert(0, str(ROOT / "third_party" / "unitree_sdk2_python"))
    from go2_say import DEFAULT_VOICE, make_tts, speak_wav
    from unitree_sdk2py.go2.audiohub.audiohub_client import AudioHubClient

    tts = make_tts(voice or DEFAULT_VOICE, threads=threads)
    hub = AudioHubClient()
    hub.SetTimeout(5.0)
    hub.Init()

    def speak(text):
        wav = speak_wav(text, tts)
        mark_speaking(time.time() + 60.0)               # Megaphone returns once the playback is over
        try:
            code = hub.Megaphone(wav, linger_s=hub.WavSeconds(wav) + 0.5)
        finally:
            mark_speaking(time.time() + TAIL_S)
        if code != 0:
            raise RuntimeError(f"喊话模式返回 {code}")
    return speak


class ObstacleCalls:
    """What to say about obstacles, from each control step's output (Navigator.step): update(out, now, moving)
    returns a sentence or None. moving: armed and on a route (a dry run or a paused robot says nothing).

    - forward motion held (out["held"]) for hold_s: "前方有障碍，请让一下。" (a person walking past in under
      hold_s is not asked), again every repeat_s while it lasts; held long_s: "前方一直被挡住…" once
    - the way clear again after asking: "谢谢。"
    - a new detour (out["detour"]["since"] changes): "正在绕行。"
    - a new "路被堵" (out["blocked"]): "路被堵住了，请帮我清开路线。"
    Never two sentences within gap_s (except the thanks and a new blocked way)."""

    def __init__(self, hold_s=1.5, repeat_s=12.0, long_s=20.0, gap_s=4.0):
        self.hold_s, self.repeat_s, self.long_s, self.gap_s = hold_s, repeat_s, long_s, gap_s
        self.held_since = self.asked_at = None
        self.said_long = False
        self.last_said = -1e9
        self.detour_since = None
        self.blocked = ""

    def _say(self, text, now):
        self.last_said = now
        return text

    def update(self, out, now, moving):
        if not moving:
            self.held_since = self.asked_at = None
            self.said_long = False
            self.blocked = out.get("blocked", "") if out else ""
            self.detour_since = (out.get("detour") or {}).get("since") if out else None
            return None
        held = bool(out.get("held"))
        detour = (out.get("detour") or {}).get("since")
        blocked = out.get("blocked", "")
        text = None
        if blocked and blocked != self.blocked:
            text = self._say("路被堵住了，请帮我清开路线。", now)
        elif detour is not None and detour != self.detour_since and now - self.last_said >= self.gap_s:
            text = self._say("正在绕行。", now)
        elif held:
            if self.held_since is None:
                self.held_since = now
            blind = (out.get("obstacle") or {}).get("state") == "blind"
            if now - self.held_since >= self.long_s and not self.said_long and now - self.last_said >= self.gap_s:
                self.said_long = True
                text = self._say("前方一直被挡住，请帮我清开路线。", now)
            elif now - self.held_since >= self.hold_s and now - self.last_said >= self.gap_s and \
                    (self.asked_at is None or now - self.asked_at >= self.repeat_s):
                self.asked_at = now
                # no stop word in anything said here (go2_listen: "停下" etc. stop without the wake word)
                text = self._say("看不清前方，原地等一下。" if blind else "前方有障碍，请让一下。", now)
        elif self.held_since is not None:
            if self.asked_at is not None:
                text = self._say("谢谢。", now)
            self.held_since = self.asked_at = None
            self.said_long = False
        self.blocked, self.detour_since = blocked, detour
        return text
