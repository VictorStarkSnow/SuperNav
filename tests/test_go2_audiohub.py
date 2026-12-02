"""AudioHubClient (the Go2's speaker, a reverse-engineered service) without a robot: the requests it sends."""
import base64
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "third_party" / "unitree_sdk2_python" / "unitree_sdk2py"
sys.path.insert(0, str(ROOT / "scripts" / "local"))
if not (PKG / "go2" / "audiohub" / "audiohub_client.py").exists():
    pytest.skip("the vendored SDK (third_party/, not in git) has no audiohub client", allow_module_level=True)


def _load_client():
    """audiohub_client.py with the SDK's RPC base replaced by a stand-in: no cyclonedds / DDS needed (the package's
    __init__ imports all of DDS)"""
    import importlib.util
    import types

    names = ["unitree_sdk2py", "unitree_sdk2py.go2", "unitree_sdk2py.go2.audiohub", "unitree_sdk2py.rpc"]
    saved = {n: sys.modules.get(n) for n in names + ["unitree_sdk2py.rpc.client"]}
    for n, path in zip(names, [PKG, PKG / "go2", PKG / "go2" / "audiohub", PKG / "rpc"]):
        m = types.ModuleType(n)
        m.__path__ = [str(path)]
        sys.modules[n] = m
    rpc = types.ModuleType("unitree_sdk2py.rpc.client")

    class Client:
        def __init__(self, *a, **k):
            pass
    rpc.Client = Client
    sys.modules["unitree_sdk2py.rpc.client"] = rpc
    try:
        mods = {}
        for leaf in ("audiohub_api", "audiohub_client"):
            name = "unitree_sdk2py.go2.audiohub." + leaf
            spec = importlib.util.spec_from_file_location(name, PKG / "go2" / "audiohub" / f"{leaf}.py")
            mods[leaf] = sys.modules[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mods[leaf])
        return mods["audiohub_client"]
    finally:
        for n, m in saved.items():                  # leave the real SDK importable for other tests
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m


audiohub = _load_client()


class Recorder(audiohub.AudioHubClient):
    """no DDS: _Call records (api id, parameters) and answers like the robot did on 2026-12-01"""

    def __init__(self, entries=None, fail_at=None):
        self.calls, self.entries, self.fail_at = [], list(entries or []), fail_at

    def _Call(self, api, parameter):
        p = json.loads(parameter)
        self.calls.append((api, p))
        if self.fail_at is not None and len(self.calls) == self.fail_at:
            return 3104, None
        if api == 1001:
            return 0, json.dumps({"audio_list": self.entries})
        if api == 2001 and p["current_block_index"] == p["total_block_number"]:
            self.entries.append({"UNIQUE_ID": f"id-{len(self.entries)}", "CUSTOM_NAME": p["file_name"],
                                 "ADD_TIME": 1000 + len(self.entries)})
        return 0, ""


def test_upload_sends_the_whole_wav_as_base64_blocks_of_16384_characters():
    from go2_say import tone_wav

    wav = tone_wav(seconds=1.0)
    hub = Recorder()
    assert hub.UploadAudioFile(wav, "beep") == 0
    blocks = [p for api, p in hub.calls]
    assert all(api == 2001 for api, _ in hub.calls) and len(blocks) == 8          # as on the robot
    assert [b["current_block_index"] for b in blocks] == list(range(1, 9))
    assert all(b["total_block_number"] == 8 and b["file_type"] == "wav" and b["file_name"] == "beep" for b in blocks)
    assert all(len(b["block_content"]) == b["current_block_size"] <= 16384 for b in blocks)
    assert base64.b64decode("".join(b["block_content"] for b in blocks)) == wav
    assert {b["file_md5"] for b in blocks} == {hashlib.md5(wav).hexdigest()} and blocks[0]["file_size"] == len(wav)


def test_play_wav_waits_for_the_file_then_plays_the_newest_upload_of_that_name(monkeypatch):
    """2026-12-01: played at once after the upload the robot sounded only the first ~0.5 s; 5 s later all of it"""
    from go2_say import tone_wav

    slept = []
    monkeypatch.setattr(audiohub.time, "sleep", slept.append)
    hub = Recorder(entries=[{"UNIQUE_ID": "old", "CUSTOM_NAME": "beep", "ADD_TIME": 1}])
    code, uid = hub.PlayWav(tone_wav(seconds=2.0), "beep")
    assert code == 0 and uid == "id-1"
    assert hub.calls[-1] == (1002, {"unique_id": "id-1"})
    assert slept == [pytest.approx(3.0, abs=1e-3)]                 # 1 s + the audio's 2 s, before the play request
    slept.clear()
    hub.PlayWav(tone_wav(seconds=2.0), "beep", ready_s=0.5)
    assert slept == [0.5]


def test_a_failed_block_stops_the_upload_and_nothing_is_played(monkeypatch):
    monkeypatch.setattr(audiohub.time, "sleep", lambda s: None)
    hub = Recorder(fail_at=2)
    code, uid = hub.PlayWav(b"x" * 30000, "beep")
    assert code == 3104 and uid is None and [api for api, _ in hub.calls] == [2001, 2001]


def test_megaphone_enters_sends_and_always_leaves():
    hub = Recorder()
    assert hub.Megaphone(b"x" * 20000) == 0
    apis = [api for api, _ in hub.calls]
    assert apis[0] == 4001 and apis[-1] == 4002 and set(apis[1:-1]) == {4003}
    assert set(hub.calls[1][1]) == {"current_block_size", "block_content", "current_block_index", "total_block_number"}
    failing = Recorder(fail_at=2)
    assert failing.Megaphone(b"x" * 20000) == 3104 and failing.calls[-1][0] == 4002


def test_list_and_delete():
    hub = Recorder(entries=[{"UNIQUE_ID": "a", "CUSTOM_NAME": "n", "ADD_TIME": 5}])
    assert hub.GetAudioList() == (0, [{"UNIQUE_ID": "a", "CUSTOM_NAME": "n", "ADD_TIME": 5}])
    assert hub.DeleteAudio("a") == 0 and hub.calls[-1] == (1009, {"unique_id": "a"})


def test_speech_samples_become_the_wav_the_robot_plays():
    """sherpa-onnx gives float samples at the voice's rate (Piper: 22050 Hz); the robot gets 16-bit mono 44.1 kHz"""
    import io
    import wave

    import numpy as np
    from go2_say import samples_to_wav, speak_wav, wav_seconds

    t = np.arange(22050) / 22050.0
    wav = samples_to_wav(0.5 * np.sin(2 * np.pi * 440 * t), 22050)
    with wave.open(io.BytesIO(wav)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 44100)
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2")
    assert wav_seconds(wav) == pytest.approx(1.0, abs=1e-3) and 15000 < np.abs(x).max() <= 16384
    assert list(np.frombuffer(samples_to_wav([3.0, -3.0], 44100)[-4:], "<i2")) == [32767, -32767]   # clipped

    class FakeTts:
        def generate(self, text, sid=0, speed=1.0):
            from types import SimpleNamespace
            return SimpleNamespace(samples=[0.1] * 2205 if text else [], sample_rate=22050)

    assert wav_seconds(speak_wav("你好", FakeTts())) == pytest.approx(0.1, abs=1e-3)
    with pytest.raises(SystemExit):
        speak_wav("", FakeTts())
