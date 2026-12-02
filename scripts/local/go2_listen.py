#!/usr/bin/env python3
"""Spoken commands for the Go2 navigation service, heard through the robot's own head microphone.

The microphone: the Go2 publishes it on DDS `rt/audiosender` (unitree_go AudioData_): one Opus packet per message,
48 kHz stereo, 20 ms (TOC byte 0xFC), ~64 kbit/s. Found 2026-12-02 by listing the robot's DDS topics; nothing on the
robot publishes recognised text (`rt/audio_msg` has readers only). OpusMic decodes it with the system libopus and
hands on 16 kHz mono float32.

Recognition: silero VAD cuts utterances, SenseVoice (sherpa-onnx, offline, int8) turns each into text.

Commands (parse_command): "停下 / 停止 / 站住" always stop, wake word or not -- stopping is never unsafe. The rest
need the wake word ("小狗") in the same utterance or within `awake_s` after it:
    去<地点> [再/然后 去<地点> ...]   go there (then on to the next ones), places from a JSON file
    继续 / 出发                        resume the current goal
    在哪 / 哪一层                      say the current floor
    电量                              say the battery
Commands go to the running service over its own HTTP API (the same calls the web page makes), so ARM, the
watchdog and every other guard still apply. Without --act nothing is sent: it only says what it heard and would do.

Places file (--places, default ~/supernav-go2/voice_places.json):
    {"终点一": {"floor": "F1", "position": [3.2, -1.5]}, "会议室": {"floor": "F2", "position": [1.0, 4.0]}}
"""
from __future__ import annotations

import argparse
import ctypes
import json
import queue
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HOME = Path.home() / "supernav-go2"
ASR_DIR = HOME / "asr"
API = "http://127.0.0.1:8792/api/go2real/"
WAKE = ("小狗",)
STOP_WORDS = ("停下", "停止", "站住", "别动", "停车")
RESUME_WORDS = ("继续", "出发")
WHERE_WORDS = ("在哪", "哪一层", "哪层", "几楼")
BATTERY_WORDS = ("电量", "电池", "还有多少电")
THEN_SPLIT = re.compile(r"再去|然后去|之后去|接着去|然后|再")
DIGITS = {"零": "0", "一": "1", "二": "2", "两": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7",
          "八": "8", "九": "9", "十": "10"}
# what SenseVoice tends to write for the wake word
WAKE_SOUNDALIKE = ("小苟", "小狗儿", "晓狗", "小够")


def normalize(text: str) -> str:
    """lower case, no spaces or punctuation, Chinese numerals → digits, the wake word's sound-alikes → 小狗"""
    t = re.sub(r"[\s，。！？、,.!?;；:：'\"“”‘’…~～\-]", "", text.lower())
    for k in WAKE_SOUNDALIKE:
        t = t.replace(k, WAKE[0])
    return "".join(DIGITS.get(c, c) for c in t)


def match_place(fragment: str, places: dict) -> str | None:
    """the place named in `fragment`: the longest normalized name it contains"""
    best = None
    for name in places:
        n = normalize(name)
        if n and n in fragment and (best is None or len(n) > len(normalize(best))):
            best = name
    return best


def parse_command(text: str, places: dict, awake: bool = False):
    """(command, argument, heard_wake) for one utterance, or (None, why, heard_wake).
    command: "stop" | "resume" | "go" (argument: list of place names, in order) | "where" | "battery"."""
    t = normalize(text)
    woke = any(w in t for w in WAKE)
    if any(w in t for w in STOP_WORDS) or t in ("停", f"{WAKE[0]}停"):
        return "stop", None, woke
    if not (woke or awake):
        return None, "", woke
    body = t
    for w in WAKE:
        body = body.replace(w, "")
    if not body:
        return None, "", woke                          # just the wake word: listen for the command
    if "去" in body:
        parts = [p for p in THEN_SPLIT.split(body[body.index("去"):]) if p]
        names, unknown = [], []
        for p in parts:
            name = match_place(p, places)
            (names if name else unknown).append(name or p.lstrip("先去到"))
        if unknown:
            return None, f"不认识地点：{'、'.join(unknown)}", woke
        if names:
            return "go", names, woke
    if any(w in body for w in RESUME_WORDS):
        return "resume", None, woke
    if any(w in body for w in WHERE_WORDS):
        return "where", None, woke
    if any(w in body for w in BATTERY_WORDS):
        return "battery", None, woke
    return None, f"没听懂：{text}", woke


def load_places(path: Path) -> dict:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for name, p in data.items():
        if not (isinstance(p, dict) and isinstance(p.get("floor"), str) and len(p.get("position") or []) == 2):
            raise ValueError(f"地点 {name} 需要 floor 和 position [x, y]")
        out[name] = {"floor": p["floor"], "position": [float(v) for v in p["position"]]}
    return out


def mark_here(name: str, path: Path, state: dict) -> dict:
    """add (or replace) place `name` = the robot's current floor and position, from the service's state"""
    pose, floor = state.get("pose"), state.get("floor")
    if not (state.get("located") and floor and pose):
        raise ValueError("服务还没有定位，不能记录地点")
    place = {"floor": floor, "position": [round(float(pose[0]), 3), round(float(pose[1]), 3)]}
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[name] = place
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return place


# ============================================================================================ the service side
class Service:
    """the navigation service's HTTP API (what the web page calls)"""

    def __init__(self, base=API, timeout=10.0):
        self.base, self.timeout = base, timeout

    def _call(self, name, data=None):
        req = urllib.request.Request(self.base + name, data=None if data is None else json.dumps(data).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            try:
                raise RuntimeError(json.loads(e.read()).get("error") or str(e)) from None
            except ValueError:
                raise RuntimeError(str(e)) from None

    def state(self):
        return self._call("state")

    def post(self, name, data=None):
        return self._call(name, data or {})


def execute(cmd, arg, places, service, act: bool) -> str:
    """do the command (when `act`) and return what to say"""
    if cmd == "stop":
        if act:
            service.post("stop")
        return "好的，停下。" if act else "听到停下（演练，不执行）。"
    if cmd == "where":
        s = service.state()
        return f"我在 {s.get('floor')} 层。" if s.get("floor") else "我还不知道自己在哪一层。"
    if cmd == "battery":
        b = (service.state().get("robot") or {}).get("battery")
        return f"电量百分之 {b}。" if b is not None else "读不到电量。"
    if cmd == "resume":
        s = service.state()
        if not s.get("goal"):
            return "还没有终点。"
        if act:
            service.post("go", {"goal": s["goal"], "then": s.get("then") or []})
        return "好的，继续前往终点。" if act else "听到继续（演练，不执行）。"
    if cmd == "go":
        goals = [places[n] for n in arg]
        if act:
            service.post("go", {"goal": goals[0], "then": goals[1:]})
        route = "，再去".join(arg)
        return f"好的，前往{route}。" if act else f"听到去{route}（演练，不执行）。"
    raise ValueError(cmd)


# ============================================================================================ the microphone
class OpusMic:
    """rt/audiosender → on_pcm(float32 16 kHz mono). Needs ChannelFactoryInitialize done."""
    RATE = 16000

    def __init__(self, on_pcm, topic="rt/audiosender"):
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import AudioData_
        self.lib = ctypes.CDLL("libopus.so.0")
        self.lib.opus_decoder_create.restype = ctypes.c_void_p
        self.lib.opus_decode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
                                         ctypes.POINTER(ctypes.c_int16), ctypes.c_int, ctypes.c_int]
        err = ctypes.c_int()
        self.dec = self.lib.opus_decoder_create(48000, 2, ctypes.byref(err))
        if err.value != 0:
            raise RuntimeError(f"opus_decoder_create: {err.value}")
        self.buf = (ctypes.c_int16 * (5760 * 2))()
        self.on_pcm, self.packets, self.bad, self.last = on_pcm, 0, 0, 0.0
        self.sub = ChannelSubscriber(topic, AudioData_)
        self.sub.Init(self._on, 50)

    def _on(self, msg):
        pkt = bytes(msg.data)
        n = self.lib.opus_decode(self.dec, pkt, len(pkt), self.buf, 5760, 0)
        if n < 0:
            self.bad += 1
            return
        self.packets += 1
        self.last = time.time()
        self.on_pcm(to_16k_mono(np.frombuffer(self.buf, np.int16, n * 2)))


def to_16k_mono(stereo48k_int16: np.ndarray) -> np.ndarray:
    """interleaved 48 kHz stereo int16 → 16 kHz mono float32 in [-1, 1] (the stream carries nothing above 8 kHz,
    so averaging each 3 samples is a good enough low-pass)"""
    x = stereo48k_int16.reshape(-1, 2).mean(axis=1)
    x = x[: len(x) // 3 * 3].reshape(-1, 3).mean(axis=1)
    return (x / 32768.0).astype(np.float32)


def make_asr(asr_dir: Path = ASR_DIR, threads=4):
    import sherpa_onnx
    sv = asr_dir / "sense-voice"
    rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(sv / "model.int8.onnx"), tokens=str(sv / "tokens.txt"), num_threads=threads, language="zh",
        use_itn=True)
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(asr_dir / "silero_vad.onnx")
    cfg.silero_vad.threshold = 0.5
    cfg.silero_vad.min_silence_duration = 0.4
    cfg.silero_vad.min_speech_duration = 0.25
    cfg.silero_vad.max_speech_duration = 8.0
    cfg.sample_rate = OpusMic.RATE
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)
    return rec, vad


def recognize(rec, samples: np.ndarray) -> str:
    s = rec.create_stream()
    s.accept_waveform(OpusMic.RATE, samples)
    rec.decode_stream(s)
    return s.result.text.strip()


# ============================================================================================ main loop
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--act", action="store_true", help="really send the commands to the service (else: dry run)")
    p.add_argument("--places", type=Path, default=HOME / "voice_places.json")
    p.add_argument("--api", default=API)
    p.add_argument("--iface", default="eth10")
    p.add_argument("--asr", type=Path, default=ASR_DIR)
    p.add_argument("--awake-s", type=float, default=8.0, help="after the wake word, commands need no wake word")
    p.add_argument("--quiet", action="store_true", help="do not answer on the speaker")
    p.add_argument("--wav", type=Path, help="recognise this 16 kHz+ WAV file instead of the microphone, and exit")
    p.add_argument("--mark", metavar="NAME", help="save where the robot is now (from the service) as place NAME, exit")
    a = p.parse_args(argv)

    if a.mark:
        place = mark_here(a.mark, a.places, Service(a.api).state())
        print(f"已保存地点 {a.mark}：{place['floor']} ({place['position'][0]:.2f}, {place['position'][1]:.2f}) → {a.places}")
        return 0
    places = load_places(a.places)
    rec, vad = make_asr(a.asr)
    if a.wav:
        import wave
        w = wave.open(str(a.wav))
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, w.getnchannels()).mean(axis=1)
        x = np.interp(np.arange(0, len(x), w.getframerate() / OpusMic.RATE), np.arange(len(x)), x)
        x = (x / 32768.0).astype(np.float32)
        for i in range(0, len(x), 512):
            vad.accept_waveform(x[i:i + 512])
        vad.flush()
        while not vad.empty():
            seg = vad.front
            text = recognize(rec, np.asarray(seg.samples, np.float32))
            print(f"{seg.start / OpusMic.RATE:6.1f}s  {text!r}  → {parse_command(text, places, awake=True)}")
            vad.pop()
        return 0

    sys.path.insert(0, str(ROOT / "third_party" / "unitree_sdk2_python"))
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    ChannelFactoryInitialize(0, a.iface)
    speak = None
    if not a.quiet:
        from go2_voice import robot_speaker
        speak = robot_speaker()
    from go2_voice import speaking_until
    service = Service(a.api)
    chunks: queue.Queue = queue.Queue(maxsize=500)
    mute_until = [0.0]                                  # its own voice must not be heard as a command

    def muted():
        # this process speaking, or the navigation service's announcements (go2_voice.SPEAKING)
        return time.time() < max(mute_until[0], speaking_until())

    def on_pcm(x):
        if not muted():
            try:
                chunks.put_nowait(x)
            except queue.Full:
                pass
    mic = OpusMic(on_pcm)

    def say(text):
        print("  说：", text, flush=True)
        if speak is None:
            return
        mute_until[0] = float("inf")
        try:
            speak(text)
        except Exception as exc:                        # noqa: BLE001
            print("  播报失败：", exc, flush=True)
        finally:
            mute_until[0] = time.time() + 0.6
            vad.reset()

    print(f"语音指令：{'执行' if a.act else '演练（只识别和播报，不发指令）'}；唤醒词 {WAKE[0]}；地点 {list(places) or '无'}",
          flush=True)
    awake_until, pending = 0.0, np.zeros(0, np.float32)
    last_report = time.time()
    was_muted = False
    while True:
        try:
            pending = np.concatenate([pending, chunks.get(timeout=1.0)])
        except queue.Empty:
            pass
        if muted():
            # the robot is speaking: drop what is buffered too, so no utterance carries the start of its own words
            if not was_muted:
                vad.reset()
                pending = np.zeros(0, np.float32)
                while not chunks.empty():
                    chunks.get_nowait()
            was_muted = True
            continue
        was_muted = False
        if time.time() - last_report > 30:
            last_report = time.time()
            if time.time() - mic.last > 2:
                print("  ⚠ 麦克风数据中断", flush=True)
        while len(pending) >= 512:
            vad.accept_waveform(pending[:512])
            pending = pending[512:]
        while not vad.empty():
            seg = np.asarray(vad.front.samples, np.float32)
            vad.pop()
            t0 = time.time()
            text = recognize(rec, seg)
            if not text:
                continue
            cmd, arg, woke = parse_command(text, places, awake=time.time() < awake_until)
            print(f"{time.strftime('%H:%M:%S')} 听到 {text!r}（{len(seg) / OpusMic.RATE:.1f}s 语音，识别 "
                  f"{time.time() - t0:.2f}s）→ {cmd or '-'} {arg or ''}", flush=True)
            if woke:
                awake_until = time.time() + a.awake_s
            if cmd is None:
                if woke and not arg:
                    say("我在。")
                elif arg:
                    say(arg if arg.startswith("不认识") else "没听懂，请再说一遍。")
                continue
            awake_until = 0.0
            try:
                say(execute(cmd, arg, places, service, a.act))
            except Exception as exc:                    # noqa: BLE001 -- e.g. the service refused (not armed)
                print("  失败：", exc, flush=True)
                say(f"做不到：{exc}")


if __name__ == "__main__":
    sys.exit(main())
