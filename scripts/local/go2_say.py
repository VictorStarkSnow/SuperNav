#!/usr/bin/env python3
"""Play a sound on the Go2's own speaker (the audiohub service, see
third_party/unitree_sdk2_python/unitree_sdk2py/go2/audiohub/audiohub_client.py).

    python scripts/local/go2_say.py --iface eth10 hello.wav              # megaphone mode: played once, nothing stored
    python scripts/local/go2_say.py --iface eth10 hello.wav --upload     # upload to the audio list, play, delete
    python scripts/local/go2_say.py --iface eth10 hello.mp3 --keep       # upload and keep it in the robot's list
    python scripts/local/go2_say.py --iface eth10 --tone                 # a 1 s test beep
    python scripts/local/go2_say.py --iface eth10 --text "你好，我是 Go2"   # Chinese text-to-speech, offline
    python scripts/local/go2_say.py --iface eth10 --list
    python scripts/local/go2_say.py --iface eth10 --delete UNIQUE_ID

Anything that is not a .wav is converted with ffmpeg to 16-bit mono 44.1 kHz WAV (the format checked on the robot).
The robot's volume is its own setting (VuiClient.SetVolume), left as it is.

Megaphone mode is the default: 2026-12-01 (Go2 EDU) uploaded speech played only its first word ("你好" of 2.8-3.7 s),
whatever the wait after the upload (up to 15 s) and with the pauses dithered, while uploaded tones (3 s, and three
beeps with silent gaps) played whole; the same speech in megaphone mode played whole, and with no wait for the file.

--text: offline speech synthesis with sherpa-onnx (k2-fsa, Apache-2.0) and a Piper VITS voice, default the Chinese
vits-piper-zh_CN-xiao_ya-medium (tts-models release of k2-fsa/sherpa-onnx), unpacked under ~/supernav-go2/tts/.
The text never leaves the robot."""
from __future__ import annotations

import argparse
import io
import math
import shutil
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VOICE = Path.home() / "supernav-go2" / "tts" / "vits-piper-zh_CN-xiao_ya-medium"
ROBOT_RATE = 44100                                  # the WAV format checked on the robot (16-bit mono)
sys.path.insert(0, str(ROOT / "third_party" / "unitree_sdk2_python"))


def tone_wav(hz=880.0, seconds=1.0, rate=44100, level=0.25) -> bytes:
    """a sine beep with 50 ms fades, 16-bit mono"""
    n, fade = int(rate * seconds), int(rate * 0.05)
    frames = b"".join(struct.pack("<h", int(32767 * level * min(1.0, i / fade, (n - i) / fade)
                                             * math.sin(2 * math.pi * hz * i / rate))) for i in range(n))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(frames)
    return buf.getvalue()


def samples_to_wav(samples, rate, out_rate=ROBOT_RATE) -> bytes:
    """float samples (-1..1) at `rate` -> 16-bit mono WAV at out_rate (linear resampling)"""
    import numpy as np

    x = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    if rate != out_rate and len(x) > 1:
        n = int(round(len(x) * out_rate / float(rate)))
        x = np.interp(np.arange(n) * (rate / float(out_rate)), np.arange(len(x)), x)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(out_rate)
        w.writeframes((np.asarray(x) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def make_tts(voice: Path, threads=4):
    """an offline sherpa-onnx TTS for a Piper / VITS voice directory: model .onnx, tokens.txt, and either a lexicon
    (lexicon.txt, with *.fst rules for numbers / dates / phone numbers: the Chinese xiao_ya voice) or espeak-ng-data/"""
    import sherpa_onnx

    voice = Path(voice)
    models = sorted(voice.glob("*.onnx"))
    if not models:
        raise SystemExit(f"{voice} 里没有 .onnx 语音模型（先下载并解压到这里）")
    lexicon, espeak = voice / "lexicon.txt", voice / "espeak-ng-data"
    vits = sherpa_onnx.OfflineTtsVitsModelConfig(model=str(models[0]), tokens=str(voice / "tokens.txt"),
                                                 lexicon=str(lexicon) if lexicon.exists() else "",
                                                 data_dir=str(espeak) if espeak.is_dir() else "")
    config = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(vits=vits, num_threads=threads),
                                          rule_fsts=",".join(str(f) for f in sorted(voice.glob("*.fst"))),
                                          max_num_sentences=1)
    return sherpa_onnx.OfflineTts(config)


def speak_wav(text: str, tts, speed=1.0, sid=0) -> bytes:
    """the text spoken, as WAV bytes for the robot"""
    audio = tts.generate(text, sid=sid, speed=speed)
    if len(audio.samples) == 0:
        raise SystemExit("语音合成没有输出（文字为空，或模型不支持这些字）")
    return samples_to_wav(audio.samples, audio.sample_rate)


def load_wav(path: Path) -> bytes:
    """the file as WAV bytes (converted with ffmpeg unless it is a .wav)"""
    if path.suffix.lower() == ".wav":
        return path.read_bytes()
    if shutil.which("ffmpeg") is None:
        raise SystemExit(f"{path.name} 不是 WAV，且没有 ffmpeg 可以转换")
    return subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", "44100",
                           "-sample_fmt", "s16", "-f", "wav", "-"], check=True, capture_output=True).stdout


def wav_seconds(wav: bytes) -> float:
    with wave.open(io.BytesIO(wav)) as w:
        return w.getnframes() / float(w.getframerate())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio", nargs="?", type=Path, help="a .wav (or anything ffmpeg reads)")
    p.add_argument("--iface", default="eth10", help="the network interface to the robot")
    p.add_argument("--tone", action="store_true", help="play a 1 s 880 Hz test beep instead of a file")
    p.add_argument("--text", help="say this (offline text-to-speech, Chinese by default)")
    p.add_argument("--voice", type=Path, default=DEFAULT_VOICE, help="the TTS voice directory")
    p.add_argument("--speed", type=float, default=1.0, help="speech speed (1 = normal)")
    p.add_argument("--save", type=Path, help="also write the WAV that is played here")
    p.add_argument("--ready", type=float, default=None,
                   help="seconds between the upload and the play request (default: 1 s + the audio's length; "
                        "played at once the robot plays only the first ~0.5 s)")
    p.add_argument("--upload", action="store_true",
                   help="upload to the robot's audio list and play from there (speech: only the first word plays)")
    p.add_argument("--keep", action="store_true", help="upload and keep it in the robot's audio list")
    p.add_argument("--name", default="", help="name in the robot's audio list (default: the file name)")
    p.add_argument("--list", action="store_true", help="print the robot's audio list")
    p.add_argument("--delete", metavar="UNIQUE_ID", help="delete one entry of the robot's audio list")
    a = p.parse_args(argv)

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.go2.audiohub.audiohub_client import AudioHubClient

    ChannelFactoryInitialize(0, a.iface)
    hub = AudioHubClient()
    hub.SetTimeout(5.0)
    hub.Init()
    if a.list:
        code, entries = hub.GetAudioList()
        print(f"返回码 {code}")
        for e in entries or []:
            print(e.get("UNIQUE_ID"), e.get("CUSTOM_NAME"), time.strftime("%Y-%m-%d %H:%M:%S",
                                                                           time.localtime(e.get("ADD_TIME", 0) / 1000)))
        return 0 if code == 0 else 1
    if a.delete:
        code = hub.DeleteAudio(a.delete)
        print(f"删除 {a.delete}：返回码 {code}")
        return 0 if code == 0 else 1
    if not a.tone and a.audio is None and not a.text:
        p.error("给一个音频文件，或 --text / --tone / --list / --delete")
    if a.text:
        t0 = time.monotonic()
        wav = speak_wav(a.text, make_tts(a.voice), speed=a.speed)
        print(f"语音合成 {time.monotonic() - t0:.1f} s")
    else:
        wav = tone_wav() if a.tone else load_wav(a.audio)
    if a.save:
        a.save.write_bytes(wav)
    seconds = wav_seconds(wav)
    if not (a.upload or a.keep):
        code = hub.Megaphone(wav, linger_s=seconds + 0.5)
        print(f"喊话模式播放 {seconds:.1f} s：返回码 {code}")
        return 0 if code == 0 else 1
    name = a.name or ("supernav_tts" if a.text else "supernav_tone" if a.tone else a.audio.stem)
    t0 = time.monotonic()
    code, uid = hub.PlayWav(wav, name, ready_s=a.ready)
    print(f"上传并播放 {name}（{seconds:.1f} s，上传到开始播放 {time.monotonic() - t0:.1f} s）：返回码 {code}，"
          f"UNIQUE_ID {uid}")
    if code == 0 and uid and not a.keep:
        time.sleep(seconds + 1.0)                   # let it finish before it is removed
        print(f"已从机器狗的音频列表删除：返回码 {hub.DeleteAudio(uid)}")
    return 0 if code == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
