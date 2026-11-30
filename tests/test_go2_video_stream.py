"""go2_fmp4, go2_video_stream (without GStreamer), go2_netem_proxy's link model."""

import asyncio
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/local"))

from go2_fmp4 import (DELTA_FLAGS, KEY_FLAGS, Fmp4Muxer, codec_string, fragment_info, read_boxes,  # noqa: E402
                      split_nals)
from go2_netem_proxy import Link, tcp_proxy  # noqa: E402
from go2_video_stream import Broadcaster, RateControl, VideoStream, gst_pipeline, same_host  # noqa: E402

SPS = bytes([0x67, 0x42, 0xC0, 0x1F, 0xDA, 0x01, 0x40, 0x16, 0xEC, 0x04, 0x40])
PPS = bytes([0x68, 0xCE, 0x3C, 0x80])
IDR = bytes([0x65, 0x88, 0x84]) + b"\x11" * 50
P = bytes([0x41, 0x9A, 0x02]) + b"\x22" * 20
SC = b"\x00\x00\x00\x01"


def au(*nals):
    return b"".join(SC + n for n in nals)


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


# ============================================================================================ fMP4
def test_split_nals_handles_3_and_4_byte_start_codes():
    data = b"\x00\x00\x00\x01" + SPS + b"\x00\x00\x01" + PPS + b"\x00\x00\x00\x01" + IDR
    assert split_nals(data) == [SPS, PPS, IDR]


def test_muxer_waits_for_parameter_sets_then_emits_one_fragment_per_frame():
    m = Fmp4Muxer(1280, 720)
    assert m.add(au(P), 0.0) == b""                     # no SPS/PPS yet
    first = m.add(au(SPS, PPS, IDR), 0.1)
    assert m.init and m.version == 1 and m.codec == codec_string(SPS) == "avc1.42c01f"
    kinds = [k for k, _ in read_boxes(m.init)]
    assert kinds == ["ftyp", "moov"]
    boxes = read_boxes(first)
    assert [k for k, _ in boxes] == ["moof", "mdat"]
    seq, decode, key = fragment_info(boxes[0][1])
    assert (seq, decode, key) == (1, 0, True)
    # the sample: AVCC, SPS / PPS taken out
    assert boxes[1][1] == struct.pack(">I", len(IDR)) + IDR
    second = m.add(au(P), 0.3)
    seq, decode, key = fragment_info(read_boxes(second)[0][1])
    assert (seq, decode, key) == (2, round(0.2 * 90000), False)
    assert m.last_key is False


def test_trun_data_offset_points_at_the_sample():
    m = Fmp4Muxer(640, 360)
    frag = m.add(au(SPS, PPS, IDR), 0.0)
    moof_size = struct.unpack(">I", frag[:4])[0]
    traf = dict(read_boxes(dict(read_boxes(frag[8:moof_size]))["traf"]))
    trun = traf["trun"]
    offset = struct.unpack(">i", trun[8:12])[0]
    duration, size, flags = struct.unpack(">III", trun[12:24])
    assert frag[offset:offset + size] == struct.pack(">I", len(IDR)) + IDR
    assert flags == KEY_FLAGS != DELTA_FLAGS


def test_new_sps_starts_a_new_init_segment():
    m = Fmp4Muxer(640, 360)
    m.add(au(SPS, PPS, IDR), 0.0)
    sps2 = SPS[:3] + b"\x28" + SPS[4:]
    m.add(au(sps2, PPS, IDR), 0.2)
    assert m.version == 2 and m.codec == "avc1.42c028"


@pytest.mark.skipif(not shutil.which("ffprobe") and not Path.home().joinpath("miniconda3/envs/gae/bin/ffprobe").exists(),
                    reason="no ffmpeg here")
def test_ffmpeg_decodes_the_output(tmp_path):
    ff = shutil.which("ffmpeg") or str(Path.home() / "miniconda3/envs/gae/bin/ffmpeg")
    probe = shutil.which("ffprobe") or str(Path.home() / "miniconda3/envs/gae/bin/ffprobe")
    raw = tmp_path / "t.h264"
    subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10", "-t", "2", "-pix_fmt",
                    "yuv420p", "-c:v", "libx264", "-bf", "0", "-g", "10", "-bsf:v", "h264_mp4toannexb", "-f", "h264",
                    "-y", str(raw)], check=True)
    nals = split_nals(raw.read_bytes())
    aus, cur = [], []
    for n in nals:
        t = n[0] & 0x1F
        if any((x[0] & 0x1F) in (1, 5) for x in cur) and (t in (9, 7, 8, 6) or (t in (1, 5) and n[1] & 0x80)):
            aus.append(cur)
            cur = []
        cur.append(n)
    aus.append(cur)
    m = Fmp4Muxer(320, 240)
    body = b"".join(m.add(b"".join(SC + n for n in a), i / 10) for i, a in enumerate(aus))
    out = tmp_path / "t.mp4"
    out.write_bytes(m.init + body)
    r = subprocess.run([probe, "-v", "error", "-count_frames", "-show_entries", "stream=nb_read_frames,width",
                        "-of", "csv=p=0", str(out)], capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "320,20"


# ============================================================================================ viewers
def test_new_viewer_gets_init_then_starts_at_a_keyframe_and_asks_for_one():
    asked = []
    clock = Clock()
    b = Broadcaster(max_queue=4, keyframe=lambda: asked.append(clock.t), clock=clock)
    v = b.join("a")
    assert asked == [100.0]
    b.publish(b"P1", False, b"INIT", 1)
    assert b.next(v, timeout=0) == b""                  # no keyframe yet: nothing
    b.publish(b"K1", True, b"INIT", 1)
    b.publish(b"P2", False, b"INIT", 1)
    assert [b.next(v, 0), b.next(v, 0), b.next(v, 0)] == [b"INIT", b"K1", b"P2"]


def test_slow_viewer_skips_to_the_next_keyframe():
    asked = []
    clock = Clock()
    b = Broadcaster(max_queue=3, keyframe=lambda: asked.append(1), clock=clock)
    v = b.join("slow")
    b.publish(b"K1", True, b"I", 1)
    for i in range(5):
        clock.t += 1
        b.publish(b"P%d" % i, False, b"I", 1)
    assert v.dropped >= 3 and b.drops == v.dropped
    assert len(asked) == 2                              # joined, then fell behind
    assert b.next(v, 0) == b""                           # waits for a keyframe
    b.publish(b"K2", True, b"I", 1)
    assert b.next(v, 0) == b"K2"


def test_new_init_segment_reaches_viewers_before_the_fragment():
    b = Broadcaster(max_queue=8, clock=Clock())
    v = b.join()
    b.publish(b"K1", True, b"I1", 1)
    b.publish(b"K2", True, b"I2", 2)
    assert [b.next(v, 0) for _ in range(4)] == [b"I1", b"K1", b"I2", b"K2"]


def test_watching_lasts_idle_s_after_the_last_viewer():
    clock = Clock()
    b = Broadcaster(clock=clock)
    assert not b.watching(3.0)
    v = b.join()
    b.leave(v)
    clock.t += 2.0
    assert b.watching(3.0)
    clock.t += 1.5
    assert not b.watching(3.0)
    assert b.next(v, 0) is None                         # closed


# ============================================================================================ adaptive bitrate
def test_rate_drops_on_congestion_and_recovers_when_calm():
    clock = Clock()
    rc = RateControl(1500, min_kbps=200, clock=clock)
    assert rc.update(0) is None
    rc.report("v", 800)
    assert rc.update(0) == 900
    clock.t += 1.0
    rc.report("v", 800)
    assert rc.update(0) is None                         # hold_s between steps
    clock.t += 1.0
    rc.report("v", 50)
    assert rc.update(3) == 540                          # dropped frames
    for _ in range(4):
        clock.t += 1.6
        rc.update(3 + _ + 1)
    assert rc.kbps == 200                               # never below min
    clock.t += 9.0
    assert rc.update(7) is None or rc.kbps == 250       # calm for calm_s: up again
    clock.t += 9.0
    assert rc.update(7) in (250, 312)
    assert rc.kbps <= 1500


def test_old_drift_reports_expire():
    clock = Clock()
    rc = RateControl(1000, clock=clock)
    rc.report("v", 2000)
    clock.t += 3.5
    assert rc.update(0) is None


class FakeEncoder:
    name = "fake"

    def __init__(self, on_au):
        self.on_au, self.keys, self.kbps = on_au, 0, None
        self.force = True

    def push(self, jpeg, t, pts):
        key = self.force
        self.force = False
        self.on_au(au(SPS, PPS, IDR) if key else au(P), t)

    def keyframe(self):
        self.keys += 1
        self.force = True

    def set_kbps(self, kbps):
        self.kbps = kbps


def test_stream_encodes_only_while_watched_and_skips_duplicates():
    clock = Clock()
    jpg = lambda c: b"\xff\xd8" + c * 10 + b"\xff\xd9"   # noqa: E731
    pictures = iter([b"half", jpg(b"a"), jpg(b"a"), jpg(b"b")])
    vs = VideoStream(lambda: next(pictures), FakeEncoder, 640, 360, 5, clock=clock, rate=RateControl(800, clock=clock))
    assert vs.step() is False and vs.frames_in == 0     # nobody watches: nothing fetched
    v = vs.broadcaster.join("x")
    assert vs.step() is False and vs.frames_in == 0     # not a whole JPEG: never given to the decoder
    assert vs.step() is True
    assert vs.step() is False and vs.duplicates == 1
    assert vs.step() is True
    out = [vs.broadcaster.next(v, 0) for _ in range(3)]
    assert out[0] == vs.mux.init and fragment_info(read_boxes(out[1])[0][1])[2] is True
    s = vs.stats()
    assert s["codec"] == "avc1.42c01f" and s["frames_in"] == 2 and s["target_kbps"] == 800
    vs.rate.report("x", 900)
    clock.t += 2
    vs.adapt()
    assert vs.encoder.kbps == 480


def test_pipelines_name_the_encoder_and_cap_the_vbv():
    hw = gst_pipeline(1280, 720, 5, 1500, 10, True, vbv_frames=3)
    assert "nvv4l2h264enc name=enc bitrate=1500000" in hw and "vbv-size=900000" in hw and "idrinterval=10" in hw
    sw = gst_pipeline(640, 360, 5, 500, 10, False)
    assert "x264enc name=enc bitrate=500" in sw and "vbv-size" not in sw


def test_only_pages_of_the_same_host_may_read_the_video():
    assert same_host("http://192.168.101.144:8792", "192.168.101.144:8793")
    assert not same_host("http://evil.example", "192.168.101.144:8793")
    assert not same_host(None, "192.168.101.144:8793")


# ============================================================================================ link model
def test_link_delay_rate_loss_and_outage():
    clock = Clock()
    link = Link(rtt_ms=100, loss_pct=0, kbps=80, outages=[(1.0, 2.0)], seed=1, clock=clock)
    t = link.departure(1000, clock.t)                   # 1000 B at 10 kB/s: 0.1 s, plus 50 ms one way
    assert t == pytest.approx(100.15)
    t2 = link.departure(1000, clock.t)                  # queued behind the first
    assert t2 == pytest.approx(100.25)
    clock.t = 101.5                                     # in the outage: held until it ends
    assert link.departure(10, clock.t) == pytest.approx(103.05)
    lossy = Link(rtt_ms=100, loss_pct=100, seed=1, clock=clock)
    assert lossy.departure(10, clock.t) == pytest.approx(clock.t + 0.05 + 0.3)     # RTO = RTT + 200 ms
    assert lossy.udp_fate(clock.t) is None
    assert Link(rtt_ms=0, loss_pct=0, kbps=1000).window() == 65536


def test_tcp_proxy_passes_bytes_with_delay():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def echo():
        c, _ = srv.accept()
        c.sendall(c.recv(100).upper())
        c.close()
    threading.Thread(target=echo, daemon=True).start()
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        lport = s.getsockname()[1]
    asyncio.run_coroutine_threadsafe(tcp_proxy(Link(rtt_ms=200), "127.0.0.1", lport, "127.0.0.1", port), loop)
    time.sleep(0.2)
    t0 = time.monotonic()
    with socket.create_connection(("127.0.0.1", lport), timeout=5) as c:
        c.sendall(b"hello")
        assert c.recv(100) == b"HELLO"
    assert time.monotonic() - t0 >= 0.38                 # connect (one RTT) + request and answer (one RTT)
    loop.call_soon_threadsafe(loop.stop)


# ============================================================================================ the service's HTTP
def test_service_keeps_the_connection_and_gzips_json_only():
    import gzip
    import http.client
    import json

    from go2_multifloor_real import SafetyGate
    from go2_multifloor_service import FakeGo2, Handler, Server, Service
    from multifloor_demo import build_demo

    demo = build_demo()[0]
    robot = FakeGo2(demo, "F1", 1.5, 6.5, 0.0)
    service = Service(robot, demo, SafetyGate(), guard=lambda: False)
    server = Server(("127.0.0.1", 0), Handler)
    server.service = service
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        conn.request("GET", "/api/go2real/state")
        r = conn.getresponse()
        r.read()
        sock = conn.sock
        assert r.version == 11 and r.getheader("Content-Length") and not r.will_close
        conn.request("GET", "/api/go2real/layout", headers={"Accept-Encoding": "gzip"})
        r = conn.getresponse()
        body = r.read()
        assert conn.sock is sock                                    # the same TCP connection
        assert r.getheader("Content-Encoding") == "gzip"
        assert json.loads(gzip.decompress(body))["floors"]
        conn.request("GET", "/api/go2real/camera.jpg", headers={"Accept-Encoding": "gzip"})
        r = conn.getresponse()
        r.read()
        assert r.status == 404 and r.will_close                    # an error closes the connection
        conn.close()
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        conn.request("POST", "/api/go2real/nope", body=b"{}", headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        r.read()
        assert r.status == 404 and r.will_close
    finally:
        server.shutdown()
        server.server_close()
