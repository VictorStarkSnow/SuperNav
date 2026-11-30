"""The Go2 front camera as low-bitrate H.264 for the web page: hardware encoded on the dock (NVENC), played in the
browser through Media Source Extensions. A process of its own, next to go2_multifloor_service.py; it never talks to
the robot itself and nothing in navigation waits on it.

    camera.jpg of the service (1920x1080 JPEG, ~170 KB, at most --camera-hz)  ->  this process (only while watched):
    JPEG decode -> scale -> nvv4l2h264enc (CBR, no B frames, an IDR every --gop frames and for every new viewer)
    -> fMP4, one fragment per frame (go2_fmp4) -> GET /video.mp4 to every viewer

On a slow link a viewer that falls behind (more than --max-queue frames waiting) loses the frames in between and
waits for the next keyframe (a fresh one is asked for): the picture jumps, it never lags seconds behind.

    # on the Go2 dock, with the system Python (GStreamer, PyGObject; not the venv):
    python3 scripts/local/go2_video_stream.py --source http://127.0.0.1:8792/api/go2real/camera.jpg --port 8793
    # 4G / far radio:  --width 640 --height 360 --kbps 500 --fps 5
    # a browser:       http://<dock>:8793/   (the multifloor page uses it when it answers, else its JPEG pictures)

    GET /video.mp4   init segment + fragments, Connection: close
    GET /stats       JSON: codec, size, fps, kbps, viewers, drops, encode ms
    GET /player.js   the MSE player the pages load (go2_video_player.js next to this file)
    GET /            a page with the player alone
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import socket
import sys
import threading
import time
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from go2_fmp4 import Fmp4Muxer  # noqa: E402

PLAYER = Path(__file__).resolve().parent / "go2_video_player.js"


# ============================================================================================ encoders
def gst_pipeline(width, height, fps, kbps, gop, hardware=True, vbv_frames=0.0):
    """the GStreamer pipeline: JPEG in through appsrc "src", H.264 access units out through appsink "sink" """
    src = (f"appsrc name=src is-live=true format=time do-timestamp=false block=false max-bytes=2000000 "
           f"caps=image/jpeg,framerate={fps}/1")
    out = ("h264parse config-interval=-1 ! video/x-h264,stream-format=byte-stream,alignment=au ! "
           "appsink name=sink emit-signals=true sync=false max-buffers=4 drop=false")
    if hardware:
        # nvjpegdec: the JPEG engine; nvvidconv: scale on the VIC into NVMM; nvv4l2h264enc: NVENC. control-rate=1 is
        # CBR, preset-level=1 the fastest, no B frames (the Jetson default), SPS/PPS before every IDR.
        # vbv_frames: the rate control's buffer in frames; small caps the size of a keyframe (a 170 KB IDR takes
        # 0.7 s on a 2 Mbit/s link) at the price of a blurrier keyframe
        vbv = f"vbv-size={int(kbps * 1000 / fps * vbv_frames)} " if vbv_frames > 0 else ""
        return (f"{src} ! nvjpegdec ! nvvidconv ! video/x-raw(memory:NVMM),format=NV12,width={width},height={height} ! "
                f"nvv4l2h264enc name=enc bitrate={kbps * 1000} control-rate=1 iframeinterval={gop} idrinterval={gop} {vbv}"
                f"insert-sps-pps=true insert-aud=false preset-level=1 maxperf-enable=true profile=0 ! {out}")
    return (f"{src} ! jpegdec ! videoscale ! videoconvert ! video/x-raw,format=I420,width={width},height={height} ! "
            f"x264enc name=enc bitrate={kbps} tune=zerolatency speed-preset=ultrafast key-int-max={gop} bframes=0 "
            f"byte-stream=true ! video/x-h264,profile=baseline ! {out}")


class GstEncoder:
    """JPEG in (push), H.264 access units out (on_au(bytes, t)); keyframe() asks for an IDR now"""

    def __init__(self, on_au, width=1280, height=720, fps=5, kbps=1500, gop=10, hardware=True, vbv_frames=0.0):
        import gi
        gi.require_version("Gst", "1.0")
        gi.require_version("GstVideo", "1.0")
        from gi.repository import Gst, GstVideo
        Gst.init(None)
        self.Gst, self.GstVideo, self.on_au = Gst, GstVideo, on_au
        self.description = gst_pipeline(width, height, fps, kbps, gop, hardware, vbv_frames)
        self.pipeline = Gst.parse_launch(self.description)
        self.src = self.pipeline.get_by_name("src")
        self.sink = self.pipeline.get_by_name("sink")
        self.sink.connect("new-sample", self._sample)
        self.times = {}                       # pts -> (capture time, push time)
        self.times_lock = threading.Lock()    # push() and the streaming thread's _sample() both use it
        self.want_key = False                 # set from any thread, the IDR is asked for in push()'s thread
        self.encode_ms = deque(maxlen=50)
        self.name = "nvv4l2h264enc" if hardware else "x264enc"
        self.enc, self.hardware = self.pipeline.get_by_name("enc"), hardware
        if self.pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("GStreamer pipeline failed to start: " + self.description)

    def push(self, jpeg: bytes, t: float, pts_s: float):
        if self.want_key:
            self.want_key = False
            self.sink.send_event(self.GstVideo.video_event_new_upstream_force_key_unit(self.Gst.CLOCK_TIME_NONE,
                                                                                      True, 0))
        buf = self.Gst.Buffer.new_allocate(None, len(jpeg), None)    # a copy GStreamer owns (new_wrapped may
        buf.fill(0, jpeg)                                            # outlive the Python bytes: a crash)
        buf.pts = int(pts_s * 1e9)
        buf.duration = self.Gst.CLOCK_TIME_NONE
        with self.times_lock:
            self.times[buf.pts] = (t, time.monotonic())
            if len(self.times) > 100:
                for k in sorted(self.times)[:50]:
                    self.times.pop(k, None)
        self.src.emit("push-buffer", buf)

    def _sample(self, sink):
        sample = sink.emit("pull-sample")
        buf = sample.get_buffer()
        ok, info = buf.map(self.Gst.MapFlags.READ)
        if not ok:
            return self.Gst.FlowReturn.OK
        data = bytes(info.data)
        buf.unmap(info)
        with self.times_lock:
            t, pushed = self.times.pop(buf.pts, (time.monotonic(), None))
        if pushed is not None:
            self.encode_ms.append((time.monotonic() - pushed) * 1000)
        self.on_au(data, t)
        return self.Gst.FlowReturn.OK

    def set_kbps(self, kbps):
        """the bitrate, while running (NVENC takes bit/s, x264 kbit/s)"""
        self.enc.set_property("bitrate", int(kbps * 1000) if self.hardware else int(kbps))

    def keyframe(self):
        self.want_key = True                  # sent with the next picture, from the thread that pushes

    def close(self):
        self.pipeline.set_state(self.Gst.State.NULL)


# ============================================================================================ viewers
class Viewer:
    def __init__(self, broadcaster, name=""):
        self.b, self.name = broadcaster, name
        self.queue = deque()
        self.cond = threading.Condition()
        self.need_key = True
        self.version = -1                     # init segment sent
        self.sent = self.dropped = 0
        self.closed = False


class Broadcaster:
    """the newest init segment and fragments to every viewer; a viewer more than max_queue frames behind loses
    the frames in between and starts again at the next keyframe"""

    def __init__(self, max_queue=4, keyframe=None, clock=time.monotonic):
        self.max_queue, self.request_key, self.clock = max_queue, keyframe or (lambda: None), clock
        self.lock = threading.Lock()
        self.viewers: list[Viewer] = []
        self.init, self.version = b"", 0
        self.last_viewer = -math.inf
        self.last_key_request = -math.inf
        self.sent = deque(maxlen=200)          # (time, bytes) of every fragment published
        self.drops = 0

    def watching(self, idle_s=3.0):
        with self.lock:
            return bool(self.viewers) or self.clock() - self.last_viewer < idle_s

    def keyframe(self):
        now = self.clock()
        if now - self.last_key_request > 0.5:
            self.last_key_request = now
            self.request_key()

    def join(self, name=""):
        v = Viewer(self, name)
        with self.lock:
            self.viewers.append(v)
            self.last_viewer = self.clock()
        self.keyframe()
        return v

    def leave(self, v):
        with self.lock:
            if v in self.viewers:
                self.viewers.remove(v)
            self.last_viewer = self.clock()
        with v.cond:
            v.closed = True
            v.cond.notify_all()

    def publish(self, fragment: bytes, key: bool, init: bytes, version: int):
        if not fragment:
            return
        now = self.clock()
        with self.lock:
            self.init, self.version = init, version
            self.sent.append((now, len(fragment)))
            viewers = list(self.viewers)
        want_key = False
        for v in viewers:
            with v.cond:
                if v.need_key and not key:
                    continue
                if len(v.queue) >= self.max_queue:            # this viewer's link is slower than the stream
                    v.dropped += len(v.queue)
                    self.drops += len(v.queue)
                    v.queue.clear()
                    if not key:
                        v.need_key, want_key = True, True
                        continue
                if v.version != version:
                    v.queue.append(init)
                    v.version = version
                v.queue.append(fragment)
                v.need_key = False
                v.cond.notify_all()
        if want_key:
            self.keyframe()

    def next(self, v: Viewer, timeout=1.0):
        """the next bytes for a viewer, b"" on timeout, None once closed"""
        with v.cond:
            if not v.queue and not v.closed:
                v.cond.wait(timeout)
            if v.closed:
                return None
            return v.queue.popleft() if v.queue else b""

    def kbps(self, window=3.0):
        now = self.clock()
        with self.lock:
            return sum(n for t, n in self.sent if now - t <= window) * 8 / 1000 / window

    def fps(self, window=3.0):
        now = self.clock()
        with self.lock:
            return sum(1 for t, _ in self.sent if now - t <= window) / window


# ============================================================================================ adaptive bitrate
class RateControl:
    """The encoder's bitrate follows the slowest viewer's link. Congested: a viewer lost frames (its queue
    overflowed) or reports a drift (pictures arriving later and later: a buffer somewhere in the network is
    filling) above drift_ms. Then the bitrate drops to `down` of itself at once (at most every hold_s); after
    calm_s without congestion it rises by `up` again, up to the configured bitrate."""

    def __init__(self, max_kbps, min_kbps=150, drift_ms=300, down=0.6, up=1.25, hold_s=1.5, calm_s=8.0,
                 clock=time.monotonic):
        self.max_kbps, self.min_kbps, self.drift_ms = max_kbps, min(min_kbps, max_kbps), drift_ms
        self.down, self.up, self.hold_s, self.calm_s, self.clock = down, up, hold_s, calm_s, clock
        self.kbps = max_kbps
        self.reports = {}                     # viewer id -> (time, drift ms)
        self.last_drops = 0
        self.last_change = self.last_congestion = -math.inf
        self.changes = deque(maxlen=50)       # (time, kbps, why)

    def report(self, viewer, drift_ms):
        self.reports[str(viewer)[:40]] = (self.clock(), float(drift_ms))

    def update(self, drops_total):
        """-> the new bitrate when it changes, else None"""
        now = self.clock()
        self.reports = {k: v for k, v in self.reports.items() if now - v[0] < 3.0}
        drift = max((d for _, d in self.reports.values()), default=0.0)
        dropped = drops_total > self.last_drops
        self.last_drops = drops_total
        why = "丢帧" if dropped else f"延迟漂移 {drift:.0f} ms" if drift > self.drift_ms else ""
        if why:
            self.last_congestion = now
            if now - self.last_change >= self.hold_s and self.kbps > self.min_kbps:
                return self._set(max(self.min_kbps, round(self.kbps * self.down)), now, why)
        elif (self.kbps < self.max_kbps and now - self.last_congestion >= self.calm_s
              and now - self.last_change >= self.calm_s):
            return self._set(min(self.max_kbps, round(self.kbps * self.up)), now, "链路通畅")
        return None

    def _set(self, kbps, now, why):
        self.kbps, self.last_change = kbps, now
        self.changes.append((now, kbps, why))
        return kbps


# ============================================================================================ the stream
class VideoStream:
    """fetch JPEGs while someone watches, encode, mux, publish"""

    def __init__(self, fetch, make_encoder, width, height, fps, idle_s=3.0, max_queue=4, clock=time.monotonic,
                 rate: RateControl | None = None):
        self.fetch, self.fps, self.idle_s, self.clock = fetch, fps, idle_s, clock
        self.width, self.height = width, height
        self.mux = Fmp4Muxer(width, height)
        self.lock = threading.Lock()
        self.encoder = make_encoder(self._on_au)
        self.broadcaster = Broadcaster(max_queue=max_queue, keyframe=self.encoder.keyframe, clock=clock)
        self.t0 = None
        self.t0_wall = None                  # wall clock at t0: decode time 0 of the stream
        self.last_digest = None
        self.frames_in = self.duplicates = 0
        self.fetch_ms = deque(maxlen=50)
        self.error = ""
        self.rate = rate
        self.last_rate_check = -math.inf

    def adapt(self):
        """once a second: the bitrate the viewers' links can take"""
        now = self.clock()
        if self.rate is None or now - self.last_rate_check < 1.0:
            return
        self.last_rate_check = now
        kbps = self.rate.update(self.broadcaster.drops)
        if kbps is not None and hasattr(self.encoder, "set_kbps"):
            self.encoder.set_kbps(kbps)

    def _on_au(self, au: bytes, t: float):
        with self.lock:
            fragment = self.mux.add(au, t)
            key = bool(fragment) and self.mux.last_key
            init, version = self.mux.init, self.mux.version
        self.broadcaster.publish(fragment, key, init, version)

    def step(self):
        """one picture if someone watches; True if one was pushed"""
        if not self.broadcaster.watching(self.idle_s):
            self.last_digest = None
            return False
        t = self.clock()
        try:
            jpeg = self.fetch()
            self.error = ""
        except Exception as exc:              # no picture now: try again next period
            jpeg, self.error = None, repr(exc)
        self.fetch_ms.append((self.clock() - t) * 1000)
        if not jpeg or jpeg[:2] != b"\xff\xd8" or jpeg.rstrip(b"\x00")[-2:] != b"\xff\xd9":
            return False                      # nothing, or not a whole JPEG: never hand the decoder half a picture
        digest = hashlib.blake2b(jpeg[-4096:], digest_size=8).digest()
        if digest == self.last_digest:        # the service had no newer picture
            self.duplicates += 1
            return False
        self.last_digest = digest
        if self.t0 is None:
            self.t0, self.t0_wall = t, time.time() - (self.clock() - t)
        self.frames_in += 1
        self.encoder.push(jpeg, t, t - self.t0)
        return True

    def run(self, stopping: threading.Event):
        period = 1.0 / self.fps
        while not stopping.is_set():
            t0 = self.clock()
            pushed = self.step()
            self.adapt()
            stopping.wait(max(0.01, (period if pushed or self.broadcaster.watching(self.idle_s) else 0.2)
                              - (self.clock() - t0)))

    def stats(self):
        b = self.broadcaster
        enc = list(getattr(self.encoder, "encode_ms", []))
        with b.lock:
            viewers = [{"name": v.name, "queue": len(v.queue), "sent": v.sent, "dropped": v.dropped} for v in b.viewers]
        return {"codec": self.mux.codec, "width": self.width, "height": self.height, "encoder": getattr(self.encoder, "name", ""),
                "fps": round(b.fps(), 1), "kbps": round(b.kbps()), "viewers": viewers, "drops": b.drops,
                "frames_in": self.frames_in, "duplicates": self.duplicates,
                "encode_ms": round(sum(enc) / len(enc), 1) if enc else None,
                "fetch_ms": round(sum(self.fetch_ms) / len(self.fetch_ms), 1) if self.fetch_ms else None,
                "error": self.error, "wall": time.time(), "t0_wall": self.mux_t0_wall(),
                "target_kbps": self.rate.kbps if self.rate else None,
                "rate_changes": [{"kbps": k, "why": w, "ago_s": round(self.clock() - t, 1)}
                                 for t, k, w in list(self.rate.changes)[-5:]] if self.rate else []}

    def mux_t0_wall(self):
        """wall clock of decode time 0 (the muxer counts from its first frame's capture time)"""
        if self.mux.t0 is None or self.t0 is None:
            return None
        return self.t0_wall + (self.mux.t0 - self.t0)


# ============================================================================================ HTTP
def same_host(origin, host):
    """a page of the same machine (any port) may read the video; other sites may not"""
    if not origin or not host:
        return False
    return urlsplit(origin).hostname == urlsplit("//" + host).hostname


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "go2-video"

    def log_message(self, *_):
        pass

    def _cors(self):
        origin = self.headers.get("Origin")
        if same_host(origin, self.headers.get("Host")):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        stream, path = self.server.stream, urlsplit(self.path).path
        try:
            if path == "/stats":
                return self._send(200, json.dumps(stream.stats()).encode(), "application/json")
            if path == "/player.js" and PLAYER.is_file():
                return self._send(200, PLAYER.read_bytes(), "text/javascript; charset=utf-8")
            if path == "/":
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if path == "/video.mp4":
                return self._video(stream)
            if path == "/feedback":                # the player: how far behind its pictures arrive
                q = parse_qs(urlsplit(self.path).query)
                if stream.rate is not None:
                    try:
                        stream.rate.report(q.get("id", ["?"])[0], float(q.get("drift", ["0"])[0]))
                    except ValueError:
                        pass
                return self._send(204, b"", "text/plain")
            return self._send(404, b"not found", "text/plain")
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            pass

    def _video(self, stream):
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self._cors()
        self.end_headers()
        # a small send buffer: what the kernel holds is latency the drop policy cannot see
        self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, self.server.sndbuf)
        self.connection.settimeout(10.0)
        b = stream.broadcaster
        v = b.join(f"{self.client_address[0]}:{self.client_address[1]}")
        try:
            while not self.server.stopping.is_set():
                data = b.next(v)
                if data is None:
                    break
                if data:
                    self.wfile.write(data)
                    v.sent += 1
        finally:
            b.leave(v)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Go2 camera</title><style>body{margin:0;background:#111;color:#ddd;font:13px system-ui}video{width:100%;max-height:92vh;
background:#000}#s{padding:6px 10px}</style><video id="v" muted autoplay playsinline></video><div id="s">connecting…</div>
<script src="/player.js"></script><script>
const p = Go2Video.attach(document.getElementById("v"), "", s => document.getElementById("s").textContent = s);
</script>"""


def http_fetch(url, timeout=1.0):
    def fetch():
        with urllib.request.urlopen(url + ("&" if "?" in url else "?") + "observer=1", timeout=timeout) as r:
            return r.read() if r.status == 200 else None
    return fetch


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="http://127.0.0.1:8792/api/go2real/camera.jpg", help="URL of a JPEG picture")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8793)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=float, default=5.0, help="pictures a second (the service grabs at most --camera-hz)")
    p.add_argument("--kbps", type=int, default=1500, help="H.264 bitrate (CBR)")
    p.add_argument("--gop", type=int, default=0, help="frames between IDRs (default: 2 s)")
    p.add_argument("--vbv-frames", type=float, default=0.0,
                   help="NVENC rate-control buffer in frames (e.g. 3: keyframes at most ~3 frames' worth of bits); 0: default")
    p.add_argument("--max-queue", type=int, default=4, help="frames a viewer may fall behind before it skips ahead")
    p.add_argument("--sndbuf", type=int, default=32768, help="socket send buffer per viewer (bytes)")
    p.add_argument("--min-kbps", type=int, default=150, help="adaptive bitrate: never below this")
    p.add_argument("--fixed-rate", action="store_true", help="no adaptive bitrate: always --kbps")
    p.add_argument("--software", action="store_true", help="x264enc instead of NVENC (not on the dock)")
    a = p.parse_args()
    gop = a.gop or max(1, round(2 * a.fps))
    fps_int = max(1, round(a.fps))
    stream = VideoStream(http_fetch(a.source), lambda on_au: GstEncoder(on_au, a.width, a.height, fps_int, a.kbps, gop,
                                                                         hardware=not a.software,
                                                                         vbv_frames=a.vbv_frames),
                         a.width, a.height, a.fps, max_queue=a.max_queue,
                         rate=None if a.fixed_rate else RateControl(a.kbps, a.min_kbps))
    stopping = threading.Event()
    threading.Thread(target=stream.run, args=(stopping,), daemon=True).start()
    server = Server((a.host, a.port), Handler)
    server.stream, server.stopping, server.sndbuf = stream, stopping, a.sndbuf
    print(f"go2 video: http://{a.host}:{a.port}/  {a.width}x{a.height} {a.fps} fps {a.kbps} kbit/s, "
          f"IDR every {gop} frames, {stream.encoder.name}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stopping.set()
        server.server_close()
        stream.encoder.close()


if __name__ == "__main__":
    main()
