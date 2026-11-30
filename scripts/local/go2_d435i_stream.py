#!/usr/bin/env python3
"""D435i preview on the Go2 dock: ROS camera topics -> MJPEG / JPEG / JSON over HTTP.

Runs on the robot (Jetson, Python 3.8, ROS Noetic) next to `roslaunch realsense2_camera rs_camera.launch`, which
owns the camera; navigation subscribes to the same topics, so the viewer never opens the D435i itself.

    color  /camera/color/image_raw/compressed   the driver's JPEG, forwarded byte for byte (no decode here)
    depth  /camera/depth/image_rect_raw         16UC1 mm; colorized (0.2-6 m, black = no data) at most
                                                `--depth-hz` per second, and only while someone is watching

Endpoints (default http://192.168.123.18:8090):
    /color.mjpg  /depth.mjpg   multipart MJPEG streams (an <img src> shows them)
    /color.jpg   /depth.jpg    newest single frame
    /stats.json                rates, sizes, frame age, watchers, nearest depth in the centre
    Colour is off by default (supernav-d435i-camera runs the driver with enable_color:=false): /color.* then answer
    503 {"error": "color_off", ...} at once and stats.json has color.enabled = false.
    /depth.u16?after=SEQ       newest raw depth, decimated by --raw-step (uint16 mm, little endian, row major), for
                               the navigator's obstacle guard (go2_depth.DepthFeed); blocks up to 1 s for a frame
                               newer than SEQ. Headers: X-Seq, X-Width, X-Height, X-Step, X-Age (s since the ROS
                               stamp, on this computer's clock: the reader needs no clock sync)
Read-only: it never moves the robot and does not touch the camera settings.

    source /opt/ros/noetic/setup.bash
    python3 go2_d435i_stream.py --host 192.168.123.18 --port 8090
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import CompressedImage, Image

BOUNDARY = b"frame"


class Rate:
    def __init__(self):
        self.times = []

    def tick(self, now):
        self.times = [t for t in self.times if now - t < 2.0] + [now]

    def hz(self, now):
        ts = [t for t in self.times if now - t < 2.0]
        return round((len(ts) - 1) / (ts[-1] - ts[0]), 1) if len(ts) > 1 and ts[-1] > ts[0] else 0.0


class Feed:
    """newest JPEG of one stream; waiters block on a condition until a newer one arrives"""

    def __init__(self):
        self.cond = threading.Condition()
        self.jpeg, self.seq, self.at, self.watchers = None, 0, 0.0, 0
        self.rate = Rate()

    def put(self, jpeg):
        now = time.monotonic()
        with self.cond:
            self.jpeg, self.seq, self.at = jpeg, self.seq + 1, now
            self.rate.tick(now)
            self.cond.notify_all()

    def wait(self, after, timeout=2.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != after, timeout=timeout)
            return self.jpeg, self.seq


COLOR_GONE_S = 3.0
COLOR_OFF_TEXT = "彩色流已关闭（相机单元 enable_color:=false）；预览需要时改为 true 并重启 supernav-d435i-camera"


class Bridge:
    def __init__(self, depth_hz, quality, max_m, raw_step=4):
        self.color, self.depth = Feed(), Feed()
        self.depth_period, self.quality, self.max_m = 1.0 / depth_hz, int(quality), float(max_m)
        self.raw, self.raw_seq, self.done_seq = None, 0, 0
        self.lock = threading.Lock()
        self.raw_step = int(raw_step)
        self.raw_cond = threading.Condition(self.lock)
        self.color_in, self.depth_in = Rate(), Rate()
        self.centre_m = None
        self.colormap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
        rospy.Subscriber("/camera/color/image_raw/compressed", CompressedImage, self.on_color, queue_size=1, buff_size=2 ** 22)
        rospy.Subscriber("/camera/depth/image_rect_raw", Image, self.on_depth, queue_size=1, buff_size=2 ** 22)
        threading.Thread(target=self.depth_loop, daemon=True).start()

    def on_color(self, msg):
        self.color_in.tick(time.monotonic())
        self.color.put(bytes(msg.data))            # already JPEG from the driver: forward as is

    def on_depth(self, msg):
        self.depth_in.tick(time.monotonic())
        with self.lock:                            # keep only the newest; the encoder picks it up
            self.raw, self.raw_seq = msg, self.raw_seq + 1
            self.raw_cond.notify_all()

    def raw_depth(self, after, timeout=1.0):
        """-> (decimated uint16 depth, seq, age_s) of a frame newer than `after`, or None"""
        with self.raw_cond:
            self.raw_cond.wait_for(lambda: self.raw is not None and self.raw_seq != after, timeout=timeout)
            msg, seq = self.raw, self.raw_seq
        if msg is None or seq == after:
            return None
        d = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.width)[::self.raw_step, ::self.raw_step]
        return np.ascontiguousarray(d).astype("<u2"), seq, max(0.0, time.time() - msg.header.stamp.to_sec())

    def depth_loop(self):
        while not rospy.is_shutdown():
            t0 = time.monotonic()
            with self.lock:
                msg, seq = self.raw, self.raw_seq
            if msg is not None and seq != self.done_seq:
                self.done_seq = seq
                d = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.width)
                h, w = d.shape
                c = d[h * 2 // 5:h * 3 // 5, w * 2 // 5:w * 3 // 5]
                c = c[c > 0]
                self.centre_m = round(float(np.percentile(c, 5)) / 1000.0, 2) if c.size > 50 else None
                if self.depth.watchers > 0 or self.depth.jpeg is None:
                    m = d.astype(np.float32) / 1000.0
                    scaled = np.clip((m - 0.2) / (self.max_m - 0.2), 0, 1)
                    img = cv2.applyColorMap((255 - scaled * 255).astype(np.uint8), self.colormap)
                    img[d == 0] = 0
                    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                    if ok:
                        self.depth.put(buf.tobytes())
            time.sleep(max(0.0, self.depth_period - (time.monotonic() - t0)))

    def color_off(self, now=None):
        """no colour frame for COLOR_GONE_S: the driver runs with enable_color:=false (the default, it saves CPU)"""
        at = self.color.at
        return at is None or (time.monotonic() if now is None else now) - at > COLOR_GONE_S

    def stats(self):
        now = time.monotonic()
        out = {}
        for name, feed, rin in (("color", self.color, self.color_in), ("depth", self.depth, self.depth_in)):
            out[name] = dict(in_hz=rin.hz(now), out_hz=feed.rate.hz(now), watchers=feed.watchers,
                             jpeg_kb=round(len(feed.jpeg) / 1024, 1) if feed.jpeg else None,
                             age_s=round(now - feed.at, 2) if feed.at else None)
        out["color"]["enabled"] = not self.color_off(now)
        if not out["color"]["enabled"]:
            out["color"]["message"] = COLOR_OFF_TEXT
        out["centre_nearest_m"] = self.centre_m
        return out


def make_handler(bridge):
    feeds = {"color": bridge.color, "depth": bridge.depth}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send_body(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0].strip("/")
            if path == "stats.json":
                return self.send_body(200, "application/json", json.dumps(bridge.stats()).encode())
            if path == "depth.u16":
                q = dict(kv.partition("=")[::2] for kv in self.path.partition("?")[2].split("&") if kv)
                try:
                    after = int(q.get("after", -1))
                except ValueError:
                    after = -1
                got = bridge.raw_depth(after)
                if got is None:
                    return self.send_body(503, "text/plain", b"no new depth frame")
                d, seq, age = got
                body = d.tobytes()
                self.send_response(200)
                for k, v in (("Content-Type", "application/octet-stream"), ("Content-Length", str(len(body))),
                             ("Cache-Control", "no-store"), ("X-Seq", str(seq)), ("X-Width", str(d.shape[1])),
                             ("X-Height", str(d.shape[0])), ("X-Step", str(bridge.raw_step)), ("X-Age", f"{age:.4f}")):
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)
                return
            name, _, ext = path.partition(".")
            feed = feeds.get(name)
            if feed is None or ext not in ("jpg", "mjpg"):
                return self.send_body(404, "text/plain", b"not found")
            if name == "color" and bridge.color_off():
                return self.send_body(503, "application/json; charset=utf-8", json.dumps(
                    {"error": "color_off", "message": COLOR_OFF_TEXT}, ensure_ascii=False).encode())
            if ext == "jpg":
                feed.watchers += 1                  # a still also asks for a fresh depth encode
                try:
                    # depth is encoded on demand: wait for one made now; colour: the newest is fresh enough
                    jpeg, _ = feed.wait(feed.seq if (name == "depth" or feed.jpeg is None) else -1, timeout=2.0)
                finally:
                    feed.watchers -= 1
                return self.send_body(200, "image/jpeg", jpeg) if jpeg else self.send_body(503, "text/plain", b"no frame yet")
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=" + BOUNDARY.decode())
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            feed.watchers += 1
            seq = -1
            try:
                while not rospy.is_shutdown():
                    jpeg, new = feed.wait(seq, timeout=2.0)
                    if jpeg is None or new == seq:
                        continue
                    seq = new
                    self.wfile.write(b"--" + BOUNDARY + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                feed.watchers -= 1

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="192.168.123.18", help="bind address (the robot's internal network by default)")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--depth-hz", type=float, default=5.0, help="max colorized depth frames per second")
    ap.add_argument("--quality", type=int, default=70, help="JPEG quality of the depth preview")
    ap.add_argument("--max-m", type=float, default=6.0, help="far end of the depth colour scale")
    ap.add_argument("--raw-step", type=int, default=4, help="decimation of /depth.u16 (4: 212 x 120, 51 KB)")
    args = ap.parse_args()
    rospy.init_node("go2_d435i_stream", anonymous=False, disable_signals=True)
    bridge = Bridge(args.depth_hz, args.quality, args.max_m, args.raw_step)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(bridge))
    server.daemon_threads = True
    print(f"D435i preview on http://{args.host}:{args.port}/ (color.mjpg, depth.mjpg, stats.json)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        rospy.signal_shutdown("exit")


if __name__ == "__main__":
    main()
