"""What a bad link does to the Go2 web page: video latency and stalls, the page's heartbeat (the service stops the
robot after --heartbeat-s without a poll), and the UDP watchdog when the navigator runs on another computer.

Every scenario puts go2_netem_proxy's model between this computer and
    the video      go2_video_stream.py (on the dock, or anywhere: --video)
    the service    go2_multifloor_service.py --fake started here twice: as it is (HTTP/1.0, a new TCP connection for
                   every poll) and with HTTP/1.1 keep-alive; never the robot's service, nothing is sent to a robot
    the watchdog   go2_watchdog.Watchdog in this process, heartbeats at 20 Hz through a lossy UDP relay

    python scripts/local/go2_link_test.py --video 192.168.101.144:8793 --seconds 20 --out link.json
"""

from __future__ import annotations

import argparse
import asyncio
import http.client
import json
import math
import os
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from go2_fmp4 import fragment_info, read_boxes  # noqa: E402
from go2_netem_proxy import Link, tcp_proxy, udp_proxy  # noqa: E402
from go2_watchdog import Heartbeat, Watchdog, serve  # noqa: E402

ROOT = HERE.parents[1]
# straight to the dock and to the local services: never through an HTTP proxy from the environment
urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
SCENARIOS = [
    {"name": "直连", "rtt": 0, "loss": 0, "kbps": 0},
    {"name": "RTT 50 ms", "rtt": 50, "loss": 0, "kbps": 0},
    {"name": "RTT 150 ms + 1% 丢包", "rtt": 150, "loss": 1, "kbps": 0},
    {"name": "RTT 150 ms + 5% 丢包", "rtt": 150, "loss": 5, "kbps": 0},
    {"name": "RTT 300 ms + 3% 丢包", "rtt": 300, "loss": 3, "kbps": 0},
    {"name": "2 Mbit/s + RTT 100 ms + 1%", "rtt": 100, "loss": 1, "kbps": 2000},
    {"name": "1 Mbit/s + RTT 150 ms + 2%", "rtt": 150, "loss": 2, "kbps": 1000},
    {"name": "断线 3 s（RTT 100 ms）", "rtt": 100, "loss": 0, "kbps": 0, "outage": (8.0, 3.0)},
]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def pct(values, q):
    if not values:
        return None
    v = sorted(values)
    return v[min(len(v) - 1, int(q * len(v)))]


# ============================================================================================ the pieces
class Loop:
    """an asyncio loop in a thread for the proxies"""

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()

    def start(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop)


def start_service(port, keep_alive):
    code = ("import sys; sys.argv = sys.argv[:1] + sys.argv[2:]; sys.path.insert(0, sys.argv.pop(1)); "
            "import go2_multifloor_service as s; ")
    if keep_alive:
        code += "s.Handler.protocol_version = 'HTTP/1.1'; "
    code += "s.main()"
    args = [sys.executable, "-c", code, "x", str(HERE), "--fake", "--building", str(ROOT / "data/go2/multifloor/building"),
            "--port", str(port), "--no-watchdog", "--camera-hz", "0", "--no-visual"]
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, cwd=ROOT)
    for _ in range(200):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/go2real/state?observer=1", timeout=0.5).read()
            return proc
        except OSError:
            time.sleep(0.1)
    proc.kill()
    raise RuntimeError("fake service did not start: " + proc.stderr.read().decode()[-2000:])


def clock_offset(host, port):
    """robot wall clock - this computer's, from the /stats round trip with the smallest RTT"""
    best = None
    for _ in range(8):
        t0 = time.time()
        s = json.loads(urllib.request.urlopen(f"http://{host}:{port}/stats", timeout=2).read())
        t1 = time.time()
        if best is None or t1 - t0 < best[0]:
            best = (t1 - t0, s["wall"] - (t0 + t1) / 2)
    return best[1], best[0]


def video_client(port, seconds, out, stop, resync_ms=1500, resync_hold=2.0):
    """read /video.mp4 through the proxy as go2_video_player.js does: report the drift every second (through the
    proxy too), reconnect when it stays above resync_ms. Every fragment: (arrival wall time, decode s, key, bytes)"""
    end = time.time() + seconds
    first_byte = None
    t_start = time.time()
    out.setdefault("resyncs", 0)

    def report(drift):
        def send():
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("GET", f"/feedback?id=test&drift={drift:.0f}")
                c.getresponse().read()
                c.close()
            except (OSError, http.client.HTTPException):
                pass
        threading.Thread(target=send, daemon=True).start()

    while time.time() < end and not stop.is_set():
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=max(1.0, end - time.time()))
            conn.request("GET", "/video.mp4")
            r = conn.getresponse()
            buf = b""
            baseline, drift, high, last_report, window_min = math.inf, 0.0, None, time.time(), math.inf
            resync = False
            while time.time() < end and not stop.is_set() and not resync:
                chunk = r.read1(65536)
                if not chunk:
                    break
                if first_byte is None:
                    first_byte = time.time() - t_start
                buf += chunk
                while len(buf) >= 8:
                    size = int.from_bytes(buf[:4], "big")
                    if len(buf) < size:
                        break
                    kind, payload = buf[4:8], buf[8:size]
                    if kind == b"moof":
                        out["moof"] = payload
                    elif kind == b"mdat" and "moof" in out:
                        seq, decode, key = fragment_info(out.pop("moof"))
                        now = time.time()
                        out["frames"].append((now, decode / 90000, key, size))
                        baseline = min(baseline, now - decode / 90000)
                        window_min = min(window_min, (now - decode / 90000 - baseline) * 1000)
                        if now - last_report > 1.0:          # the smallest lateness of the last second
                            last_report, drift, window_min = now, window_min, math.inf
                            report(drift)
                        if drift > resync_ms:
                            high = now if high is None else high
                            if now - high > resync_hold:
                                out["resyncs"] += 1
                                resync = True
                        else:
                            high = None
                    buf = buf[size:]
            conn.close()
        except (OSError, http.client.HTTPException):
            out["reconnects"] += 1
            time.sleep(0.5)
    out["first_byte"] = first_byte


def page_client(port, seconds, out, stop):
    """the page: GET state, wait 300 ms after the answer, again"""
    end = time.time() + seconds
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    while time.time() < end and not stop.is_set():
        t0 = time.time()
        try:
            conn.request("GET", "/api/go2real/state")
            r = conn.getresponse()
            r.read()
            if r.getheader("Connection", "").lower() == "close" or r.version == 10:
                conn.close()
            out["polls"].append((t0, time.time() - t0))
        except (OSError, http.client.HTTPException):
            out["errors"] += 1
            conn.close()
        time.sleep(0.3)


def heartbeat_monitor(port, seconds, out, stop, limit=1.5):
    """the service's own view, read directly (observer=1, not a heartbeat): how old the page's last poll is"""
    end = time.time() + seconds
    over, start = False, None
    while time.time() < end and not stop.is_set():
        try:
            s = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/go2real/state?observer=1", timeout=1).read())
            age = s["heartbeat_age_s"]
            if not out["polls"]:              # before the first poll the age is the service's start-up
                time.sleep(0.05)
                continue
            out["ages"].append((time.time(), age))
            if age > limit and not over:
                over, start = True, time.time()
                out["stops"].append(time.time())
            elif age <= limit:
                over = False
        except OSError:
            pass
        time.sleep(0.05)


def watchdog_test(link_loop, link, seconds, out, stop):
    """a navigator elsewhere: heartbeats at 20 Hz through the link to a watchdog (timeout 0.5 s)"""
    trips = []
    wd = Watchdog(lambda: None, timeout=0.5, log=lambda m: trips.append((time.time(), m)) if m.startswith("触发") else None)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    wd_port = sock.getsockname()[1]
    relay = free_port()
    end = time.time() + seconds
    threading.Thread(target=serve, args=(wd, sock), kwargs={"clock": time.monotonic, "until": time.monotonic() + seconds + 1},
                     daemon=True).start()
    link_loop.start(udp_proxy(link, "127.0.0.1", relay, "127.0.0.1", wd_port))
    time.sleep(0.2)
    hb = Heartbeat(("127.0.0.1", relay), timeout=0.5)
    nav_problems = []
    while time.time() < end and not stop.is_set():
        hb.beat(True, moving=True)
        problem = hb.problem(time.monotonic())
        if problem and hb.answered > -math.inf:
            nav_problems.append((time.time(), problem))
            hb.close()
            hb = Heartbeat(("127.0.0.1", relay), timeout=0.5)        # a new run: the watchdog un-latches
        time.sleep(0.05)
    hb.close()
    out["trips"] = trips
    out["nav_problems"] = nav_problems


# ============================================================================================ one scenario
def run(scenario, video, services, seconds, loop):
    outage = [scenario["outage"]] if scenario.get("outage") else []
    link = Link(scenario["rtt"], scenario["loss"], scenario["kbps"], outage)
    udp_link = Link(scenario["rtt"], scenario["loss"], 0, outage)
    t0 = time.time()
    ports = {}
    if video:
        ports["video"] = free_port()
        loop.start(tcp_proxy(link, "127.0.0.1", ports["video"], video[0], video[1]))
    for name, port in services.items():
        ports[name] = free_port()
        loop.start(tcp_proxy(link, "127.0.0.1", ports[name], "127.0.0.1", port))
    time.sleep(0.3)
    stop = threading.Event()
    res = {"scenario": scenario, "video": {"frames": [], "reconnects": 0}, "wd": {}}
    threads = []
    if video:
        threads.append(threading.Thread(target=video_client, args=(ports["video"], seconds, res["video"], stop)))
    for name, port in services.items():
        res[name] = {"polls": [], "errors": 0, "ages": [], "stops": []}
        threads.append(threading.Thread(target=page_client, args=(ports[name], seconds, res[name], stop)))
        threads.append(threading.Thread(target=heartbeat_monitor, args=(port, seconds, res[name], stop)))
    threads.append(threading.Thread(target=watchdog_test, args=(loop, udp_link, seconds, res["wd"], stop)))
    for t in threads:
        t.start()
    for t in threads:
        t.join(seconds + 15)
    res["t0"] = t0
    res["link"] = dict(link.stats)
    return res


def episodes(ages, limit):
    """how often the page's heartbeat went older than limit (each would have stopped a walking robot)"""
    n, over = 0, False
    for _, age in ages:
        if age > limit and not over:
            n, over = n + 1, True
        elif age <= limit:
            over = False
    return n


def summarize(res, offset, t0_wall, outage):
    s = {"name": res["scenario"]["name"]}
    frames = res["video"]["frames"]
    if frames and t0_wall is not None:
        lat = [(arr - (t0_wall + dec - offset)) * 1000 for arr, dec, key, size in frames]
        arr = [f[0] for f in frames]
        gaps = [(b - a) * 1000 for a, b in zip(arr, arr[1:])]
        span = arr[-1] - arr[0] if len(arr) > 1 else 1
        s["video"] = {"fps": round(len(frames) / max(span, 1e-3), 1), "kbps": round(sum(f[3] for f in frames) * 8 / 1000 / max(span, 1e-3)),
                      "lat_p50": round(pct(lat, 0.5)), "lat_p95": round(pct(lat, 0.95)), "lat_max": round(max(lat)),
                      "gap_max": round(max(gaps)) if gaps else None, "stalls_1s": sum(1 for g in gaps if g > 1000),
                      "first_frame_s": round(frames[0][0] - res["t0"], 2), "reconnects": res["video"]["reconnects"],
                      "resyncs": res["video"].get("resyncs", 0)}
        late = [l for f, l in zip(frames, lat) if f[0] > res["t0"] + res["scenario"].get("seconds", 20) / 2]
        s["video"]["lat_p50_2nd_half"] = round(pct(late, 0.5)) if late else None
        if outage:
            back = [f for f in frames if f[0] > res["t0"] + outage[0] + outage[1]]
            s["video"]["back_after_s"] = round(back[0][0] - (res["t0"] + outage[0] + outage[1]), 2) if back else None
            live = [f for f, l in zip(frames, lat) if f[0] > res["t0"] + outage[0] + outage[1] and l < 500]
            s["video"]["live_after_s"] = round(live[0][0] - (res["t0"] + outage[0] + outage[1]), 2) if live else None
    for name in ("http10", "http11"):
        if name not in res:
            continue
        r = res[name]
        d = [x[1] * 1000 for x in r["polls"]]
        ages = [a for _, a in r["ages"]]
        item = {"polls_per_s": round(len(d) / max(1, res["scenario"].get("seconds", 20)), 2),
                "poll_p50": round(pct(d, 0.5)) if d else None, "poll_p95": round(pct(d, 0.95)) if d else None,
                "poll_max": round(max(d)) if d else None, "heartbeat_age_max": round(max(ages), 2) if ages else None,
                "would_stop": len(r["stops"]), "would_stop_3s": episodes(r["ages"], 3.0), "errors": r["errors"]}
        if outage:
            start = res["t0"] + outage[0]
            after = [t for t in r["stops"] if t >= start]
            item["stop_after_outage_s"] = round(after[0] - start, 2) if after else None
        s[name] = item
    wd = res["wd"]
    s["watchdog"] = {"trips": len(wd.get("trips", [])), "nav_disarms": len(wd.get("nav_problems", []))}
    if outage and wd.get("trips"):
        start = res["t0"] + outage[0]
        after = [t for t, _ in wd["trips"] if t >= start]
        s["watchdog"]["trip_after_outage_s"] = round(after[0] - start, 2) if after else None
    s["link"] = res["link"]
    return s


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", help="HOST:PORT of go2_video_stream.py (none: no video)")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--only", help="comma-separated scenario numbers (1-based)")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    video = None
    if a.video:
        host, port = a.video.rsplit(":", 1)
        video = (host, int(port))
    services, procs = {}, []
    for name, keep in (("http10", False), ("http11", True)):
        port = free_port()
        procs.append(start_service(port, keep))
        services[name] = port
    loop = Loop()
    chosen = [SCENARIOS[int(i) - 1] for i in a.only.split(",")] if a.only else SCENARIOS
    results = []
    try:
        for sc in chosen:
            sc = dict(sc, seconds=a.seconds)
            offset = t0_wall = None
            if video:
                offset, rtt = clock_offset(*video)
            res = run(sc, video, services, a.seconds, loop)
            if video:
                t0_wall = json.loads(urllib.request.urlopen(f"http://{video[0]}:{video[1]}/stats", timeout=2).read())["t0_wall"]
            s = summarize(res, offset or 0.0, t0_wall, sc.get("outage"))
            results.append(s)
            print(json.dumps(s, ensure_ascii=False), flush=True)
            time.sleep(4)                     # the video server forgets the last viewer
    finally:
        for proc in procs:
            proc.terminate()
    if a.out:
        a.out.write_text(json.dumps(results, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
