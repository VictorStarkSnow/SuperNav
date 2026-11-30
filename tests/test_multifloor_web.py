"""Multi-floor web API: request validation, routes, published files. The worker is exercised when scipy is there."""

import http.client
import json
import sys
import threading
from pathlib import Path

import pytest

from supernav.web.multifloor import MultiFloorController
from supernav.web.server import ViewerServer
from supernav.web.store import SessionStore

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = {"demo": {"simulated": False, "floors": [
    {"id": "F1", "origin": [0.0, 0.0], "shape": [100, 80], "resolution": 0.1},
    {"id": "F2", "origin": [0.0, 0.0], "shape": [100, 80], "resolution": 0.1}]}}


def controller(tmp_path, layout=LAYOUT):
    c = MultiFloorController.__new__(MultiFloorController)
    c.__dict__.update(root=tmp_path, python=sys.executable, worker=ROOT / "scripts/local/multifloor_worker.py",
                      runs=tmp_path / "runs", lock=threading.RLock(), process=None, log=None, state_path=None,
                      current={"status": "idle"}, layout=layout)
    return c


def test_payload_accepts_only_known_scenes_floors_and_finite_points_inside(tmp_path):
    c = controller(tmp_path)
    good = {"start": {"floor": "F1", "position": [1, 2]}, "goal": {"floor": "F2", "position": [3.5, 4]}}
    assert c.payload(good) == {"scene": "demo", "start": {"floor": "F1", "position": [1.0, 2.0]},
                               "goal": {"floor": "F2", "position": [3.5, 4.0]}, "localization": "sensors", "policy": None}
    assert c.payload({**good, "policy": "moe"})["policy"] == "moe"
    assert c.payload({**good, "localization": "truth"})["localization"] == "truth"
    for bad in ([], {**good, "policy": "../x"}, {**good, "localization": "drift"}, {**good, "scene": "../etc"}, {**good, "scene": 3}, {"start": good["start"]},
                {**good, "goal": {"floor": "F9", "position": [1, 1]}},
                {**good, "goal": {"floor": "F2", "position": [1, float("nan")]}},
                {**good, "goal": {"floor": "F2", "position": [1, True]}},
                {**good, "goal": {"floor": "F2", "position": [1, 2, 3]}},
                {**good, "goal": {"floor": "F2", "position": [11.0, 2]}},
                {**good, "start": {"floor": "F1", "position": [-0.5, 2]}}):
        with pytest.raises(ValueError):
            c.payload(bad)


def test_run_is_refused_for_a_map_only_scene(tmp_path):
    with pytest.raises(ValueError, match="只有地图"):
        controller(tmp_path).start({"start": {"floor": "F1", "position": [1, 2]}, "goal": {"floor": "F2", "position": [3, 4]}})


def test_only_published_files_of_valid_runs_are_served(tmp_path):
    c = controller(tmp_path)
    run = tmp_path / "runs" / ("a" * 32)
    run.mkdir(parents=True)
    (run / "rollout.mp4").write_bytes(b"0123456789")
    (run / "request.json").write_text("{}")
    (run / "worker.log").write_text("secret")
    assert c.file("a" * 32, "rollout.mp4") == run / "rollout.mp4"
    assert c.file("a" * 32, "worker.log") is None and c.file("a" * 32, "request.json") is None
    assert c.file("..", "rollout.mp4") is None and c.file("b" * 32, "rollout.mp4") is None


def test_http_routes(tmp_path):
    c = controller(tmp_path)
    run = tmp_path / "runs" / ("c" * 32)
    run.mkdir(parents=True)
    (run / "rollout.mp4").write_bytes(b"0123456789")
    (run / "summary.json").write_text(json.dumps({"status": "reached", "sim_seconds": 12.0, "floors": ["F1", "F2"]}))
    server = ViewerServer(("127.0.0.1", 0), SessionStore(tmp_path), multifloor=c)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def call(method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        conn.request(method, path, body=body, headers=headers or {})
        r = conn.getresponse()
        out = r.status, dict(r.getheaders()), r.read()
        conn.close()
        return out

    try:
        assert call("GET", "/multifloor.html")[0] == 200 and call("GET", "/multifloor.js")[0] == 200
        assert json.loads(call("GET", "/api/multifloor/layout")[2]) == LAYOUT
        assert json.loads(call("GET", "/api/multifloor/status")[2])["status"] == "idle"
        recs = json.loads(call("GET", "/api/multifloor/recordings")[2])
        assert [r["run_id"] for r in recs] == ["c" * 32] and recs[0]["floors"] == ["F1", "F2"]
        code, headers, body = call("GET", f"/multifloor-data/{'c' * 32}/rollout.mp4", headers={"Range": "bytes=2-5"})
        assert code == 206 and body == b"2345" and headers["Content-Range"] == "bytes 2-5/10"
        assert call("GET", f"/multifloor-data/{'c' * 32}/rollout.mp4")[2] == b"0123456789"
        assert call("GET", f"/multifloor-data/{'c' * 32}/worker.log")[0] == 404
        assert call("GET", f"/multifloor-data/{'c' * 32}/../../x")[0] == 404
        assert call("GET", "/api/multifloor/nope")[0] == 404
        json_headers = {"Content-Type": "application/json"}
        code, _, body = call("POST", "/api/multifloor/run", json.dumps({"start": 1}), json_headers)
        assert code == 400 and "error" in json.loads(body)
        assert call("POST", "/api/multifloor/plan", "{}", {**json_headers, "Origin": "http://evil.example"})[0] == 403
        assert json.loads(call("POST", "/api/multifloor/cancel", "{}", json_headers)[2])["status"] == "idle"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_worker_layout_and_cross_floor_plan_through_the_controller(tmp_path):
    pytest.importorskip("scipy")
    if not (ROOT / "data/go2/multifloor/building/building.json").is_file():
        pytest.skip("run prepare_multifloor_sim.py first")
    c = MultiFloorController(ROOT, sys.executable)
    demo = c.layout["demo"]
    assert [f["id"] for f in demo["floors"]] == ["F1", "F2", "F3"] and demo["floors"][0]["walls"]
    assert demo["policies"]["moe"]["max_riser"] == 0.2 and demo["policies"]["rough"]["max_riser"] == 0.16
    assert demo["policies"]["moe"]["default"]["goal"]["floor"] == "F3"
    assert demo["policies"]["moe"]["refused"] == {"S12": {"up": None, "down": None}, "S23": {"up": None, "down": None}}
    plan = c.plan({"start": demo["meta"]["start"], "goal": demo["meta"]["goal"]})
    assert plan["floors"] == ["F1", "F2", "F3"]
    with pytest.raises(ValueError, match="可行走区域"):
        c.plan({"start": demo["meta"]["start"], "goal": {"floor": "F3", "position": [11.0, 1.0]}})


def test_real_robot_mode_is_forwarded_to_the_go2_service(tmp_path):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    seen = []

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _reply(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            seen.append(("GET", self.path))
            if self.path.endswith("camera.jpg"):
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", "4")
                self.end_headers()
                self.wfile.write(b"\xff\xd8ab")
                return
            self._reply({"ok": True})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            seen.append(("POST", self.path, json.loads(self.rfile.read(n)), self.headers.get("Origin")))
            self._reply({"armed": True})

    up = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    servers = [ViewerServer(("127.0.0.1", 0), SessionStore(tmp_path), go2_real=f"http://127.0.0.1:{up.server_port}"),
               ViewerServer(("127.0.0.1", 0), SessionStore(tmp_path)),
               ViewerServer(("127.0.0.1", 0), SessionStore(tmp_path), go2_real="http://127.0.0.1:9")]
    for s in servers:
        threading.Thread(target=s.serve_forever, daemon=True).start()

    def call(server, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        conn.request(method, path, body=body, headers=headers or {})
        r = conn.getresponse()
        out = r.status, r.read()
        conn.close()
        return out

    json_headers = {"Content-Type": "application/json"}
    try:
        on, off, down = servers
        assert call(on, "GET", "/api/go2real/state")[0] == 200
        assert call(on, "GET", "/api/go2real/state?observer=1")[0] == 200
        assert call(on, "GET", "/api/go2real/state?x=../../etc")[0] == 200       # other queries are dropped
        assert call(on, "POST", "/api/go2real/arm", json.dumps({"confirm": "GO2_ARM"}), json_headers)[0] == 200
        assert call(on, "POST", "/api/go2real/arm", "{}", {**json_headers, "Origin": "http://evil.example"})[0] == 403
        assert call(on, "POST", "/api/go2real/shutdown", "{}", json_headers)[0] == 404
        # the page's navigator.sendBeacon when it is hidden: text/plain; only stop takes that (and an empty body)
        beacon = {"Content-Type": "text/plain;charset=UTF-8"}
        assert call(on, "POST", "/api/go2real/stop", '{"hidden":true}', beacon)[0] == 200
        assert call(on, "POST", "/api/go2real/stop", "", beacon)[0] == 200
        assert call(on, "POST", "/api/go2real/go", '{"hidden":true}', beacon)[0] == 415
        assert call(on, "POST", "/api/go2real/stop", "", {**beacon, "Origin": "http://evil.example"})[0] == 403
        assert call(on, "GET", "/api/go2real/../secret")[0] == 404
        assert seen == [("GET", "/api/go2real/state"), ("GET", "/api/go2real/state?observer=1"),
                        ("GET", "/api/go2real/state"), ("POST", "/api/go2real/arm", {"confirm": "GO2_ARM"}, None),
                        ("POST", "/api/go2real/stop", {"hidden": True}, None), ("POST", "/api/go2real/stop", {}, None)]
        conn = http.client.HTTPConnection("127.0.0.1", on.server_port, timeout=10)
        conn.request("GET", "/api/go2real/camera.jpg?t=123")
        r = conn.getresponse()
        assert r.status == 200 and r.getheader("Content-Type") == "image/jpeg" and r.read() == b"\xff\xd8ab"
        conn.close()
        code, body = call(off, "GET", "/api/multifloor/system")                  # the server's own load (sim mode)
        assert code == 200 and json.loads(body)["memory"]["total_mb"] > 0
        code, body = call(off, "GET", "/api/go2real/state")
        assert code == 404 and "--go2-real" in json.loads(body)["error"]
        code, body = call(down, "GET", "/api/go2real/state")
        assert code == 502 and "无响应" in json.loads(body)["error"]
    finally:
        for s in servers + [up]:
            s.shutdown()
            s.server_close()
