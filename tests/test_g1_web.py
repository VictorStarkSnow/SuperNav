"""Robot routes and recordings stay isolated; simulators share a launch lock."""

import http.client, json, threading
from types import SimpleNamespace
from supernav.web.server import ViewerServer
from supernav.web.store import SessionStore


def test_robot_dispatch_mutual_exclusion_and_recording_roots(tmp_path, monkeypatch):
    class Controller:
        def __init__(self, name):
            self.name = name
            self.layout = {"robot": name}
            self.process = None

        def start(self, payload):
            self.process = SimpleNamespace(poll=lambda: None)
            return {"robot": self.name}

        def cancel(self):
            self.process = None
            return {"status": "cancelled"}

        def status(self):
            return {"robot": self.name}

        def recordings(self):
            return []

        def close(self):
            self.cancel()

    for name in ("go2", "g1"):
        folder = tmp_path / name / "latest"
        folder.mkdir(parents=True)
        (folder / "rollout.mp4").write_bytes(name.encode())
        monkeypatch.setattr(
            "supernav.web.server." + name.upper() + "_RECORDING", folder
        )
    server = ViewerServer(
        ("127.0.0.1", 0),
        SessionStore(tmp_path),
        go2=Controller("go2"),
        g1=Controller("g1"),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def call(path, payload=None):
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port)
        conn.request(
            "POST" if payload is not None else "GET",
            path,
            json.dumps(payload) if payload is not None else None,
            {"Content-Type": "application/json"},
        )
        r = conn.getresponse()
        result = r.status, r.read()
        conn.close()
        return result

    try:
        assert json.loads(call("/api/g1/layout")[1])["robot"] == "g1"
        assert json.loads(call("/api/g1/run", {"goal": [0, 1]})[1])["robot"] == "g1"
        assert call("/api/go2/run", {"goal": [0, 1]})[0] == 409
        assert call("/api/g1/cancel", {})[0] == 200
        assert call("/api/go2/run", {"goal": [0, 1]})[0] == 202
        assert call("/api/g1/run", {"goal": [0, 1]})[0] == 409
        assert call("/g1-data/rollout.mp4")[1] == b"g1"
        assert call("/go2-data/rollout.mp4")[1] == b"go2"
        assert call("/g1-data/../../go2/latest/rollout.mp4")[0] == 404
        assert call("/g1.html")[0] == 200
        run = tmp_path / "g1" / "runs" / ("a" * 32)
        run.mkdir(parents=True)
        (run / "live.jpg").write_bytes(b"jpeg-frame")
        (run / "live.json").write_text(json.dumps({"sequence": 7, "sim_time": 0.7}))
        assert call("/g1-data/" + ("a" * 32) + "/live.jpg") == (200, b"jpeg-frame")
        assert (
            json.loads(call("/g1-data/" + ("a" * 32) + "/live.json")[1])["sequence"]
            == 7
        )
        assert call("/g1-data/" + ("a" * 32) + "/live-input.npz")[0] == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
