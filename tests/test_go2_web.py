"""HTTP media seeking and asset boundary for the robot recording."""

import http.client
import threading
from supernav.web.server import ViewerServer
from supernav.web.store import SessionStore


def test_recording_ranges_and_allowlist(tmp_path, monkeypatch):
    monkeypatch.setattr("supernav.web.server.GO2_RECORDING", tmp_path)
    (tmp_path / "rollout.mp4").write_bytes(b"0123456789")
    (tmp_path / "private.txt").write_text("not public")
    server = ViewerServer(("127.0.0.1", 0), SessionStore(tmp_path))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def get(path, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        conn.request("GET", path, headers=headers or {})
        response = conn.getresponse()
        result = response.status, dict(response.getheaders()), response.read()
        conn.close()
        return result

    try:
        code, headers, body = get("/go2-data/rollout.mp4", {"Range": "bytes=3-6"})
        assert code == 206 and body == b"3456"
        assert headers["Content-Range"] == "bytes 3-6/10"
        assert get("/go2-data/rollout.mp4", {"Range": "bytes=8-"})[2] == b"89"
        assert get("/go2-data/rollout.mp4", {"Range": "bytes=10-"})[0] == 416
        assert get("/go2-data/rollout.mp4", {"Range": "bytes=7-2"})[0] == 416
        assert get("/go2-data/rollout.mp4")[2] == b"0123456789"
        assert get("/go2-data/private.txt")[0] == 404
        assert get("/go2-data/../private.txt")[0] == 404
        assert get("/go2.html")[0] == 200
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
