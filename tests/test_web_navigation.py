import http.client, json, threading
from pathlib import Path
import pytest
from supernav.web.server import ViewerServer
from supernav.web.store import SessionStore
from supernav.web.navigation import NavigationController


def test_goal_bounds_types_and_nonfinite(tmp_path):
    (tmp_path / "layout.json").write_text(json.dumps({"bounds": [[-2, -3], [4, 5]]}))
    controller = NavigationController(tmp_path, "unused")
    assert controller.goal({"goal": [0, 1]}) == [0, 1]
    for goal in [
        [True, 1],
        [0, float("nan")],
        [float("inf"), 0],
        [100, 0],
        ["0", 1],
        [],
        [0, 0, 0],
    ]:
        with pytest.raises(ValueError):
            controller.goal({"goal": goal})


def test_http_navigation_opt_in_origin_and_validation(tmp_path):
    class Control:
        layout = {"scene": "test"}

        def plan(self, payload):
            if payload.get("goal") != [1, 2]:
                raise ValueError("不可达")
            return {"goal": [1, 0, 2]}

        def start(self, payload):
            raise FileExistsError("running")

        def status(self):
            return {"status": "idle"}

        def close(self):
            pass

    server = ViewerServer(("127.0.0.1", 0), SessionStore(tmp_path), Control())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_port

    def post(body, headers=None, path="/api/navigation/plan"):
        client = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        client.request(
            "POST",
            path,
            json.dumps(body),
            headers or {"Content-Type": "application/json"},
        )
        response = client.getresponse()
        data = json.loads(response.read())
        client.close()
        return response.status, data

    try:
        assert post({"goal": [1, 2]})[0] == 200
        assert post({"goal": [3, 4]})[0] == 400
        assert (
            post(
                {"goal": [1, 2]},
                {
                    "Content-Type": "application/json",
                    "Origin": "https://unrelated.example",
                },
            )[0]
            == 403
        )
        assert post({"goal": [1, 2]}, {"Content-Type": "text/plain"})[0] == 415
        assert post({"goal": [1, 2]}, path="/api/navigation/run")[0] == 409
        assert post([], path="/api/navigation/run")[0] == 400
        server.navigation = None
        assert post({"goal": [1, 2]})[0] == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_recording_timestamps_accept_live_unix_seconds():
    from supernav.web.store import timestamp

    assert timestamp(1793263920.25) == 1793263920.25
    assert timestamp(float("nan")) == 0
    assert timestamp("2026-10-29T08:52:00+00:00") == 1793263920
