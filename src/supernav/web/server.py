"""Local HTTP/SSE viewer with optional fixed-scene navigation control."""

from __future__ import annotations
from supernav.local_runtime import environment_python

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs, urlsplit

from supernav.web.store import SessionStore

STATIC = Path(__file__).with_name("static")
GO2_RECORDING = Path(__file__).resolve().parents[3] / "data/go2/latest"
G1_RECORDING = Path(__file__).resolve().parents[3] / "data/g1/latest"


class ViewerServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self, address, store, navigation=None, registry=None, go2=None, g1=None,
        multifloor=None, go2_real=None,
    ):
        self.multifloor = multifloor
        self.go2_real = go2_real
        self.store = store
        self.navigation = navigation
        self.registry = registry
        self.go2 = go2
        self.g1 = g1
        self.control_lock = threading.RLock()
        self.stopping = threading.Event()
        super().__init__(address, ViewerHandler)

    def server_close(self):
        self.stopping.set()
        if self.multifloor:
            self.multifloor.close()
        if self.go2:
            self.go2.close()
        if self.g1:
            self.g1.close()
        if self.registry:
            self.registry.close()
        if self.navigation:
            self.navigation.close()
        super().server_close()


class ViewerHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, body, mime="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value, code=200):
        self._send(
            code, json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
        )

    def do_POST(self):
        try:
            url = urlsplit(self.path)
            if url.path.startswith("/api/go2real/"):
                return self._go2_real(url, post=True)
            robot = url.path.startswith(("/api/go2/", "/api/g1/", "/api/multifloor/"))
            if url.path not in {
                f"/api/{kind}/{action}"
                for kind in ("navigation", "go2", "g1", "multifloor")
                for action in ("plan", "run", "cancel")
            }:
                return self._json({"error": "Not found"}, 404)
            controller = (
                (
                    self.server.multifloor
                    if url.path.startswith("/api/multifloor/")
                    else self.server.g1
                    if url.path.startswith("/api/g1/")
                    else self.server.go2
                )
                if robot
                else self._navigation(url)
            )
            if not controller:
                return self._json({"error": "当前服务未启用交互导航"}, 404)
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                return self._json({"error": "Cross-origin control is not allowed"}, 403)
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                return self._json({"error": "Expected application/json"}, 415)
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                return self._json({"error": "Invalid request size"}, 400)
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Expected JSON object")
            if url.path.endswith("/plan"):
                return self._json(controller.plan(payload))
            if url.path.endswith("/run"):
                with self.server.control_lock:
                    others = [
                        self.server.navigation,
                        self.server.go2,
                        self.server.g1,
                        self.server.multifloor,
                    ]
                    if self.server.registry:
                        others += list(self.server.registry.controllers.values())
                    if any(
                        c is not None
                        and c is not controller
                        and getattr(c, "process", None)
                        and c.process.poll() is None
                        for c in others
                    ):
                        raise FileExistsError("另一仿真正在运行，请先停止或等待完成")
                    result = (
                        self.server.registry.start(controller, payload)
                        if self.server.registry and not robot
                        else controller.start(payload)
                    )
                return self._json(result, 202)
            return self._json(controller.cancel())
        except FileExistsError as exc:
            return self._json({"error": str(exc)}, 409)
        except (ValueError, TypeError) as exc:
            return self._json({"error": str(exc)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            return self._json({"error": "导航服务执行失败，请检查运行日志"}, 500)

    def do_GET(self):
        try:
            self._get()
        except ValueError as exc:
            self._json({"error": str(exc)}, 400)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def _navigation(self, url):
        scene = parse_qs(url.query).get("scene", [None])[0]
        if self.server.registry:
            return self.server.registry.get(scene)
        if scene:
            raise ValueError("未启用场景注册")
        return self.server.navigation

    def _multifloor(self, url):
        controller = self.server.multifloor
        if not controller:
            return self._json({"error": "多楼层资产尚未准备完成"}, 404)
        if url.path == "/api/multifloor/layout":
            return self._json(controller.layout)
        if url.path == "/api/multifloor/status":
            return self._json(controller.status())
        if url.path == "/api/multifloor/recordings":
            return self._json(controller.recordings())
        parts = url.path.removeprefix("/multifloor-data/").split("/")
        path = controller.file(*parts) if len(parts) == 2 else None
        if not url.path.startswith("/multifloor-data/") or path is None:
            return self._json({"error": "Not found"}, 404)
        size = path.stat().st_size
        start, end, code = 0, size - 1, 200
        requested = self.headers.get("Range")
        if requested:
            import re

            match = re.fullmatch(r"bytes=(\d+)-(\d*)", requested)
            if not match or int(match[1]) >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start = int(match[1])
            end = min(int(match[2]) if match[2] else size - 1, size - 1)
            if end < start:
                return self._json({"error": "Invalid range"}, 416)
            code = 206
        self.send_response(code)
        self.send_header(
            "Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        )
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-store")
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with path.open("rb") as handle:
            handle.seek(start)
            remaining = end - start + 1
            while remaining:
                chunk = handle.read(min(1 << 16, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def _go2_real(self, url, post=False):
        """the real-Go2 mode of multifloor.html: forwarded to go2_multifloor_service.py (--go2-real)"""
        from supernav.web.multifloor import proxy_go2_real

        body = None
        if post:
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                return self._json({"error": "Cross-origin control is not allowed"}, 403)
            # stop may come from navigator.sendBeacon (the page hidden or closed): text/plain, maybe empty. It only
            # ever stops, so it is accepted as such and forwarded as plain JSON: {"hidden": true} or {}.
            stop = url.path == "/api/go2real/stop"
            if not stop and self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                return self._json({"error": "Expected application/json"}, 415)
            length = int(self.headers.get("Content-Length", "0"))
            if not (0 if stop else 1) <= length <= 4096:
                return self._json({"error": "Invalid request size"}, 400)
            body = self.rfile.read(length)
            if stop:
                try:
                    hidden = json.loads(body).get("hidden") is True
                except (ValueError, AttributeError):
                    hidden = False
                body = b'{"hidden": true}' if hidden else b"{}"
        code, data, kind = proxy_go2_real(self.server.go2_real, "POST" if post else "GET", url.path, url.query, body)
        return self._send(code, data, kind)

    def _get(self):
        url = urlsplit(self.path)
        if url.path.startswith("/api/go2real/"):
            return self._go2_real(url)
        if url.path == "/api/multifloor/system":
            from supernav.web.multifloor import server_load

            return self._json(server_load())
        if url.path.startswith(("/api/multifloor/", "/multifloor-data/")):
            return self._multifloor(url)
        if url.path in {
            f"/api/{robot}/{action}"
            for robot in ("go2", "g1")
            for action in ("layout", "status", "recordings")
        }:
            controller = (
                self.server.g1 if url.path.startswith("/api/g1/") else self.server.go2
            )
            if not controller:
                return self._json({"error": "机器人资产尚未准备完成"}, 404)
            if url.path.endswith("/recordings"):
                return self._json(controller.recordings())
            return self._json(
                controller.layout
                if url.path.endswith("/layout")
                else controller.status()
            )
        if url.path.startswith(("/go2-data/", "/g1-data/")):
            is_g1 = url.path.startswith("/g1-data/")
            name = url.path.removeprefix("/g1-data/" if is_g1 else "/go2-data/")
            directory = G1_RECORDING if is_g1 else GO2_RECORDING
            if "/" in name:
                import re

                run_id, name = name.split("/", 1)
                if not re.fullmatch(r"[a-f0-9]{32}", run_id):
                    return self._json({"error": "Not found"}, 404)
                directory = directory.parent / "runs" / run_id
            if name not in {
                "rollout.mp4",
                "preview.jpg",
                "summary.json",
                "trajectory.json",
                "composition.json",
                "camera.json",
                "live.jpg",
                "live.json",
            }:
                return self._json({"error": "Not found"}, 404)
            path = directory / name
            if not path.is_file():
                return self._json({"error": "Robot recording unavailable"}, 404)
            if name in {"live.jpg", "live.json"}:
                return self._send(200, path.read_bytes(), mimetypes.guess_type(name)[0])
            size = path.stat().st_size
            start, end, code = 0, size - 1, 200
            requested = self.headers.get("Range")
            if requested:
                import re

                match = re.fullmatch(r"bytes=(\d+)-(\d*)", requested)
                if not match or int(match[1]) >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                start = int(match[1])
                end = min(int(match[2]) if match[2] else size - 1, size - 1)
                if end < start:
                    return self._json({"error": "Invalid range"}, 416)
                code = 206
            self.send_response(code)
            self.send_header(
                "Content-Type",
                mimetypes.guess_type(name)[0] or "application/octet-stream",
            )
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with path.open("rb") as stream:
                stream.seek(start)
                remaining = end - start + 1
                while remaining:
                    chunk = stream.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            return
        if url.path == "/api/navigation/layout":
            controller = self._navigation(url)
            if not controller:
                return self._json({"enabled": False})
            return self._json({"enabled": True, **controller.layout})
        if url.path == "/api/navigation/status":
            controller = self._navigation(url)
            return self._json(
                controller.status() if controller else {"status": "disabled"}
            )
        if url.path == "/api/health":
            return self._json({"ok": True, "service": "supernav-web"})
        if url.path == "/api/sessions":
            rows = self.server.store.sessions()
            if parse_qs(url.query).get("scene"):
                controller = self._navigation(url)
                rows = [
                    row for row in rows if row.get("scene") == controller.scene_path
                ]
            return self._json({"sessions": rows})
        parts = url.path.strip("/").split("/")
        if len(parts) in (3, 4) and parts[:2] == ["api", "sessions"]:
            key = parts[2]
            snapshot = self.server.store.snapshot(key)
            if snapshot is None:
                return self._json({"error": "Session not found"}, 404)
            if len(parts) == 3:
                return self._json(snapshot)
            if parts[3] == "events":
                return self._events(key)
            if parts[3] == "trace":
                return self._json(self.server.store.trace(key))
            if parts[3] == "frame":
                query = parse_qs(url.query)
                try:
                    index = int(query.get("index", ["0"])[0])
                except ValueError:
                    return self._json({"error": "Invalid frame index"}, 400)
                path = self.server.store.frame(
                    key,
                    index,
                    kind=query.get("kind", ["rgb"])[0],
                    view=query.get("view", [""])[0],
                )
                if path:
                    try:
                        return self._send(
                            200,
                            path.read_bytes(),
                            mimetypes.guess_type(path)[0] or "image/jpeg",
                        )
                    except OSError:
                        pass
                return self._json({"error": "Frame unavailable"}, 404)
        asset = "index.html" if url.path == "/" else url.path.removeprefix("/")
        # Explicit allowlist: never expose run configs, raw credentials or arbitrary files.
        allowed = {
            "index.html",
            "app.css",
            "app.js",
            "favicon.svg",
            "navigation.js",
            "go2.html",
            "g1.html",
            "go2.js",
            "go2.css",
            "multifloor.html",
            "multifloor.js",
            "multifloor.css",
            "fonts/space-grotesk.ttf",
            "fonts/ibm-plex-mono.ttf",
        }
        if asset in allowed and (STATIC / asset).is_file():
            return self._send(
                200,
                (STATIC / asset).read_bytes(),
                mimetypes.guess_type(asset)[0] or "application/octet-stream",
            )
        return self._json({"error": "Not found"}, 404)

    def _events(self, key):
        self.connection.settimeout(15)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        previous = None
        heartbeat = 0
        while not self.server.stopping.is_set():
            snapshot = self.server.store.snapshot(key)
            if snapshot is None:
                self.wfile.write(b"event: unavailable\ndata: {}\n\n")
                self.wfile.flush()
                break
            # Full snapshots make reconnect/resume idempotent, including stale producers.
            # Run metadata can arrive after the producer's final revision.
            data = json.dumps(snapshot, ensure_ascii=False, allow_nan=False)
            if data != previous:
                self.wfile.write(
                    f"id: {snapshot.get('revision', 0)}\nevent: snapshot\ndata: {data}\n\n".encode()
                )
                self.wfile.flush()
                previous = data
                heartbeat = time.monotonic()
            elif time.monotonic() - heartbeat >= 5:
                self.wfile.write(b": heartbeat\n\n")
                self.wfile.flush()
                heartbeat = time.monotonic()
            self.server.stopping.wait(0.2)


def main():
    parser = argparse.ArgumentParser(
        description="Watch SuperNav; optionally enable fixed-scene navigation."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--live-dir",
        type=Path,
        default=Path(os.environ.get("SUPERNAV_LIVE_DIR", "data/nav_artifacts/live")),
    )
    parser.add_argument(
        "--visuals-root",
        action="append",
        type=Path,
        default=[],
        help="Existing trajectory sidecars and RGB; repeat for multiple roots.",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("data/runs"),
        help="Run metadata and emitted agent trace (default: data/runs).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Add an explicitly labelled procedural demonstration.",
    )
    parser.add_argument(
        "--navigation-assets",
        type=Path,
        help="Opt-in prepared fixed scene with layout.json",
    )
    parser.add_argument(
        "--navigation-python",
        default=os.environ.get(
            "SUPERNAV_HABITAT_PYTHON", environment_python("habitat-gs")
        ),
    )
    parser.add_argument(
        "--go2-real",
        default=os.environ.get("SUPERNAV_GO2_REAL", ""),
        help="URL of go2_multifloor_service.py (e.g. http://192.168.123.18:8792): "
        "the real-robot mode of multifloor.html",
    )
    args = parser.parse_args()
    store = SessionStore(
        args.live_dir,
        visuals_roots=args.visuals_root,
        runs_root=args.runs_root,
        demo=args.demo,
    )
    navigation = None
    if args.navigation_assets:
        from supernav.web.navigation import NavigationController

        navigation = NavigationController(
            args.navigation_assets, args.navigation_python
        )
    from supernav.web.navigation_registry import NavigationRegistry

    registry = NavigationRegistry(
        Path(__file__).resolve().parents[3] / "data/scanner/registry",
        args.navigation_python,
        navigation,
    )
    go2 = None
    if (Path(__file__).resolve().parents[3] / "data/go2/map.npz").is_file():
        from supernav.web.go2 import Go2Controller

        go2 = Go2Controller()
    g1 = None
    if (Path(__file__).resolve().parents[3] / "data/g1/full.mjb").is_file():
        from supernav.web.go2 import Go2Controller

        g1 = Go2Controller("g1")
    multifloor = None
    root = Path(__file__).resolve().parents[3]
    if (root / "data/go2/multifloor/building/building.json").is_file():
        from supernav.web.multifloor import MultiFloorController

        multifloor = MultiFloorController()
    server = ViewerServer(
        (args.host, args.port), store, navigation, registry, go2, g1, multifloor,
        args.go2_real or None,
    )
    print(f"SuperNav Live → http://{args.host}:{server.server_port}", flush=True)
    print(f"Watching {args.live_dir.resolve()}", flush=True)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
