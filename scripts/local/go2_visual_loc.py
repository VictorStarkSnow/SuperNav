"""Go2 visual localizer, on board: front camera picture -> body pose in the site map, the R1's way.

    raw JPEG ──decode, undistort, centre 4:3 (go2_camera)──► 384x288 ──XFeat (onnxruntime)──► keypoints
    with a belief (x, y, heading):  the 3 visual-map pictures taken nearest to it (r1_loc_lite.localize_lite:
                                    mutual nearest neighbours, then guided re-matching, PnP RANSAC: go2_pnp)
    without one (or to check one):  vote_views over a radius (every picture there scored by its matches with
                                    a sample of the keypoints), then the same solve from the best voted pictures
    -> camera pose -> body pose (go2_camera: the camera's place on the body)

How the navigator uses it (go2_multifloor_real.Navigator): the lidar stays the pose; the camera settles which of
several lidar candidates is right when the lidar search is ambiguous (`check(candidates)`), and later checks every
few seconds that the lidar pose still agrees with what the camera sees. It never steers the robot by itself.

Needs numpy, OpenCV (the system's 4.2 on the dock is enough) and onnxruntime. Python 3.8.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from go2_camera import Go2Camera

ROOT = Path(__file__).resolve().parents[2]


def angle_diff(a, b):
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


class VisualLocalizer:
    """`db_dir`: <site>/visual (db.npz + db.json); `net`: a callable rgb -> (keypoints, descriptors), e.g.
    r1_xfeat.XFeatNet.from_file(model) (None: built from `model`)"""

    def __init__(self, db_dir, camera=None, net=None, model=None, threads=4, keypoints=1024,
                 min_inliers=25, iters=500, log=print, device="auto", pnp="go2", pnp_opts=None, post="gpu",
                 match="gpu"):
        """device: where XFeat runs (go2_xfeat_torch.load_xfeat): "auto" = CUDA when there is one, else the ONNX
        model on the CPU; "onnx" = always the CPU (the old path).
        pnp: "go2" = go2_pnp (P3P LO-RANSAC, adaptive; pnp_opts: its options), "r1" = r1_loc_lite.pnp (OpenCV EPnP
        RANSAC, always `iters` samples), both after GPU or CPU matching.
        post / match: with XFeat on CUDA, where the keypoint selection (and undistortion) and the matching run.
        Default "gpu" for both. Measured on the Orin NX 2026-11-27 (go2_visual_bench, 10 pictures, go2_pnp): those two
        steps alone are slower on its GPU (post 28 vs 14 ms, match 36 vs 25 ms), but the "hybrid" ("cpu" for both)
        is not faster in total (126 vs 123 ms): the network step then also downloads the full output maps (15.5 vs
        10.7 ms) and ~20 ms more go outside the timed stages. Same poses either way; the hybrid uses ~12 MB of GPU
        memory instead of ~340 MB."""
        from r1_loc_lite import LiteDatabase      # OpenCV: only where pictures are matched

        db_dir = Path(db_dir)
        self.db = LiteDatabase(db_dir)
        meta = json.loads((db_dir / "db.json").read_text()) if (db_dir / "db.json").is_file() else {}
        self.camera = camera or (Go2Camera(**{k: (tuple(v) if k in ("raw_size", "size") else v)
                                              for k, v in meta["camera"].items() if k in Go2Camera.__dataclass_fields__})
                                 if "camera" in meta else Go2Camera())
        if net is None:
            from go2_xfeat_torch import load_xfeat

            net = load_xfeat(n=keypoints, device=device, threads=threads, log=log, post=post,
                             onnx=model or ROOT / "data/go2/models/xfeat_384x288.onnx")
        self.net = net
        self.K = np.asarray(self.db.K, float)
        self.size = tuple(int(v) for v in self.db.size)
        # 25, not 40 (2026-11-30, office, real frames against the merged 3DGS map): right answers had 33-44 inliers
        # (tracking checks often 22-39 and so all refused); from 544 wrong view priors x 3 frames no wrong answer
        # came out at all. Answers still have to agree with the lidar and with the IMU's attitude.
        self.min_inliers = min_inliers
        self.iters = iters
        self.pnp, self.pnp_opts = pnp, dict(pnp_opts or {})
        self.log = log
        if self.size != tuple(self.camera.size):
            raise ValueError(f"视觉地图的图像尺寸 {self.size} 和相机配置 {self.camera.size} 不一致")
        # XFeat on CUDA: undistortion and matching go there too (go2_visual_gpu); PnP stays on the CPU
        self.gpu = None
        if getattr(self.net, "name", "") == "torch-cuda":
            if hasattr(self.net, "set_camera"):
                self.net.set_camera(self.camera)
            if match == "gpu":
                from go2_visual_gpu import GpuViews

                self.gpu = GpuViews(self.db, getattr(self.net, "device", "cuda"))

    # --------------------------------------------------------------------------------------------- pictures
    def features(self, raw_bgr):
        """raw camera picture (BGR) -> keypoints, descriptors in the virtual camera"""
        import cv2

        if getattr(self.net, "takes_raw", False):           # undistorted on the GPU
            return self.net.raw(raw_bgr)
        rgb = cv2.cvtColor(self.camera.virtual(raw_bgr), cv2.COLOR_BGR2RGB)
        return self.net(rgb)

    @staticmethod
    def decode(jpeg):
        import cv2

        return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)

    # --------------------------------------------------------------------------------------------- solving
    def camera_pitch(self, attitude):
        """the camera's pitch (rad, + up) for the body's IMU (roll, pitch) (Unitree / ROS: + pitch = nose down,
        checked against the accelerometer on the robot 2026-11-27)"""
        return self.camera.pitch - (attitude[1] if attitude is not None else 0.0)

    def _answer(self, res, t0, attitude=None, tolerance=math.radians(8.0)):
        out = {"ok": False, "inliers": int(res.get("inliers", 0)), "matches": int(res.get("matches", 0)),
               "views": res.get("views", []), "ms": round((time.perf_counter() - t0) * 1000, 1)}
        if res.get("ok") and res["inliers"] >= self.min_inliers:
            R = np.asarray(res["R"], float)
            x, y, yaw = self.camera.body_from_camera(R, res["eye"])
            _, pitch = Go2Camera.heading(R)
            out.update(ok=True, x=x, y=y, yaw=yaw, z=float(res["eye"][2]), pitch=pitch)
            if attitude is not None:
                # gravity: the IMU knows which way is down; a pose that tilts the camera otherwise is a wrong solve
                roll_b, pitch_b = attitude
                pitch_err = abs(pitch - self.camera_pitch(attitude))
                right_z = float(np.clip(R[0, 2], -1, 1))            # camera x axis (right) in the world, its z
                roll_err = abs(math.asin(right_z) - math.asin(max(-1.0, min(1.0, -math.cos(pitch_b) * math.sin(roll_b)))))
                out.update(pitch_err_deg=math.degrees(pitch_err), roll_err_deg=math.degrees(roll_err))
                if pitch_err > tolerance or roll_err > tolerance:
                    out.update(ok=False, why=f"相机姿态与 IMU 不符（俯仰差 {math.degrees(pitch_err):.0f}°，"
                                             f"横滚差 {math.degrees(roll_err):.0f}°）")
        return out

    def near(self, feats, body, attitude=None):
        """camera pose near a believed body pose (x, y, yaw) -> answer dict (ok, x, y, yaw, inliers, ...).
        attitude: the body's IMU (roll, pitch) when the picture was taken: sets the camera's pitch in the prior
        and refuses an answer whose camera tilt disagrees with it by more than 8 degrees."""
        t0 = time.perf_counter()
        kq, dq = feats
        cx, cy, cyaw = self.camera.camera_from_body(*body)
        prior = (cx, cy, cyaw, self.camera_pitch(attitude))
        return self._answer(self.solve(kq, dq, prior, k=3), t0, attitude)

    def solve(self, kq, dq, prior, **kw):
        """localize_lite (matching on the GPU when there is one) with this localizer's PnP -> its answer dict"""
        from go2_pnp import localize_lite

        kw.update(iters=self.iters, pnp=self.pnp, pnp_opts=self.pnp_opts)
        if self.gpu is not None:
            return self.gpu.localize(kq, dq, self.K, self.size, prior, **kw)
        return localize_lite(kq, dq, self.K, self.size, self.db, prior, **kw)

    def around(self, feats, xy, radius):
        """no heading known: vote the pictures within `radius` of xy, solve from the best ones"""
        from r1_loc_lite import vote_views

        t0 = time.perf_counter()
        kq, dq = feats
        if self.gpu is not None:
            views = self.gpu.vote_views(np.asarray(dq, np.float32), xy, radius, top=3)
        else:
            views = vote_views(np.asarray(dq, np.float32), self.db, xy, radius, top=3)
        if not len(views):
            return {"ok": False, "inliers": 0, "matches": 0, "views": [], "ms": 0.0}
        j = int(views[0])
        prior = (self.db.eye[j, 0], self.db.eye[j, 1], self.db.yaw[j], self.camera.pitch)
        return self._answer(self.solve(kq, dq, prior, views=views), t0)

    def check(self, feats, candidates, agree_m=0.75, agree_deg=20.0, attitude=None):
        """Which of the lidar's candidate body poses [(x, y, yaw), ...] does the camera confirm? Each is tried as
        the belief; a candidate is confirmed when the camera's own answer from it lands within agree_m / agree_deg
        of it. -> {"best": index or None, "results": [answer + agree for each], "margin": inliers best / second}"""
        results = []
        for c in candidates:
            a = self.near(feats, c, attitude)
            a["agree"] = bool(a["ok"] and math.hypot(a["x"] - c[0], a["y"] - c[1]) <= agree_m
                              and math.degrees(angle_diff(a["yaw"], c[2])) <= agree_deg)
            results.append(a)
        good = sorted([i for i, a in enumerate(results) if a["agree"]], key=lambda i: -results[i]["inliers"])
        best, margin = None, None
        if good:
            first = results[good[0]]["inliers"]
            second = results[good[1]]["inliers"] if len(good) > 1 else 0
            margin = first / max(second, 1)
            if margin >= 1.5:
                best = good[0]
        return {"best": best, "results": results, "margin": margin}


# ============================================================================================== off the control loop
def _answer_request(loc, req):
    """one request -> plain-data reply (runs in the worker)"""
    t0 = time.perf_counter()
    raw = getattr(loc, "decode", VisualLocalizer.decode)(req["jpeg"])
    if raw is None:
        return {"id": req["id"], "kind": req["kind"], "error": "相机画面无法解码"}
    feats = loc.features(raw)
    attitude = tuple(req["attitude"]) if req.get("attitude") is not None else None
    if req["kind"] == "check":
        out = loc.check(feats, req["poses"], req.get("agree_m", 2.0), req.get("agree_deg", 25.0), attitude=attitude)
    else:
        out = loc.near(feats, req["poses"][0], attitude=attitude)
    clean = lambda v: float(v) if isinstance(v, (np.floating, float)) else v
    if "results" in out:
        out["results"] = [{k: clean(v) for k, v in r.items()} for r in out["results"]]
    out = {k: clean(v) for k, v in out.items()}
    out.update(id=req["id"], kind=req["kind"], total_ms=round((time.perf_counter() - t0) * 1000, 1),
               features=len(feats[0]))
    return out


def _serve(db_dir, threads, requests, replies, device="auto", pnp="go2", post="gpu", match="gpu"):
    """the worker process: owns the visual map and the network, answers one request at a time"""
    try:
        loc = VisualLocalizer(db_dir, threads=threads, log=lambda *a: None, device=device, pnp=pnp, post=post,
                              match=match)
        replies.put({"id": 0, "kind": "ready", "net": getattr(loc.net, "name", "")})
    except Exception as exc:                      # report and quit: the navigator carries on with the lidar alone
        replies.put({"id": 0, "kind": "ready", "error": repr(exc)})
        return
    while True:
        req = requests.get()
        if req is None:
            return
        try:
            replies.put(_answer_request(loc, req))
        except Exception as exc:
            replies.put({"id": req["id"], "kind": req["kind"], "error": repr(exc)})


class VisualAssist:
    """The camera's part in navigation, never in the control loop's way: requests go to a worker process (the
    R1's layout: the map and the network live there), replies are picked up by poll() on a later step.

    frame()  -> the newest front-camera JPEG or None (go2_multifloor_service.CameraFeed.frame)
    ask("check", [(x, y, yaw), ...], meta)   which of these body poses does the camera confirm (lidar rivals)
    ask("near",  [(x, y, yaw)], meta)        the camera's own pose near this one (the running check)
    poll()   -> the reply to the last request (with its meta), once, or None
    One request at a time; ask() returns False while one is out. The front camera is only fetched while someone
    wants pictures (CameraFeed: within 3 s of a frame() call), so the navigator calls warm() on the steps before it
    asks; and a request asked with wait_s > 0 when no fresh picture is there yet is held (busy) and sent by a
    later poll() as soon as one arrives, or dropped after wait_s.
    localizer=...: answer in this process instead (tests, replay)."""

    def __init__(self, db_dir=None, frame=None, localizer=None, threads=2, clock=time.monotonic, timeout_s=20.0,
                 device="auto", pnp="go2", post="gpu", match="gpu"):
        self.frame, self.clock, self.timeout_s = frame, clock, timeout_s
        self.localizer = localizer
        self.next_id, self.pending, self.asked_at, self.meta = 1, None, None, None
        self.inline = []
        self.error, self.ready, self.net_name = "", localizer is not None, ""
        self.last = None
        self.deferred = None               # (request without picture, give-up time)
        self.held = None                   # (jpeg, time): a picture kept for a question asked later (hold())
        self.proc = None
        if localizer is None:
            import multiprocessing as mp

            ctx = mp.get_context("spawn")              # the service has DDS threads: never fork it
            self.requests, self.replies = ctx.Queue(), ctx.Queue()
            self.proc = ctx.Process(target=_serve, args=(str(db_dir), threads, self.requests, self.replies, device, pnp,
                                                         post, match),
                                    daemon=True, name="go2-visual")
            self.proc.start()

    @property
    def busy(self):
        return self.pending is not None or self.deferred is not None

    def warm(self):
        """keep the camera feed grabbing (a request is coming soon)"""
        if self.frame is not None:
            self.frame()

    def hold(self):
        """keep the picture of now for a question asked after something long (the lidar's start search can hold
        the interpreter for seconds, and the camera thread with it). True if there was a fresh one."""
        jpeg = self.frame() if self.frame is not None else None
        if jpeg:
            self.held = (bytes(jpeg), self.clock())
        return bool(jpeg)

    def ask(self, kind, poses, meta=None, wait_s=0.0, held_s=0.0, **options):
        """held_s > 0: a picture kept by hold() at most this old may be used when there is no fresh one"""
        if self.busy or (self.proc is not None and not self.ready) or self.error.startswith("启动失败"):
            return False
        req = dict(kind=kind, poses=[tuple(float(v) for v in p) for p in poses], **options)
        if self._send(req, meta):
            return True
        if held_s > 0 and self.held is not None and self.clock() - self.held[1] <= held_s:
            self._send(req, meta, self.held[0])
            return True
        if wait_s > 0:
            self.deferred = (req, meta, self.clock() + wait_s)
            return True
        return False

    def _send(self, req, meta, jpeg=None):
        jpeg = jpeg or (self.frame() if self.frame is not None else None)
        if not jpeg:
            return False
        req = dict(req, id=self.next_id, jpeg=bytes(jpeg))
        self.next_id += 1
        self.pending, self.asked_at, self.meta = req["id"], self.clock(), meta
        if self.localizer is not None:
            self.inline.append(_answer_request(self.localizer, req))
        else:
            self.requests.put(req)
        return True

    def _receive(self):
        if self.localizer is not None:
            return self.inline.pop(0) if self.inline else None
        import queue

        try:
            return self.replies.get_nowait()
        except queue.Empty:
            return None

    def poll(self):
        if self.deferred is not None:
            req, meta, until = self.deferred
            if self._send(req, meta):
                self.deferred = None
            elif self.clock() > until:
                self.deferred = None
                self.error = "等不到新的相机画面"
                return {"kind": req["kind"], "meta": meta, "ok": False, "best": None, "results": [],
                        "error": self.error}
        while True:
            rep = self._receive()
            if rep is None:
                break
            if rep["kind"] == "ready":
                self.ready, self.net_name = True, rep.get("net", "")
                if rep.get("error"):
                    self.error = "启动失败：" + rep["error"]
                continue
            if rep["id"] != self.pending:
                continue                                # a reply to a request given up on
            rep["meta"], rep["asked_at"] = self.meta, self.asked_at
            self.pending, self.meta = None, None
            self.error = rep.get("error", "")
            self.last = rep
            return rep
        if self.pending is not None and self.clock() - self.asked_at > self.timeout_s:
            self.error = f"视觉定位 {self.timeout_s:.0f} 秒未回复"
            self.pending, self.meta = None, None
        return None

    def status(self):
        last = self.last
        brief = None
        if last is not None:
            brief = {k: last.get(k) for k in ("kind", "ok", "x", "y", "yaw", "inliers", "best", "margin", "total_ms",
                                              "error")}
        return {"enabled": True, "ready": self.ready, "busy": self.busy, "error": self.error, "last": brief,
                "net": self.net_name}

    def close(self):
        if self.proc is not None and self.proc.is_alive():
            self.requests.put(None)
            self.proc.join(2.0)
            if self.proc.is_alive():
                self.proc.terminate()


def main():
    """offline: python go2_visual_loc.py <site>/visual picture.jpg [--near x y yaw_deg] [--around x y r]"""
    import argparse

    import cv2

    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("db", type=Path)
    p.add_argument("pictures", nargs="+", type=Path)
    p.add_argument("--near", nargs=3, type=float, metavar=("X", "Y", "YAW_DEG"))
    p.add_argument("--around", nargs=3, type=float, metavar=("X", "Y", "R"))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "onnx"])
    p.add_argument("--pnp", default="go2", choices=["go2", "r1"], help="go2_pnp (default) or r1_loc_lite.pnp")
    a = p.parse_args()
    loc = VisualLocalizer(a.db, threads=a.threads, device=a.device, pnp=a.pnp)
    print("XFeat:", getattr(loc.net, "name", "?"))
    for pic in a.pictures:
        t0 = time.perf_counter()
        feats = loc.features(cv2.imread(str(pic)))
        tf = (time.perf_counter() - t0) * 1000
        if a.near:
            r = loc.near(feats, (a.near[0], a.near[1], math.radians(a.near[2])))
        else:
            x, y, rad = a.around or (0.0, 0.0, 1e3)
            r = loc.around(feats, (x, y), rad)
        if r.get("ok"):
            r["yaw_deg"] = round(math.degrees(r["yaw"]), 1)
        print(pic.name, f"features {tf:.0f} ms", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
