"""Per-stage timing of the Go2 visual localizer, GPU (torch CUDA) and/or CPU (onnxruntime + numpy) path, and how
far the two agree when both are run.

    python scripts/local/go2_visual_bench.py --device cuda onnx \
        --pictures data/go2/site_1027/visual_bench/*.jpg --priors data/go2/site_1027/visual_bench/priors.json

Stages per picture (median over --repeat runs after --warmup): decode (JPEG -> BGR, CPU both ways), undistort,
network, post (keypoint selection + download), match (all matching of localize_lite: first pass + guided
re-matching), pnp (both solves, CPU both ways: --pnp go2 = go2_pnp's P3P LO-RANSAC, r1 = r1_loc_lite's OpenCV
EPnP RANSAC; several values run one after the other), total (decode .. pose). GPU memory: allocated after
loading (the visual map's descriptors) and torch.cuda.max_memory_allocated over the run.

priors.json: {"picture.jpg": {"body": [x, y, yaw_rad], "attitude": [roll, pitch] or null}}; pictures without a
prior are timed up to the features (or solved with --around X Y R).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[2]
STAGES = ("decode", "undistort", "network", "post", "match", "pnp", "total")


def features(loc, raw):
    """loc.features with its stage times"""
    import cv2

    net = loc.net
    if getattr(net, "takes_raw", False):
        feats = net.raw(raw)
        return feats, dict(undistort=net.ms["undistort"], network=net.ms["net"], post=net.ms["post"])
    t0 = time.perf_counter()
    rgb = cv2.cvtColor(loc.camera.virtual(raw), cv2.COLOR_BGR2RGB)
    und = (time.perf_counter() - t0) * 1e3
    feats = net(rgb)
    return feats, dict(undistort=und + net.ms.get("resize", 0.0), network=net.ms["net"], post=net.ms["post"])


def solve(loc, feats, prior, around=None):
    """VisualLocalizer.near / around, keeping localize_lite's own match / pnp times"""
    kq, dq = feats
    if prior is not None:
        body, att = prior["body"], prior.get("attitude")
        cx, cy, cyaw = loc.camera.camera_from_body(*body)
        p = (cx, cy, cyaw, loc.camera_pitch(tuple(att) if att is not None else None))
        res = loc.solve(kq, dq, p, k=3)
        out = loc._answer(res, time.perf_counter(), tuple(att) if att is not None else None)
        return out, res["ms"]
    if around is not None:
        t0 = time.perf_counter()
        out = loc.around(feats, around[:2], around[2])
        return out, dict(match=(time.perf_counter() - t0) * 1e3, pnp=0.0)
    return None, dict(match=0.0, pnp=0.0)


def run(device, pictures, priors, a, pnp="go2", mode="hybrid"):
    """mode (CUDA only): "gpu" = network, keypoint selection and matching on the GPU (the service's default);
    "hybrid" = network on the GPU, keypoint selection + matching on the CPU"""
    post = match = "gpu" if mode == "gpu" and device != "onnx" else "cpu"
    import cv2

    from go2_visual_loc import VisualLocalizer

    torch = None
    if device != "onnx":
        try:
            import torch

            torch.cuda.reset_peak_memory_stats()
        except Exception:                                  # "auto" without CUDA
            torch = None
    t0 = time.perf_counter()
    loc = VisualLocalizer(a.db, threads=a.threads, device=device, iters=a.iters, log=lambda *x: None, pnp=pnp,
                          post=post, match=match,
                          pnp_opts=json.loads(a.pnp_opts) if pnp == "go2" else None)
    load_s = time.perf_counter() - t0
    mem_load = None
    if torch is not None and getattr(loc.net, "name", "") == "torch-cuda":
        from go2_visual_gpu import memory_mb

        mem_load = memory_mb()
    report = dict(device=device, pnp=pnp, mode=mode if device != "onnx" else "cpu", net=loc.net.name,
                  load_s=round(load_s, 2), pictures={})
    for pic in pictures:
        jpeg = Path(pic).read_bytes()
        prior = priors.get(Path(pic).name)
        times = {s: [] for s in STAGES}
        for r in range(a.warmup + a.repeat):
            t0 = time.perf_counter()
            raw = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            dec = (time.perf_counter() - t0) * 1e3
            feats, ms = features(loc, raw)
            out, ms2 = solve(loc, feats, prior, a.around)
            total = (time.perf_counter() - t0) * 1e3
            if r >= a.warmup:
                for k, v in dict(ms, decode=dec, total=total, **ms2).items():
                    times[k].append(v)
        row = {s: round(float(np.median(v)), 2) for s, v in times.items()}
        row["total_p90"] = round(float(np.percentile(times["total"], 90)), 2)
        if out is not None:
            row["answer"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()
                             if k in ("ok", "x", "y", "yaw", "inliers", "matches", "why")}
        row["_feats"] = feats
        report["pictures"][Path(pic).name] = row
    if torch is not None and getattr(loc.net, "name", "") == "torch-cuda":
        from go2_visual_gpu import memory_mb

        report["gpu_mb"] = dict(after_load=mem_load["allocated"], max_allocated=memory_mb()["max_allocated"])
    return report


def agreement(ra, rb):
    """keypoints within 1 px, descriptor cosine median, pose differences between two runs"""
    from go2_visual_gpu import pose_diff

    rows = {}
    for name, a in ra["pictures"].items():
        b = rb["pictures"][name]
        (ka, da), (kb, db) = a["_feats"], b["_feats"]
        row = dict(keypoints=(len(ka), len(kb)))
        if len(ka) and len(kb):
            d = np.linalg.norm(ka[:, None] - kb[None], axis=2)
            i = d.argmin(1)
            close = d[np.arange(len(i)), i] < 1.0
            row.update(within_1px=round(float(close.mean()), 4),
                       cos_median=round(float(np.median(np.sum(da[close] * db[i[close]], 1))), 6) if close.any() else None)
        aa, ab = a.get("answer"), b.get("answer")
        if aa and ab:
            row["inliers"] = (aa["inliers"], ab["inliers"])
            row["ok"] = (aa["ok"], ab["ok"])
            if aa["ok"] and ab["ok"]:
                dm, dd = pose_diff(aa, ab)
                row.update(d_pos_m=round(dm, 4), d_yaw_deg=round(dd, 4))
        rows[name] = row
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", type=Path, default=ROOT / "data/go2/site_1027/visual")
    p.add_argument("--pictures", nargs="+", type=Path,
                   default=sorted((ROOT / "data/go2/site_1027/visual_bench").glob("*.jpg")))
    p.add_argument("--priors", type=Path, default=ROOT / "data/go2/site_1027/visual_bench/priors.json")
    p.add_argument("--device", nargs="+", default=["cuda", "onnx"], choices=["auto", "cuda", "onnx"])
    p.add_argument("--around", nargs=3, type=float, metavar=("X", "Y", "R"), help="solve pictures without a prior so")
    p.add_argument("--repeat", type=int, default=10)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--threads", type=int, default=2, help="onnxruntime threads (the service's default: 2)")
    p.add_argument("--iters", type=int, default=500, help="PnP RANSAC iterations (VisualLocalizer's default)")
    p.add_argument("--pnp", nargs="+", default=["go2"], choices=["go2", "r1"],
                   help="go2_pnp (P3P LO-RANSAC) and/or r1_loc_lite.pnp (OpenCV EPnP RANSAC), each run in turn")
    p.add_argument("--pnp-opts", default="{}", help='go2_pnp.pnp options as JSON, e.g. \'{"ransac_mul": 1.5}\'')
    p.add_argument("--mode", nargs="+", default=["gpu"], choices=["hybrid", "gpu"],
                   help="with --device cuda: gpu (all on the GPU; the default) and/or hybrid (network GPU, the rest CPU)")
    p.add_argument("--json", type=Path, help="write the report here")
    a = p.parse_args()
    priors = json.loads(a.priors.read_text()) if a.priors and a.priors.is_file() else {}
    reports = [run(d, a.pictures, priors, a, pn, m) for d in a.device for pn in a.pnp
               for m in (a.mode if d != "onnx" else ["cpu"])]
    for r in reports:
        print(f"\n== {r['device']} ({r['net']}, {r.get('mode', '')}), pnp {r['pnp']}, load {r['load_s']} s" +
              (f", GPU memory {r['gpu_mb']} MB" if "gpu_mb" in r else ""))
        print(f"{'picture':12s}" + "".join(f"{s:>10s}" for s in STAGES) + f"{'p90':>9s}  answer")
        for name, row in r["pictures"].items():
            ans = row.get("answer") or {}
            brief = (f"ok {ans.get('ok')} inl {ans.get('inliers')}" if ans else "-")
            print(f"{name:12s}" + "".join(f"{row[s]:10.1f}" for s in STAGES) + f"{row['total_p90']:9.1f}  {brief}")
        med = {s: round(float(np.median([row[s] for row in r["pictures"].values()])), 2) for s in STAGES}
        r["median"] = med
        print(f"{'median':12s}" + "".join(f"{med[s]:10.1f}" for s in STAGES))
    agree = None
    if len(reports) >= 2:
        agree = agreement(reports[0], reports[1])
        print(f"\n== {reports[0]['device']}/{reports[0]['pnp']} vs {reports[1]['device']}/{reports[1]['pnp']}")
        for name, row in agree.items():
            print(f"{name:12s}", row)
    if a.json:
        for r in reports:
            for row in r["pictures"].values():
                row.pop("_feats", None)
        a.json.write_text(json.dumps(dict(reports=reports, agreement=agree), indent=1, default=str))


if __name__ == "__main__":
    main()
