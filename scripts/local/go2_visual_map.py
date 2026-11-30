"""Visual map for the Go2's front camera (server side): render the site's 3DGS scan where the robot can stand,
as the robot's camera would see it, and keep each picture's XFeat keypoints with their 3D points.

    site map F1 free grid ──every `spacing` m, `headings` directions──► camera poses at the camera's height and pitch
    3DGS (go2_gs_render) ──► colour + depth at the "virtual camera" of go2_camera.json (undistorted, 4:3)
    XFeat (r1_xfeat, the same exported network the robot runs) ──► keypoints, descriptors; depth ──► 3D points

Output `<site>/visual/db.npz` has the schema of r1_loc_lite.LiteDatabase (size, K, eye, R world->camera, yaw, count,
kpts, desc float16, xyz) and `db.json` what was built from what. The Go2 matches against it on board with numpy +
OpenCV + onnxruntime only (go2_visual_loc.py), as the R1 does.

    python scripts/local/go2_visual_map.py --site data/go2/site_1027 \
        --ply <scan>/3DGS/ply/<name>_epoch_40.ply --camera data/go2/camera/go2_camera.json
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
from go2_camera import Go2Camera
from go2_gs_render import GaussianScene, look
from multifloor_map import Building
from r1_xfeat import XFeatNet

ROOT = Path(__file__).resolve().parents[2]


def stand_poses(building, floor, spacing, headings, clearance=0.0):
    """(x, y, yaw) on a `spacing` grid over the floor's free cells (at least `clearance` m from the free area's
    edge), each with `headings` directions"""
    from scipy import ndimage

    f = building.floors[floor]
    free = np.asarray(f.free, bool)
    if clearance > 0:
        free &= ndimage.distance_transform_edt(free) * f.resolution >= clearance
    step = max(1, int(round(spacing / f.resolution)))
    ii, jj = np.nonzero(free)
    keep = (ii % step == 0) & (jj % step == 0)
    ox, oy = f.origin
    xy = np.stack([ox + (ii[keep] + 0.5) * f.resolution, oy + (jj[keep] + 0.5) * f.resolution], 1)
    yaws = np.arange(headings) * 2 * math.pi / headings
    return [(float(x), float(y), float(a)) for x, y in xy for a in yaws]


def build(scene, net, cam, poses, floor_z, keypoints=1024, log=print):
    """render + XFeat + lift every pose -> dict of arrays (LiteDatabase schema)"""
    W, H = cam.size
    K = cam.K
    M = len(poses)
    kpts = np.zeros((M, keypoints, 2), np.float32)
    desc = np.zeros((M, keypoints, 64), np.float16)
    xyz = np.full((M, keypoints, 3), np.nan, np.float32)
    count = np.zeros(M, np.int32)
    eye = np.zeros((M, 3))
    R = np.zeros((M, 3, 3))
    Kinv = np.linalg.inv(K)
    t0 = time.time()
    for i, (x, y, yaw) in enumerate(poses):
        R[i] = look(yaw, cam.pitch)
        eye[i] = (x, y, floor_z + cam.height)
        rgb, depth, alpha = scene.render(R[i], eye[i], K, W, H)
        kp, ds = net(rgb)
        m = min(len(kp), keypoints)
        kp, ds = kp[:m], ds[:m]
        u = np.clip(np.round(kp[:, 0]).astype(int), 0, W - 1)
        v = np.clip(np.round(kp[:, 1]).astype(int), 0, H - 1)
        d = depth[v, u]
        ok = (alpha[v, u] > 0.9) & (d > 0.2) & (d < 25.0)
        Xw = ((np.c_[kp, np.ones(m)] @ Kinv.T) * d[:, None]) @ R[i] + eye[i]
        kpts[i, :m], desc[i, :m], count[i] = kp, ds.astype(np.float16), m
        xyz[i, :m] = np.where(ok[:, None], Xw, np.nan)
        if i % 500 == 0:
            log(f"{i}/{M} {time.time() - t0:.0f} s，特征点 {m}，有 3D 的 {int(ok.sum())}")
    return dict(size=np.array([W, H]), K=K, eye=eye, R=R, yaw=np.array([p[2] for p in poses]), count=count,
                glob=np.zeros((M, 1), np.float16), kpts=kpts, desc=desc, xyz=xyz)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--site", type=Path, required=True, help="data/go2/<site> (with building/)")
    p.add_argument("--ply", type=Path, required=True, help="the scan's 3DGS, e.g. <scan>/3DGS/ply/<name>_epoch_40.ply")
    p.add_argument("--camera", type=Path, default=ROOT / "data/go2/camera/go2_camera.json")
    p.add_argument("--model", type=Path, default=ROOT / "data/go2/models/xfeat_384x288.onnx")
    p.add_argument("--floor", default=None, help="floor id (default: the first)")
    p.add_argument("--spacing", type=float, default=0.5)
    p.add_argument("--headings", type=int, default=12)
    p.add_argument("--clearance", type=float, default=0.0, help="keep poses this far inside the free area (m)")
    p.add_argument("--keypoints", type=int, default=1024)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--net", default="onnx", choices=["onnx", "torch"],
                   help="XFeat: the exported ONNX model (onnxruntime), or the same network in PyTorch on --device "
                        "with r1_xfeat's numpy keypoint selection (go2_xfeat_torch; float32, equal to ONNX to 1e-4). "
                        "torch is for an environment with gsplat but no onnxruntime")
    a = p.parse_args()
    building = Building.load(a.site / "building")
    floor = a.floor or next(iter(building.floors))
    cam = Go2Camera.load(a.camera)
    poses = stand_poses(building, floor, a.spacing, a.headings, a.clearance)
    print(f"{len(poses)} 个位姿（{len(poses) // a.headings} 个位置 × {a.headings} 个朝向），虚拟相机 {cam.size}，"
          f"离地 {cam.height} m，俯仰 {math.degrees(cam.pitch):.1f}°")
    scene = GaussianScene(a.ply, a.device)
    if a.net == "torch":
        from go2_xfeat_torch import load_xfeat

        net = load_xfeat(n=a.keypoints, device="cuda" if a.device.startswith("cuda") else "cpu", post="cpu")
    else:
        net = XFeatNet.from_file(a.model, n=a.keypoints, threads=a.threads)
    t0 = time.time()
    db = build(scene, net, cam, poses, building.floors[floor].elevation, a.keypoints)
    out = a.site / "visual"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "db.npz", **db)
    meta = dict(feature="xfeat 384x288 (" + ("PyTorch, float32" if a.net == "torch" else "exported graph, onnxruntime") + ")", model=a.model.name, ply=str(a.ply),
                camera=cam.to_dict(), floor=floor, floor_z=building.floors[floor].elevation, spacing=a.spacing,
                headings=a.headings, pictures=len(poses), keypoints_mean=float(db["count"].mean()),
                with_3d_mean=float(np.isfinite(db["xyz"][..., 0]).sum(1).mean()), seconds=round(time.time() - t0, 1))
    (out / "db.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
