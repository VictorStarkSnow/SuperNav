"""Apply exactly the mesh world transform, including covariance and SH rotation."""
from supernav.local_runtime import environment_python
import json, subprocess, hashlib, os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from plyfile import PlyData

root = Path(__file__).resolve().parents[2]
assets = root / "data/scanner/zoulang"
scanner = Path(os.environ.get("SUPERNAV_SCANNER_ROOT", str(root.parent / "scanner")))
run = json.loads((scanner / "data/jobs/d639295c595a/model/3dgut-run.json").read_text())
source = Path(run["output"]) / "model.ply"
target = assets / "scene.gs.ply"
T = np.array(json.loads((assets / "alignment.json").read_text())["original_to_habitat"])
# CLI actions use PlayCanvas space; PLY IO conjugates by a 180-degree Z turn.
F = np.diag([-1.0, -1.0, 1.0])
euler = Rotation.from_matrix(F @ T[:3, :3] @ F).as_euler("xyz", degrees=True)
env = dict(
    os.environ,
    PATH=str(Path(environment_python("scanner")).parent)
    + os.pathsep
    + os.environ["PATH"],
)
subprocess.run(
    [
        str(scanner / "vendor/supersplat/node_modules/.bin/splat-transform"),
        "-w",
        str(source),
        "--rotate",
        ",".join(map(str, euler)),
        "--translate",
        ",".join(map(str, F @ T[:3, 3])),
        str(target),
    ],
    env=env,
    check=True,
)
a = PlyData.read(str(source))["vertex"]
b = PlyData.read(str(target))["vertex"]


def values(v, names):
    return np.column_stack([v[k] for k in names])


error = np.max(
    np.abs(
        values(b, ["x", "y", "z"])
        - (values(a, ["x", "y", "z"]) @ T[:3, :3].T + T[:3, 3])
    )
)
assert error < 1e-4, error
qa = values(a, ["rot_1", "rot_2", "rot_3", "rot_0"])
qb = values(b, ["rot_1", "rot_2", "rot_3", "rot_0"])
expected = Rotation.from_matrix(T[:3, :3]) * Rotation.from_quat(qa)
angle = (expected.inv() * Rotation.from_quat(qb)).magnitude()
assert angle.max() < 1e-5, angle.max()
report = {
    "source": str(source),
    "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "output": str(target),
    "gaussians": len(b),
    "original_to_habitat": T.tolist(),
    "center_max_error_m": float(error),
    "quaternion_max_error_rad": float(angle.max()),
    "sh_rotation": "PlayCanvas splat-transform RotateSH; all trained SH bands retained",
    "rgb_source": "Gaussian rasterizer",
    "depth_source": "measured mesh",
    "collision_source": "static concave mesh",
    "navigation": "NavMesh",
}
(assets / "hybrid.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
