from pathlib import Path
import json, math
import numpy as np
import mujoco
from g1_policy import G1Policy, ROOT

m = mujoco.MjModel.from_xml_path(str(ROOT / "data/g1/flat.xml"))
d = mujoco.MjData(m)
policy = G1Policy(m)
d.qpos[:3] = [0, 0, 0.79]
d.qpos[3:7] = [1, 0, 0, 0]
policy.initialize(d)
mujoco.mj_forward(m, d)
states = []
max_tilt = 0
for k in range(15000):
    rot = d.xmat[policy.base].reshape(3, 3)
    tilt = math.acos(np.clip(rot[2, 2], -1, 1))
    max_tilt = max(max_tilt, tilt)
    if tilt > 0.85 or d.qpos[2] < 0.45:
        raise RuntimeError(f"G1 fell at {d.time}, pos={d.qpos[:3]}, tilt={tilt}")
    if k % 10 == 0:
        policy.update(d, [0.35 if d.time > 2 else 0, 0, 0])
    d.ctrl[:] = policy.torque(m, d)
    mujoco.mj_step(m, d)
    if k % 50 == 0:
        states.append({"t": float(d.time), "qpos": d.qpos.tolist(), "tilt": tilt})
report = {
    "seconds": float(d.time),
    "end": d.qpos[:3].tolist(),
    "max_tilt_deg": math.degrees(max_tilt),
    "policy": "official unitree_rl_lab G1 velocity/v0",
}
(ROOT / "data/g1/flat-validation.json").write_text(json.dumps(report, indent=2))
(ROOT / "data/g1/flat-trajectory.json").write_text(json.dumps(states))
print(report)
assert d.qpos[0] > 5
