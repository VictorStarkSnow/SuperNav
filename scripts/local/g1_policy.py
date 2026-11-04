"""Official Unitree RL Lab G1 velocity policy and its exported observation contract."""

from pathlib import Path
from collections import deque
import numpy as np
import onnxruntime as ort
import yaml

ROOT = Path(__file__).resolve().parents[2]
POLICY = (
    ROOT / "third_party/unitree_rl_lab/deploy/robots/g1_29dof/config/policy/velocity/v0"
)


class G1Policy:
    def __init__(self, model):
        self.config = yaml.safe_load((POLICY / "params/deploy.yaml").read_text())
        c = self.config
        self.order = np.array(c["joint_ids_map"])
        self.default = np.array(c["default_joint_pos"])
        self.action = np.zeros(29, dtype=np.float32)
        self.buffers = None
        joints = model.actuator_trnid[:, 0]
        self.motor_q = model.jnt_qposadr[joints]
        self.motor_v = model.jnt_dofadr[joints]
        self.qidx = self.motor_q[self.order]
        self.vidx = self.motor_v[self.order]
        self.kp = np.array(c["stiffness"])
        self.kd = np.array(c["damping"])
        self.target = np.zeros(29)
        self.target[self.order] = self.default
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(POLICY / "exported/policy.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        assert self.session.get_inputs()[0].shape == [1, 480]
        self.base = model.body("pelvis").id

    def initialize(self, data):
        data.qpos[self.qidx] = self.default

    def update(self, data, command):
        rot = data.xmat[self.base].reshape(3, 3)
        terms = [
            data.qvel[3:6] * 0.2,
            rot.T @ np.array([0, 0, -1]),
            np.asarray(command),
            data.qpos[self.qidx] - self.default,
            data.qvel[self.vidx] * 0.05,
            self.action.copy(),
        ]
        if self.buffers is None:
            self.buffers = [
                deque([term.copy() for _ in range(5)], maxlen=5) for term in terms
            ]
        else:
            for buffer, term in zip(self.buffers, terms):
                buffer.append(term.copy())
        obs = np.concatenate(
            [np.concatenate(buffer) for buffer in self.buffers]
        ).astype(np.float32)[None]
        self.action = self.session.run(None, {"obs": obs})[0][0]
        self.target[self.order] = self.default + 0.25 * self.action
        return obs

    def torque(self, model, data):
        raw = (
            self.kp * (self.target - data.qpos[self.motor_q])
            - self.kd * data.qvel[self.motor_v]
        )
        return np.clip(
            raw, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
        )
