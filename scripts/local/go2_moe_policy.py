"""The blind Go2 MoE-CTS locomotion policy (RoboGauge / go2_rl_lab, MIT) in numpy: no PyTorch at run time.

    observation (45): body angular velocity * 0.25, projected gravity, command * [2, 2, 0.25],
                      joint positions - default, joint velocities * 0.05, previous action
                      (joints in MuJoCo order FL, FR, RL, RR x hip, thigh, calf)
    history           the last 5 observations
    encoder           a gate (softmax over 8 experts) and 8 experts on the flattened history -> 32-d latent, L2-normalized
    actor             [latent, newest observation] -> 12 joint targets: default + 0.25 * action, PD 20 / 0.5

It has no terrain input: it feels the steps through the joints. Weights: data/go2/policy_moe_cts.npz, made by
export_go2_moe_policy.py from the TorchScript file.
"""

import numpy as np

DEFAULT = np.array([0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5])
COMMAND_SCALE = np.array([2.0, 2.0, 0.25])
COMMAND_LIMIT = np.array([1.0, 1.0, 1.5])
KP, KD, ACTION_SCALE = 20.0, 0.5, 0.25


def elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


def mlp(w, prefix, x, layers, last_activation=False):
    for n, i in enumerate(layers):
        x = w[f"{prefix}.{i}.weight"] @ x + w[f"{prefix}.{i}.bias"]
        if last_activation or n < len(layers) - 1:
            x = elu(x)
    return x


def forward(w, history):
    """history [frames, 45] (oldest first) -> action [12]"""
    flat = np.asarray(history, np.float32).reshape(-1)
    gate = mlp(w, "student_moe_encoder.gating_network", flat, (0, 2, 4))
    gate = np.exp(gate - gate.max())
    gate /= gate.sum()
    hidden = mlp(w, "student_moe_encoder.experts_backbone", flat, (0, 2), last_activation=True)
    hidden = mlp(w, "student_moe_encoder.experts_hidden", hidden, (0,), last_activation=True)
    experts = len(gate)
    kernel = w["student_moe_encoder.experts_out.weight"][:, :, 0].reshape(experts, -1, hidden.size // experts)
    latent = np.einsum("goi,gi->go", kernel, hidden.reshape(experts, -1))
    latent = latent + w["student_moe_encoder.experts_out.bias"].reshape(experts, -1)
    latent = gate @ latent
    latent = latent / max(np.linalg.norm(latent), 1e-12)
    return mlp(w, "actor", np.concatenate([latent, history[-1]]), (0, 2, 4, 6))


class MoECtsPolicy:
    def __init__(self, path):
        self.w = dict(np.load(path))
        self.frames = int(self.w.pop("history_length"))
        self.reset()

    def reset(self):
        self.history = np.zeros((self.frames, 45), np.float32)
        self.action = np.zeros(12, np.float32)

    def __call__(self, ang_vel_body, gravity_body, command, joint_pos, joint_vel):
        """-> joint position targets (MuJoCo joint order)"""
        cmd = np.clip(command, -COMMAND_LIMIT, COMMAND_LIMIT) * COMMAND_SCALE
        obs = np.concatenate([np.asarray(ang_vel_body) * 0.25, gravity_body, cmd, np.asarray(joint_pos) - DEFAULT,
                              np.asarray(joint_vel) * 0.05, self.action]).astype(np.float32)
        self.history = np.vstack([self.history[1:], obs])
        self.action = forward(self.w, self.history).astype(np.float32)
        return DEFAULT + ACTION_SCALE * self.action
