"""Extract public Isaac Lab MLP using existing habitat-gs PyTorch, no runtime torch.

    flat   flat_model_6800.pt  -> data/go2/policy.npz        (48 observations)
    rough  rough_model_7850.pt -> data/go2/policy_rough.npz  (48 + 187 height-scan observations; stairs)
"""

from pathlib import Path
import argparse
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
MODELS = {"flat": ("flat_model_6800.pt", "policy.npz"), "rough": ("rough_model_7850.pt", "policy_rough.npz")}
parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=MODELS, default="flat")
args = parser.parse_args()
source = ROOT / "third_party/isaac-go2-ros2/ckpts/unitree_go2" / MODELS[args.model][0]
w = torch.load(source, map_location="cpu", weights_only=True)["model_state_dict"]
dims = [w["actor.0.weight"].shape[1]] + [w[f"actor.{i}.bias"].shape[0] for i in (0, 2, 4, 6)]
layers = []
for a, b in zip(dims, dims[1:]):
    layers += [torch.nn.Linear(a, b), torch.nn.ELU()]
actor = torch.nn.Sequential(*layers[:-1])
actor.load_state_dict(
    {k.removeprefix("actor."): v for k, v in w.items() if k.startswith("actor.")}
)
(ROOT / "data/go2").mkdir(parents=True, exist_ok=True)
np.savez(
    ROOT / "data/go2" / MODELS[args.model][1],
    **{k: v.numpy() for k, v in w.items() if k.startswith("actor.")},
)
x = np.random.default_rng(42).normal(size=(32, dims[0])).astype(np.float32)
y = x.copy()
for i in (0, 2, 4, 6):
    y = y @ w[f"actor.{i}.weight"].numpy().T + w[f"actor.{i}.bias"].numpy()
    if i != 6:
        y = np.where(y > 0, y, np.expm1(np.minimum(y, 0)))
error = float(np.max(np.abs(actor(torch.from_numpy(x)).detach().numpy() - y)))
assert error < 1e-4, error
print(args.model, dims, "NumPy vs original Torch actor maximum error:", error)
