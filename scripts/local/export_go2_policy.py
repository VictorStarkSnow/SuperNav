"""Extract public Isaac Lab MLP using existing habitat-gs PyTorch, no runtime torch."""

from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
source = ROOT / "third_party/isaac-go2-ros2/ckpts/unitree_go2/flat_model_6800.pt"
w = torch.load(source, map_location="cpu", weights_only=True)["model_state_dict"]
actor = torch.nn.Sequential(
    torch.nn.Linear(48, 128),
    torch.nn.ELU(),
    torch.nn.Linear(128, 128),
    torch.nn.ELU(),
    torch.nn.Linear(128, 128),
    torch.nn.ELU(),
    torch.nn.Linear(128, 12),
)
actor.load_state_dict(
    {k.removeprefix("actor."): v for k, v in w.items() if k.startswith("actor.")}
)
np.savez(
    ROOT / "data/go2/policy.npz",
    **{k: v.numpy() for k, v in w.items() if k.startswith("actor.")},
)
x = np.random.default_rng(42).normal(size=(32, 48)).astype(np.float32)
y = x.copy()
for i in (0, 2, 4, 6):
    y = y @ w[f"actor.{i}.weight"].numpy().T + w[f"actor.{i}.bias"].numpy()
    if i != 6:
        y = np.where(y > 0, y, np.expm1(np.minimum(y, 0)))
error = float(np.max(np.abs(actor(torch.from_numpy(x)).detach().numpy() - y)))
assert error < 1e-4, error
print("NumPy vs original Torch actor maximum error:", error)
