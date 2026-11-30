"""Export the blind Go2 MoE-CTS locomotion policy (RoboGauge / go2_rl_lab, MIT) from TorchScript to numpy weights.

The TorchScript module keeps its own 5-frame observation history; go2_moe_policy.py re-implements the network in
numpy and owns the history, so no PyTorch is needed at run time. This script checks the numpy network against the
TorchScript one on a random observation sequence.

    ~/miniconda3/envs/habitat-gs/bin/python scripts/local/export_go2_moe_policy.py
"""

from pathlib import Path
import argparse, sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from go2_moe_policy import forward

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "third_party/RoboGauge/resources/models/go2/go2_moe_cts_137k_0.6739.pt"

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, default=ROOT / "data/go2/policy_moe_cts.npz")
    a = p.parse_args()
    scripted = torch.jit.load(str(a.weights), map_location="cpu").eval()
    frames, dim = int(scripted.history_length), int(scripted.history.shape[-1])
    assert dim == 45 and bool(torch.equal(scripted.normalizer(torch.ones(1, dim)), torch.ones(1, dim)))
    weights = {k: v.detach().numpy() for k, v in scripted.named_parameters()}
    rng = np.random.default_rng(0)
    scripted.reset()
    history = np.zeros((frames, dim), np.float32)
    worst = 0.0
    for _ in range(30):
        obs = rng.normal(size=dim).astype(np.float32)
        history = np.vstack([history[1:], obs])
        expected = scripted(torch.from_numpy(obs[None]))[0].detach().numpy()[0]
        worst = max(worst, float(np.abs(forward(weights, history) - expected).max()))
    assert worst < 1e-4, worst
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, history_length=frames, **weights)
    print(f"{a.weights.name}: history {frames} x {dim} -> 12; numpy vs TorchScript max error {worst:.2e}; saved {a.out}")
