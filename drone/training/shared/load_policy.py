"""Load a trained policy.pt so the normal flight scripts can fly it.

TorchScriptPolicy gives a saved network the act()/reset() slot of
core/drone_registry.py: act() returns the network's mean output (no exploration noise),
clipped to [-1, 1] like in training. It needs torch only (no rsl_rl), so it runs in
the MuJoCo venv as well as in Isaac.

Simulator-independent: torch only.

Usage:
    ./run.sh 03_fly_batch.py --name d1_eval --runs 10 --headless \
        --d1 data/d1/<name>/policy.pt
"""

import torch


class TorchScriptPolicy:
    """A TorchScript network (N, len(OBS_NAMES)) -> (N, 4), flyable as a drone."""

    def __init__(self, path, device="cpu"):
        self.device = device
        self.net = torch.jit.load(str(path), map_location=device).eval()

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> torch.Tensor:
        out = self.net(obs.to(self.device, torch.float32))
        return out.clamp(-1.0, 1.0).to(obs.device)

    def reset(self, env_ids=None) -> None:
        """No memory to clear."""
