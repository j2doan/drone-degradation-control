"""Load a trained policy.pt so the normal flight scripts can fly it.

TorchScriptPolicy gives a saved network the act()/reset() slot of
core/drone_registry.py: act() returns the network's mean output (no exploration noise),
clipped to [-1, 1] like in training. It needs torch only (no rsl_rl), so it runs in
the MuJoCo venv as well as in Isaac.

ThrustPolicy is the same for D3 (PPO, no controller): its network's output is the four
motor commands, turned into newtons by action_to_thrust, the rule D3 is trained with.

Simulator-independent: torch, plus MAX_MOTOR_THRUST from core/flight_setup.py (which
does not import a simulator at import time).

Usage:
    ./run.sh 03_fly_batch.py --name d1_eval --runs 10 --headless \
        --d1 data/d1/<name>/policy.pt
    ./run.sh 03_fly_batch.py --name d3_eval --runs 10 --headless \
        --d3 data/d3/<name>/policy.pt
"""

import torch
from core.flight_setup import MAX_MOTOR_THRUST


def action_to_thrust(action: torch.Tensor) -> torch.Tensor:
    """D3: a network output in [-1, 1] per motor -> its thrust command [N].

    -1 = 0 N, +1 = MAX_MOTOR_THRUST (6 N), so 0 is 3 N: about the 3.04 N per motor
    that holds the drone in a hover, and an untrained network starts near a hover.
    """
    return (action.clamp(-1.0, 1.0) + 1.0) * (0.5 * MAX_MOTOR_THRUST)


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


class ThrustPolicy(TorchScriptPolicy):
    """A D3 network: act() returns the four motor thrusts in newtons (0..6 N)."""

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> torch.Tensor:
        out = self.net(obs.to(self.device, torch.float32))
        return action_to_thrust(out).to(obs.device)
