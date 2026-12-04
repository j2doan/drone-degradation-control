"""D2 memory: feed a policy the last k observations of each drone, stacked.

D2 = PID + residual PPO + memory. HistoryPolicy wraps an inner policy and keeps a
rolling (N, k, OBS_DIM) history per drone. Each act(obs) rolls the newest observation
in and hands the inner policy the flattened history, shape (N, k * OBS_DIM), ordered
oldest -> newest. reset(env_ids) marks those drones as starting a new flight; on their
next act() their whole history is filled with that first observation (not zeros: an
all-zero row looks like a real state, e.g. "target reached, standing still").
train_d2.py stacks the observations of the batched simulator with the same k, order
and fill rule.

It satisfies the Policy protocol of core/drone_registry.py (act + reset), so it can be
registered directly:  register_policy("d2", HistoryPolicy(inner, k=4)).

The inner policy must also offer act(obs) and reset(env_ids=None); its act() receives
(N, k * OBS_DIM) and returns (N, NUM_MOTORS) residuals in [-1, 1]. The wrapper does not
change the output.

Simulator-independent: torch only.

Usage:
    from training.d2_residual_ppo_memory.history_policy import HistoryPolicy
    from training.shared.load_policy import TorchScriptPolicy

    register_policy("d2", HistoryPolicy(TorchScriptPolicy("policy.pt"), k=4))
"""

import torch
from core.drone_registry import OBS_NAMES

OBS_DIM = len(OBS_NAMES)


class HistoryPolicy:
    """Keeps the last k observations per drone, stacks them, clears them on reset."""

    def __init__(self, inner, k: int = 4, obs_dim: int = OBS_DIM):
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.inner, self.k, self.obs_dim = inner, k, obs_dim
        self.buf = None  # (N, k, obs_dim), allocated on the first act()
        self.fresh = None  # (N,) bool: True = new flight, history not filled yet

    @property
    def stacked_dim(self) -> int:
        """Input size the inner policy sees: k * obs_dim."""
        return self.k * self.obs_dim

    def _allocate(self, obs: torch.Tensor) -> None:
        n = obs.shape[0]
        self.buf = obs.new_zeros(n, self.k, self.obs_dim)
        self.fresh = torch.ones(n, dtype=torch.bool, device=obs.device)

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.ndim != 2 or obs.shape[1] != self.obs_dim:
            raise ValueError(
                f"expected obs of shape (N, {self.obs_dim}), got {tuple(obs.shape)}"
            )
        if self.buf is None or self.buf.shape[0] != obs.shape[0]:
            self._allocate(obs)  # first call, or the batch size changed
        if self.fresh.any():  # new flights: fill the whole history with the first obs
            self.buf[self.fresh] = obs[self.fresh].unsqueeze(1).expand(-1, self.k, -1)
            self.fresh[:] = False
        # roll: drop the oldest step, append the newest (last row = current obs)
        self.buf = torch.cat([self.buf[:, 1:], obs.unsqueeze(1)], dim=1)
        return self.inner.act(self.buf.reshape(obs.shape[0], self.stacked_dim))

    def reset(self, env_ids=None) -> None:
        """Start a new flight for env_ids (None = all drones): clear their history."""
        if self.fresh is not None:
            if env_ids is None:
                self.fresh[:] = True
            else:
                self.fresh[env_ids] = True
        self.inner.reset(env_ids)
