"""Self-test for train_d2.py: training stacks observations exactly like HistoryPolicy.

The rsl_rl adapter (HistorySimForRslRl) and HistoryPolicy watch the same
BatchedDroneSim flights side by side, including flights that end, and must hand the
network the same stacked input at every step. Needs torch, rsl_rl and tensordict (the
MuJoCo venv after the training setup); no MuJoCo, no training.

Run: .venv-mujoco/bin/python training/d2_residual_ppo_memory/test_train_d2.py
(or with pytest)
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import torch
from core.drone_registry import NUM_MOTORS, OBS_NAMES

from training.d1_residual_ppo import rewards
from training.d2_residual_ppo_memory.history_policy import HistoryPolicy
from training.d2_residual_ppo_memory.train_d2 import HistorySimForRslRl
from training.shared.batched_sim import BatchedDroneSim

N = 8


class Recorder:
    """Inner policy: remembers its input, returns no correction."""

    def __init__(self):
        self.last_input = None

    def act(self, obs):
        self.last_input = obs.clone()
        return torch.zeros(obs.shape[0], NUM_MOTORS)

    def reset(self, env_ids=None):
        pass


def make_env(k, end_soon=False):
    """The adapter around 8 fresh flights (a small route pool keeps it fast).

    end_soon: drones 0..3 start 10, 20, 30, 40 steps before the end of their run, so
    their flights end (time-out) and restart within the test.
    """
    sim = BatchedDroneSim(N, rewards=rewards, device="cpu", seed=0, num_routes=16)
    if end_soon:
        left = torch.tensor([10, 20, 30, 40])
        sim.step_count[: len(left)] = sim.run_steps[: len(left)] - left
    return HistorySimForRslRl(sim, k)


def test_shapes_and_first_history():
    env = make_env(4)
    obs = env.get_observations()["policy"]
    assert obs.shape == (N, 4 * len(OBS_NAMES)) == (N, 92)
    assert torch.equal(obs, env.get_observations()["policy"]), (
        "get_observations must not change the history"
    )
    first = env.sim.obs
    assert torch.equal(obs.reshape(N, 4, -1), first.unsqueeze(1).expand(-1, 4, -1))
    print(f"shapes: rsl_rl sees ({N}, 92); first history = first observation x 4")


def test_matches_history_policy():
    for k in (1, 2, 4):
        env = make_env(k, end_soon=True)
        rec = Recorder()
        policy = HistoryPolicy(rec, k=k)
        policy.reset()
        actions = torch.zeros(N, NUM_MOTORS)
        ended_total = 0
        for step in range(60):
            policy.act(env.sim.obs)
            stacked = env.get_observations()["policy"]
            assert torch.equal(rec.last_input, stacked), f"k={k}: differs at {step}"
            _, _, dones, _ = env.step(actions)
            ended = dones.bool()
            ended_total += int(ended.sum())
            policy.reset(ended)
            if ended.any():
                new = env.get_observations()["policy"].reshape(N, k, -1)[ended]
                assert (new == new[:, -1:]).all(), "an ended flight kept old history"
        assert ended_total >= N // 2, "the test needs flights that end"
        print(
            f"k={k}: 60 steps, {ended_total} flights ended; adapter input == "
            "HistoryPolicy input at every step"
        )


def test_rejects_bad_k():
    try:
        make_env(0)
    except ValueError:
        print("bad k: k=0 refused")
        return
    raise AssertionError("expected ValueError for k=0")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("ALL TRAIN D2 TESTS PASSED")
