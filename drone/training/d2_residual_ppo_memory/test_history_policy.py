"""Self-test for history_policy.py (torch only; no simulator, no training).

A recording dummy stands in for the PPO network, and the observations are synthetic.
Every entry of drone i's observation at step t is set to 1000 * i + t, so a stacked
history can be read back as "which drone, which steps".

Run: .venv-mujoco/bin/python training/d2_residual_ppo_memory/test_history_policy.py
(or with pytest)
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import torch
from core.drone_registry import (
    DRONES,
    NUM_MOTORS,
    OBS_NAMES,
    Policy,
    available,
    register_policy,
)

from training.d2_residual_ppo_memory.history_policy import OBS_DIM, HistoryPolicy


class Recorder:
    """Dummy inner policy: remembers what it was given and how it was reset."""

    def __init__(self):
        self.last_input, self.resets = None, []

    def act(self, obs):
        self.last_input = obs.clone()
        return torch.full((obs.shape[0], NUM_MOTORS), 0.25)

    def reset(self, env_ids=None):
        self.resets.append(env_ids)


def make_obs(n, t):
    """(n, OBS_DIM) observation: drone i at step t is filled with 1000 * i + t."""
    return (1000.0 * torch.arange(n).unsqueeze(1) + t).expand(n, OBS_DIM).clone()


def history(rec, k):
    """What the inner policy last saw, as (N, k) step labels: one per stacked row."""
    stacked = rec.last_input.reshape(rec.last_input.shape[0], k, OBS_DIM)
    assert (stacked == stacked[:, :, :1]).all(), "a stacked row mixes observations"
    return stacked[:, :, 0]


def labels(drone, steps):
    return [1000.0 * drone + s for s in steps]


def test_shapes():
    rec = Recorder()
    p = HistoryPolicy(rec, k=4)
    assert OBS_DIM == len(OBS_NAMES) == 23
    assert p.stacked_dim == 4 * OBS_DIM == 92
    out = p.act(make_obs(3, 1))
    assert rec.last_input.shape == (3, 92)
    assert out.shape == (3, NUM_MOTORS)
    assert torch.equal(out, torch.full((3, NUM_MOTORS), 0.25)), (
        "output must pass through unchanged"
    )
    print(
        f"shapes: (3, {OBS_DIM}) in -> inner sees (3, {p.stacked_dim}) "
        f"-> out (3, {NUM_MOTORS})"
    )


def test_first_step_fills_history():
    rec = Recorder()
    p = HistoryPolicy(rec, k=4)
    p.act(make_obs(2, 7))
    assert history(rec, 4).tolist() == [labels(0, [7] * 4), labels(1, [7] * 4)]
    print("first step: whole history filled with the first observation (not zeros)")


def test_rolling_order():
    rec = Recorder()
    p = HistoryPolicy(rec, k=4)
    for t in range(1, 7):  # steps 1..6
        p.act(make_obs(3, t))
    h = history(rec, 4)
    for i in range(3):
        assert h[i].tolist() == labels(i, [3, 4, 5, 6]), h[i]
    print(
        "rolling: after steps 1..6 with k=4 the history is [3, 4, 5, 6], "
        "oldest -> newest; drones never mix"
    )


def test_partial_reset():
    for env_ids in ([1], torch.tensor([1]), torch.tensor([False, True, False])):
        rec = Recorder()
        p = HistoryPolicy(rec, k=4)
        for t in range(1, 6):  # steps 1..5
            p.act(make_obs(3, t))
        p.reset(env_ids)
        p.act(make_obs(3, 100))  # drone 1 starts a new flight at "step 100"
        h = history(rec, 4)
        assert h[1].tolist() == labels(1, [100] * 4), (
            "a reset drone must forget its old flight"
        )
        assert h[0].tolist() == labels(0, [3, 4, 5, 100]), (
            "other drones must keep their history"
        )
        assert h[2].tolist() == labels(2, [3, 4, 5, 100])
        assert rec.resets[-1] is env_ids, (
            "the inner policy must be reset with the same env_ids"
        )
    print(
        "partial reset: only the listed drone is cleared "
        "(list, index tensor and bool mask all work)"
    )


def test_full_reset():
    rec = Recorder()
    p = HistoryPolicy(rec, k=3)
    for t in range(1, 5):
        p.act(make_obs(2, t))
    p.reset()  # env_ids=None -> all drones
    p.act(make_obs(2, 50))
    assert history(rec, 3).tolist() == [labels(0, [50] * 3), labels(1, [50] * 3)]
    assert rec.resets[-1] is None
    print("full reset: reset(None) clears every drone")


def test_edge_cases():
    p = HistoryPolicy(Recorder(), k=2)
    p.reset([0])  # reset before any act() must not crash
    p.act(make_obs(2, 1))
    p.act(make_obs(5, 1))  # batch size changed -> history reallocated, all fresh
    assert p.buf.shape == (5, 2, OBS_DIM)
    k1 = Recorder()
    HistoryPolicy(k1, k=1).act(make_obs(2, 9))  # k=1 is just the current observation
    assert k1.last_input.shape == (2, OBS_DIM)
    bad_calls = (
        lambda: HistoryPolicy(Recorder(), k=0),
        lambda: p.act(torch.zeros(5, OBS_DIM + 1)),
    )
    for bad in bad_calls:
        try:
            bad()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")
    print("edge cases: reset before act, batch-size change, k=1, bad k / bad obs width")


def test_registers_as_d2():
    p = HistoryPolicy(Recorder(), k=4)
    assert isinstance(p, Policy)
    try:
        register_policy("d2", p)
        assert "d2" in [d.name for d in available()]
    finally:
        DRONES["d2"].policy = None  # leave the drone registry as it was
    assert "d2" not in [d.name for d in available()]
    print("registry: register_policy('d2', HistoryPolicy(...)) accepted; restored")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("ALL HISTORY POLICY TESTS PASSED")
