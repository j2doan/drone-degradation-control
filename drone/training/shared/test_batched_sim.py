"""Self-test for training/shared/batched_sim.py (needs the MuJoCo venv).

Run: .venv-mujoco/Scripts/python training/shared/test_batched_sim.py (or with pytest)
"""

import math
import pathlib
import sys
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import pandas as pd
import torch
from core.drone_registry import OBS_NAMES

from training.d1_residual_ppo import rewards
from training.shared.batched_sim import (
    REWARD_NAMES,
    TRAIN_SEED_BASE,
    BatchedDroneSim,
)
from training.shared.check_batched_sim import compare

SEEDS = list(range(11))  # seed 0 healthy, seeds 1-10 faulted


def _mujoco_flights(seeds) -> dict:
    """{seed: DataFrame} of each seed's d0 flight in MuJoCo."""
    from core.drone_registry import DRONES
    from core.flight_setup import STATE_COLUMNS
    from simulators import mujoco_backend
    from simulators.test_mujoco_backend import make_args

    args = make_args()
    world = mujoco_backend.make_world(args, SimpleNamespace(viewer=None))
    flights = {}
    for s in seeds:
        flight = mujoco_backend.prepare_flight(args, world, s, DRONES["d0"])
        rows = list(mujoco_backend.fly(args, world, flight))
        flights[s] = pd.DataFrame(rows, columns=STATE_COLUMNS)
    return flights


def test_matches_mujoco():
    # zero correction = the PID drone: the same flights as MuJoCo's within a
    # centimetre and the same crashes (same routes, faults, motors and IMU noise)
    flights = _mujoco_flights(SEEDS)
    for r in compare(flights, "mujoco"):
        print(
            f"  seed {r['seed']:2d}: max position gap {r['max_gap_m'] * 1000:.1f} mm,"
            f" crashed {r['crashed']}"
        )
        assert r["ok"], r


def test_noisy_imu_matches_mujoco():
    # the noisy IMU the PID and the policy read is MuJoCo's, reading for reading
    flights = _mujoco_flights([2])
    sim = BatchedDroneSim(1, rewards=rewards, seeds=[2])
    for k in range(300):
        row = flights[2].iloc[k]
        mj_acc = [row[f"imu_lin_acc_noisy_{a}"] for a in "xyz"]
        mj_gyro = [row[f"imu_ang_vel_noisy_{a}"] for a in "xyz"]
        assert torch.allclose(
            sim.acc[0], torch.tensor(mj_acc, dtype=torch.float32), atol=0.02
        ), k
        assert torch.allclose(
            sim.gyro[0], torch.tensor(mj_gyro, dtype=torch.float32), atol=0.02
        ), k
        sim.step(torch.zeros(1, 4))


def test_shapes_and_restart():
    sim = BatchedDroneSim(6, rewards=rewards, seed=1)
    assert sim.obs.shape == (6, len(OBS_NAMES)) == (6, 23)
    assert (sim.flight_seed >= TRAIN_SEED_BASE).all(), "never an evaluation seed"
    for _ in range(50):
        obs, reward, crashed, timed_out = sim.step(torch.rand(6, 4) * 2 - 1)
    assert obs.shape == (6, 23) and reward.shape == crashed.shape == (6,)
    # drone 0 hits the ground, drone 1 runs out of time: both restart, the rest go on
    sim.pos[0, 2] = 0.1
    sim.run_steps[1] = sim.step_count[1] + 1
    seed0, seed1 = sim.flight_seed[0], sim.flight_seed[1]
    before = sim.step_count.clone()
    _, reward, crashed, timed_out = sim.step(torch.zeros(6, 4))
    assert crashed[0] and not timed_out[0] and reward[0] < rewards.CRASHING + 5
    assert timed_out[1] and not crashed[1]
    assert sim.step_count[0] == 0 and sim.step_count[1] == 0
    assert sim.flight_seed[0] != seed0 and sim.flight_seed[1] != seed1
    assert torch.equal(sim.step_count[2:], before[2:] + 1)
    assert (sim.pos[0, 2] >= 1.0) and torch.equal(sim.vel[0], torch.zeros(3))


def test_action_is_clipped():
    # a huge request is the same as +-1 (at most RESIDUAL_SCALE newtons per motor)
    a = BatchedDroneSim(1, rewards=rewards, seeds=[3])
    b = BatchedDroneSim(1, rewards=rewards, seeds=[3])
    for _ in range(100):
        a.step(torch.full((1, 4), 50.0))
        b.step(torch.ones(1, 4))
    assert torch.equal(a.pos, b.pos)


def test_late_to_b():
    # only LATE_TO_B counts: nothing while the target still moves or once the drone
    # has arrived; LATE_TO_B per step when the target waits at B and the drone is not
    # there
    only_late = SimpleNamespace(**dict.fromkeys(REWARD_NAMES, 0.0))
    only_late.LATE_TO_B = -1.0
    sim = BatchedDroneSim(1, rewards=only_late, seeds=[2])
    _, reward, _, _ = sim.step(torch.zeros(1, 4))
    assert reward.item() == 0.0, "target still moving"
    sim.step_count[0] = int(sim.route_travel[0] / 0.01) + 10
    sim.pos[0] = sim.route_goal[0] + torch.tensor([0.0, 0.0, 0.5])
    _, reward, _, _ = sim.step(torch.zeros(1, 4))
    assert reward.item() == -1.0, "late: 0.5 m from B after the target stopped"
    sim.pos[0], sim.vel[0] = sim.route_goal[0], 0.0
    _, reward, _, _ = sim.step(torch.zeros(1, 4))
    assert reward.item() == 0.0, "arrived"


def test_reward_weights_come_from_the_file():
    sim = BatchedDroneSim(1, rewards=rewards, seeds=[0])
    assert sim.reward_weights == {k: getattr(rewards, k) for k in REWARD_NAMES}


def test_healthy_fraction():
    sim = BatchedDroneSim(400, rewards=rewards, seed=2, healthy_frac=0.2)
    healthy = torch.isinf(sim.fault_onset).float().mean().item()
    assert 0.12 < healthy < 0.28, healthy
    lost = 1.0 - sim.fault_keep[~torch.isinf(sim.fault_onset)]
    assert lost.min() >= 0.10 - 1e-6 and lost.max() <= 0.50 + 1e-6
    assert math.isclose(sim.fault_keep[torch.isinf(sim.fault_onset)].min().item(), 1.0)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"[OK] {fn.__name__}")
    print(f"[OK] {len(tests)} tests passed")
