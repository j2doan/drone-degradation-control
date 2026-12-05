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
from training.d3_ppo_no_controller import rewards as d3_rewards
from training.shared.batched_sim import (
    D3_REWARD_NAMES,
    LOST_DIST,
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


# ---- D3: mode "replace", the policy commands the motors itself
def test_replace_commands_the_motors():
    # action 0 is 3 N on every motor, +-1 are 0 and 6 N; nothing comes from the PID
    sim = BatchedDroneSim(3, rewards=d3_rewards, seeds=[0, 1, 2], mode="replace")
    assert sim.reward_weights == {k: getattr(d3_rewards, k) for k in D3_REWARD_NAMES}
    action = torch.tensor([[0.0] * 4, [1.0] * 4, [-1.0, -1.0, 1.0, 50.0]])
    obs, *_ = sim.step(action)
    expected = torch.tensor([[3.0] * 4, [6.0] * 4, [0.0, 0.0, 6.0, 6.0]])
    assert torch.equal(sim.thrust_cmd, expected)
    assert torch.equal(sim.last_thrust, expected)
    assert obs.shape == (3, len(OBS_NAMES)) and torch.equal(obs[:, -4:], expected)


def test_replace_hover_thrust_is_the_weight():
    # 3.04 N per motor carries the drone: once the motors have spun up, they deliver
    # its weight, and the IMU reads 1 g along body z
    sim = BatchedDroneSim(1, rewards=d3_rewards, seeds=[0], mode="replace")
    hover = torch.full((1, 4), 1.24 * 9.81 / 4 / 3.0 - 1.0)
    for _ in range(100):
        sim.step(hover)
    assert math.isclose(sim.prev_applied.sum().item(), 1.24 * 9.81, abs_tol=1e-3)
    assert math.isclose(sim.clean_imu()[0][0, 2].item(), 9.81, abs_tol=1e-3)


def test_replace_lost_drone_ends_as_a_crash():
    sim = BatchedDroneSim(2, rewards=d3_rewards, seed=3, mode="replace")
    sim.step(torch.zeros(2, 4))
    sim.pos[0] += torch.tensor([LOST_DIST + 0.5, 0.0, 0.0])
    _, reward, crashed, timed_out = sim.step(torch.zeros(2, 4))
    assert crashed[0] and not crashed[1] and not timed_out.any()
    assert reward[0] < d3_rewards.CRASHING and sim.step_count[0] == 0
    # the residual drones have a PID and keep the original crash rule
    pid = BatchedDroneSim(1, rewards=rewards, seed=3)
    pid.step(torch.zeros(1, 4))
    pid.pos[0] += torch.tensor([LOST_DIST + 0.5, 0.0, 0.0])
    assert not pid.step(torch.zeros(1, 4))[2][0]


def test_replace_command_change():
    # only COMMAND_CHANGE counts: nothing on a flight's first step, then the squared
    # change of the four capped commands in newtons
    only_change = SimpleNamespace(**dict.fromkeys(D3_REWARD_NAMES, 0.0))
    only_change.COMMAND_CHANGE = -1.0
    sim = BatchedDroneSim(1, rewards=only_change, seeds=[0], mode="replace")
    _, reward, _, _ = sim.step(torch.zeros(1, 4))
    assert reward.item() == 0.0, "first step: no previous command"
    _, reward, _, _ = sim.step(torch.zeros(1, 4))
    assert reward.item() == 0.0, "same command"
    _, reward, _, _ = sim.step(torch.tensor([[0.5, 0.0, 0.0, 50.0]]))
    assert math.isclose(reward.item(), -(1.5**2 + 3.0**2)), reward.item()


# what a replace-mode drone needs to step exactly like the PID drone from here on
REPLAY_STATE = (
    "pos",
    "vel",
    "quat",
    "ang_vel",
    "prev_applied",
    "prev_ang_vel",
    "last_thrust",
    "acc",
    "gyro",
)
# 0 is healthy; seed 3's fault starts at 12 s; D0 crashes on seeds 1 and 5
REPLAY_SEEDS = [0, 1, 2, 3, 5]
REPLAY_TOL = 1e-4  # largest one-step gap allowed (measured: about 2e-6)
NO_FAULT_GAP = 1e-3  # m/s; with the fault removed every faulted seed is off by more


def _replay_gaps(remove_fault: bool) -> dict:
    """Replay D0's capped motor commands as D3 actions, one step at a time.

    Both drones fly each seed until its run ends. After every step D0's state is
    copied into the replace-mode simulator, so each step starts from the same state
    and only that step is compared. Returns {name: (seeds,) worst one-step gap} up
    to D0's crash on that seed (afterwards the wreck's motion is noise).
    remove_fault: take the fault out of the replace-mode simulator only.
    """
    n = len(REPLAY_SEEDS)
    pid = BatchedDroneSim(n, rewards=rewards, seeds=REPLAY_SEEDS)
    d3 = BatchedDroneSim(n, rewards=d3_rewards, seeds=REPLAY_SEEDS, mode="replace")
    if remove_fault:
        d3.fault_keep[:] = 1.0
    names = ("command", "applied", "pos", "vel", "quat", "ang_vel", "obs")
    worst = {k: torch.zeros(n) for k in names}
    live = torch.ones(n, dtype=torch.bool)
    for k in range(int(pid.run_steps.max())):
        live &= k < pid.run_steps
        _, _, crashed, _ = pid.step(torch.zeros(n, 4))
        live &= ~crashed
        # action_to_thrust: -1..1 -> 0..6 N, so a command c [N] is the action c/3 - 1
        d3.step(pid.last_thrust / 3.0 - 1.0)
        pairs = {
            "command": (d3.thrust_cmd, pid.last_thrust),
            "applied": (d3.prev_applied, pid.prev_applied),
            "pos": (d3.pos, pid.pos),
            "vel": (d3.vel, pid.vel),
            "quat": (d3.quat, pid.quat),
            "ang_vel": (d3.ang_vel, pid.ang_vel),
            "obs": (d3.obs, pid.obs),
        }
        for name, (a, b) in pairs.items():
            gap = (a - b).abs().amax(dim=1)
            worst[name] = torch.where(live, worst[name].maximum(gap), worst[name])
        for name in REPLAY_STATE:
            setattr(d3, name, getattr(pid, name).clone())
        d3.motors.thrust = pid.motors.thrust.clone()
    return worst


def test_replace_mode_is_the_same_plant():
    # D3's simulator runs the same physics as the PID drone's, which test_matches_mujoco
    # ties to MuJoCo: D0's motor commands given as D3 actions give the same step,
    # fault included. One step at a time, so a closed loop cannot amplify the float
    # rounding.
    worst = _replay_gaps(remove_fault=False)
    for name, gap in worst.items():
        print(f"  {name:8s} worst one-step gap {gap.max().item():.1e}")
        assert (gap < REPLAY_TOL).all(), (name, gap)
    # the same comparison can fail: with the fault removed from the replace-mode
    # simulator, every faulted seed is off, and the healthy seed 0 is not
    vel = _replay_gaps(remove_fault=True)["vel"]
    print(f"  fault removed: velocity gap per seed {[f'{v:.1e}' for v in vel]}")
    assert vel[0] < REPLAY_TOL, vel
    assert (vel[1:] > NO_FAULT_GAP).all(), vel


def test_replace_restart_starts_clean():
    # random flights, mode "replace": a drone that crashes or runs out of time starts a
    # new training flight with no previous command, and its first step after the
    # restart pays no COMMAND_CHANGE
    only_change = SimpleNamespace(**dict.fromkeys(D3_REWARD_NAMES, 0.0))
    only_change.COMMAND_CHANGE = -1.0
    sim = BatchedDroneSim(3, rewards=only_change, seed=4, mode="replace")
    for _ in range(20):
        sim.step(torch.full((3, 4), 0.5))  # 4.5 N on every motor
    seeds = sim.flight_seed.copy()
    sim.pos[0] += torch.tensor([LOST_DIST + 0.5, 0.0, 0.0])  # drone 0 is lost
    sim.run_steps[1] = sim.step_count[1] + 1  # drone 1 runs out of time
    obs, _, crashed, timed_out = sim.step(torch.full((3, 4), 0.5))
    assert crashed[0] and timed_out[1] and not (crashed[2] or timed_out[2])
    assert torch.equal(sim.step_count, torch.tensor([0, 0, 21]))
    assert torch.equal(sim.last_thrust[:2], torch.zeros(2, 4))
    assert torch.equal(obs[:2, -4:], torch.zeros(2, 4))
    assert (sim.flight_seed[:2] >= TRAIN_SEED_BASE).all()
    assert (sim.flight_seed[:2] != seeds[:2]).all() and sim.flight_seed[2] == seeds[2]
    # 1.5 N now: drone 2 pays for the 3 N change on each motor, the restarted drones
    # pay nothing (not 4 x 1.5^2 from 0 N, not 4 x 3^2 from the previous flight)
    _, reward, _, _ = sim.step(torch.full((3, 4), -0.5))
    assert reward[0] == reward[1] == 0.0, reward
    assert math.isclose(reward[2].item(), -4 * 3.0**2), reward


def test_replace_fixed_seed_crash_is_kept():
    # fixed seeds, mode "replace": a crashed drone is never restarted; it is reported
    # as crashed on every later step and its state stays finite. The drones turn their
    # motors off and fall. Not covered: crashed is the crash rule on the current state,
    # so a wreck that tumbles back through upright is not reported in that step, and
    # under a constant full torque its spin grows until the state is NaN (about 5 s).
    sim = BatchedDroneSim(3, rewards=d3_rewards, seeds=[1, 2, 5], mode="replace")
    seeds = sim.flight_seed.copy()
    first = [None] * 3
    for k in range(1500):
        obs, _, crashed, _ = sim.step(torch.full((3, 4), -1.0))
        for i in range(3):
            if first[i] is None and crashed[i]:
                first[i] = k
            assert first[i] is None or crashed[i], (i, k)
        assert torch.equal(sim.step_count, torch.full((3,), k + 1))
    assert None not in first and max(first) < 200, first
    assert (sim.flight_seed == seeds).all()
    for t in (obs, sim.pos, sim.vel, sim.quat, sim.ang_vel, sim.prev_applied):
        assert torch.isfinite(t).all(), t


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"[OK] {fn.__name__}")
    print(f"[OK] {len(tests)} tests passed")
