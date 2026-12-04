"""Plumbing check: does HistoryPolicy work inside the real flight loop?

D2 is registered as HistoryPolicy(k=4) around an inner policy that always outputs zero
corrections. A residual drone flies PID + correction, so with a zero correction D2 must
fly exactly like D0. Both fly the same seeded flights (same route, fault and IMU noise)
through the drone's own prepare_flight / fly code, and every logged value is compared
step by step.

It also checks the wrapper's contract with the real loop:
  - the observation arrives as (1, 23) and the inner policy sees (1, 92)
  - act() is called once per step and reset() once per flight
  - the first history of every flight is the first observation repeated (nothing
    carried over from the previous flight)

No training, no files written: results are printed only. MuJoCo and headless are the
defaults. Run (from the drone folder, with the MuJoCo venv):
    .venv-mujoco/bin/python training/d2_residual_ppo_memory/plumbing_check.py
    .venv-mujoco/bin/python training/d2_residual_ppo_memory/plumbing_check.py \
        --seeds 0 1 2
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

# MuJoCo without a viewer by default (the drone's parser reads --sim from sys.argv)
if "--sim" not in sys.argv and not any(a.startswith("--sim=") for a in sys.argv):
    sys.argv[1:1] = ["--sim", "mujoco"]
if "--headless" not in sys.argv:
    sys.argv.append("--headless")

import torch
from core import flight_setup as common
from core.drone_registry import DRONES, NUM_MOTORS, register_policy

from training.d2_residual_ppo_memory.history_policy import OBS_DIM, HistoryPolicy

K = 4


class ZeroInner:
    """Inner policy: zero correction; records its input on each flight's first step."""

    def __init__(self):
        self.acts, self.first_inputs, self._capture = 0, [], True

    def act(self, obs):
        assert obs.shape == (1, K * OBS_DIM), f"inner got {tuple(obs.shape)}"
        if self._capture:
            self.first_inputs.append(obs.clone())
            self._capture = False
        self.acts += 1
        return torch.zeros(obs.shape[0], NUM_MOTORS)

    def reset(self, env_ids=None):
        self._capture = True  # the next act() is the first step of a new flight


class CountingHistory(HistoryPolicy):
    """HistoryPolicy that counts calls and checks the observation shape it is sent."""

    def __init__(self, inner, k):
        super().__init__(inner, k=k)
        self.acts = self.resets = 0

    def act(self, obs):
        assert obs.shape == (1, OBS_DIM), f"flight loop sent {tuple(obs.shape)}"
        self.acts += 1
        return super().act(obs)

    def reset(self, env_ids=None):
        self.resets += 1
        super().reset(env_ids)


parser = common.build_parser(__doc__)
parser.add_argument(
    "--seeds",
    type=int,
    nargs="+",
    default=[0, 1, 2, 3],
    help="Seeds to fly (0 = healthy, >= 1 = random fault).",
)
args = common.parse_args(__doc__, parser)


def fly_rows(world, seed, drone):
    flight = common.prepare_flight(args, world, seed, drone)
    return flight, list(common.fly(args, world, flight))


def compare(rows_a, rows_b):
    """(same length?, largest absolute difference over every numeric logged value)."""
    if len(rows_a) != len(rows_b):
        return False, float("inf")
    worst = 0.0
    for ra, rb in zip(rows_a, rows_b, strict=True):
        for key, va in ra.items():
            vb = rb[key]
            if isinstance(va, (int, float)):
                worst = max(worst, abs(float(va) - float(vb)))
    return True, worst


def main():
    import pandas as pd
    from analysis.metrics import compute_metrics

    inner = ZeroInner()
    wrapper = CountingHistory(inner, k=K)
    register_policy("d2", wrapper)
    d0, d2 = DRONES["d0"], DRONES["d2"]
    all_ok = True
    try:
        with common.session(args) as physics_cfg:
            world = common.make_world(args, physics_cfg)
            print(
                f"[CHECK] sim={args.sim}  k={K}  seeds={args.seeds}  "
                "(D2 = HistoryPolicy around zero output)"
            )
            for seed in args.seeds:
                acts_before, resets_before = wrapper.acts, wrapper.resets
                _, rows0 = fly_rows(world, seed, d0)
                flight, rows2 = fly_rows(world, seed, d2)
                same_len, worst = compare(rows0, rows2)
                steps = len(rows2)
                acts = wrapper.acts - acts_before
                resets = wrapper.resets - resets_before
                calls_ok = acts == steps and resets == 1
                first = inner.first_inputs[-1].reshape(K, OBS_DIM)
                # all k rows = the flight's first observation
                fill_ok = bool((first == first[-1]).all())

                df = pd.DataFrame(rows2, columns=common.STATE_COLUMNS)
                m = compute_metrics(
                    df,
                    [float(v) for v in flight.path.start],
                    [float(v) for v in flight.path.goal],
                )
                outcome = (
                    f"CRASHED at {m['crash_t']:.2f} s"
                    if m["crashed"]
                    else f"final {m['final_dist_to_B']:.3f} m from B"
                )
                fault = flight.fault.to_dict() if flight.fault else None
                ok = same_len and worst == 0.0 and calls_ok and fill_ok
                all_ok &= ok
                print(f"[SEED {seed}] fault={fault}")
                print(
                    f"    steps d0={len(rows0)} d2={steps} | "
                    f"max |d2 - d0| over all logged values = {worst:.3g}"
                )
                print(
                    f"    act() calls={acts} (= steps: {acts == steps}) | "
                    f"reset() calls={resets} | "
                    f"first history = first obs repeated: {fill_ok}"
                )
                print(f"    outcome (both): {outcome}  ->  {'PASS' if ok else 'FAIL'}")
    finally:
        DRONES["d2"].policy = None  # leave the drone registry as it was

    print(
        "PLUMBING CHECK PASSED: zero-output D2 flies identically to D0"
        if all_ok
        else "PLUMBING CHECK FAILED"
    )
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
