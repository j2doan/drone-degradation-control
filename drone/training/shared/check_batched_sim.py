"""Check the batched simulator against a MuJoCo or Isaac batch of the same seeds.

Flies every seed of a 03_fly_batch.py batch in the batched simulator with zero
correction (that is the PID drone, d0) and compares it with the batch's d0 flights.
  MuJoCo batch (the same routes, faults, motors and IMU noise per seed): step by
      step. Positions within 1 cm and the same crash step (+-2 steps).
  Isaac batch (PhysX contact and integration; Isaac draws its motor parameters
      without a seed): flight results only. The same crash or no crash; flights that
      land: final distance to B within 0.05 m, deepest altitude loss after the fault
      within 0.1 m; flights that crash: crash times within 0.5 s.
Prints one line per seed and PASS or FAIL; the exit code is 0 only if all pass.

--drone d1 or d3 with --policy checks a learned drone: the policy flies the batch's
seeds in the batched simulator and is compared with the batch's flights of that drone
(flown with the same policy.pt). A learned drone reacts to every small difference
between the simulators (MuJoCo's RK4 step against our Euler step), so its flights are
compared on their results (the Isaac rule) for MuJoCo batches too.
What this comparison can and cannot show (measured with a trained D3 on 13 MuJoCo
seeds; the correct simulator passed 12 of them):
  It catches gross errors: with the accelerometer reading 0, or with the policy not
      seeing its last motor commands, 1 and 0 of 13 seeds pass.
  It is lenient: with the fault removed from the batched simulator, 9 of 13 seeds
      still pass, because the learned drone handles mild faults either way.
  A stricter closed-loop rule does not work either: the mean motor-command gap of the
      correct simulator reaches 0.35 N on one seed of the shipped D3, more than
      several broken simulators give on other seeds.
So it does not show that the batched simulator is right. The physics of both training
modes is checked strictly elsewhere: the d0 comparison above ties residual mode (D1) to
MuJoCo step by step, and test_replace_mode_is_the_same_plant in test_batched_sim.py
shows that replace mode (D3) runs the same physics, one step at a time. For learned
drones the largest position gap (MuJoCo batches) and the mean motor-command gap per
seed (thrust_cmd, up to the batch flight's crash) are printed as information only.

Simulator-independent: reads the batch's CSVs, needs numpy + pandas + torch only.

Usage (from the drone folder):
    # the sample batches shipped in sample_run/
    python training/shared/check_batched_sim.py sample_run/mujoco
    python training/shared/check_batched_sim.py sample_run/isaac
    # or a new batch
    ./run.sh 03_fly_batch.py --sim mujoco --name mj1 --runs 10 --headless
    python training/shared/check_batched_sim.py data/mj1
    # a trained D3 against its own MuJoCo flights
    ./run.sh 03_fly_batch.py --sim mujoco --name d3_mj --runs 10 --headless \
        --d3 data/d3/<name>/policy.pt
    python training/shared/check_batched_sim.py data/d3_mj --drone d3 \
        --policy data/d3/<name>/policy.pt
"""

import json
import pathlib
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import numpy as np
import pandas as pd
import torch
from analysis.metrics import compute_metrics
from core.flight_setup import SIM_DT

from training.d1_residual_ppo import rewards
from training.d3_ppo_no_controller import rewards as d3_rewards
from training.shared.batched_sim import BatchedDroneSim
from training.shared.load_policy import TorchScriptPolicy

POS_TOL = 0.01  # m, step by step against MuJoCo
CRASH_STEP_TOL = 2  # steps
FINAL_DIST_TOL = 0.05  # m, against Isaac
ALT_LOSS_TOL = 0.10  # m, against Isaac
CRASH_T_TOL = 0.5  # s, against Isaac


def fly_batched(seeds, steps, policy=None, mode="residual") -> dict:
    """Flights of these seeds in the batched simulator: {seed: DataFrame like
    flight.csv}. Without a policy: zero correction (the PID drone). With one (a
    policy.pt path): that policy's actions, as a correction or, with mode="replace",
    as D3's motor commands."""
    sim = BatchedDroneSim(
        len(seeds),
        rewards=rewards if mode == "residual" else d3_rewards,
        seeds=seeds,
        mode=mode,
    )
    net = None if policy is None else TorchScriptPolicy(policy)
    zero = torch.zeros(len(seeds), sim.num_actions)
    log = {s: [] for s in seeds}
    for k in range(steps):
        pos, quat, (sp, _) = sim.pos.clone(), sim.quat.clone(), sim._targets()
        t = k * SIM_DT
        sim.step(zero if net is None else net.act(sim.obs))
        for i, s in enumerate(seeds):
            row = {"t": t}
            row.update({f"pos_{a}": float(pos[i, j]) for j, a in enumerate("xyz")})
            row.update({f"quat_{a}": float(quat[i, j]) for j, a in enumerate("xyzw")})
            row.update({f"setpoint_{a}": float(sp[i, j]) for j, a in enumerate("xyz")})
            row.update(
                {f"thrust_cmd_{m}": float(sim.thrust_cmd[i, m]) for m in range(4)}
            )
            row["fault_active"] = int(t >= float(sim.fault_onset[i]))
            row["fault_motor"] = int(sim.fault_motor[i])
            row["fault_loss"] = 1.0 - float(sim.fault_keep[i])
            log[s].append(row)
    return {s: pd.DataFrame(rows) for s, rows in log.items()}


def compare(reference: dict, sim_name: str, policy=None, mode="residual") -> list:
    """reference = {seed: DataFrame of the drone's flight}; returns one result dict
    per seed. Without a policy the drone is d0."""
    seeds = sorted(reference)
    steps = max(len(df) for df in reference.values())
    ours = fly_batched(seeds, steps, policy, mode)
    results = []
    for s in seeds:
        ref = reference[s]
        mine = ours[s].iloc[: len(ref)]
        m_ref, m_mine = compute_metrics(ref), compute_metrics(mine)
        same_crash = m_ref["crashed"] == m_mine["crashed"]
        res = {
            "seed": s,
            "crashed": m_ref["crashed"],
            "ours_crashed": m_mine["crashed"],
        }
        # compare up to the first crash (afterwards the wreck's motion is noise)
        end = len(ref)
        if m_ref["crashed"]:
            end = round(m_ref["crash_t"] / SIM_DT)
        if policy is not None:
            # information only: mean |motor command gap| [N] over steps and motors
            cmd = [f"thrust_cmd_{m}" for m in range(4)]
            res["cmd_gap_n"] = float(
                np.abs(ref[cmd].to_numpy()[:end] - mine[cmd].to_numpy()[:end]).mean()
            )
        if sim_name == "mujoco":
            cols = [f"pos_{a}" for a in "xyz"]
            gap = np.linalg.norm(
                ref[cols].to_numpy()[:end] - mine[cols].to_numpy()[:end], axis=1
            ).max()
            res.update(max_gap_m=gap)
        if sim_name == "mujoco" and policy is None:
            crash_steps = (
                abs(m_ref["crash_t"] - m_mine["crash_t"]) / SIM_DT
                if m_ref["crashed"] and m_mine["crashed"]
                else 0.0
            )
            res.update(max_gap_m=gap, crash_step_gap=crash_steps)
            res["ok"] = same_crash and gap < POS_TOL and crash_steps <= CRASH_STEP_TOL
        elif m_ref["crashed"] and m_mine["crashed"]:
            # after a crash the wreck's height means nothing (no ground in ours)
            d_crash = abs(m_ref["crash_t"] - m_mine["crash_t"])
            res.update(crash_t_gap=d_crash)
            res["ok"] = d_crash < CRASH_T_TOL
        else:
            d_final = abs(
                np.nan_to_num(m_ref["final_dist_to_B"])
                - np.nan_to_num(m_mine["final_dist_to_B"])
            )
            d_alt = abs(
                np.nan_to_num(m_ref["max_alt_loss_after_fault"])
                - np.nan_to_num(m_mine["max_alt_loss_after_fault"])
            )
            res.update(final_dist_gap=d_final, alt_loss_gap=d_alt)
            res["ok"] = same_crash and d_final < FINAL_DIST_TOL and d_alt < ALT_LOSS_TOL
        results.append(res)
    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("batch", help="A 03_fly_batch.py output folder.")
    parser.add_argument("--drone", default="d0", choices=["d0", "d1", "d3"])
    parser.add_argument("--policy", help="The policy.pt the batch's d1 or d3 flew.")
    args = parser.parse_args()
    if (args.drone == "d0") != (args.policy is None):
        parser.error("--policy goes with --drone d1 or d3, and only with them")
    batch = pathlib.Path(args.batch)
    sim_name = json.loads((batch / "manifest.json").read_text())["sim"]
    reference = {
        int(p.parent.parent.name.removeprefix("seed")): pd.read_csv(p)
        for p in sorted(batch.glob(f"seed*/{args.drone}/flight.csv"))
    }
    if not reference:
        raise SystemExit(f"[ERROR] no seed*/{args.drone}/flight.csv in {batch}")
    mode = "replace" if args.drone == "d3" else "residual"
    results = compare(reference, sim_name, args.policy, mode)
    flown = "zero correction" if args.policy is None else args.policy
    print(
        f"[CHECK] batched simulator vs {sim_name} batch {batch} ({args.drone}, {flown})"
    )
    if args.policy is not None:
        print("  (position and motor command gaps: information only, not in the rule)")
    for r in results:
        crash = "crash" if r["crashed"] else "ok   "
        if "crash_step_gap" in r:
            detail = (
                f"max position gap {r['max_gap_m'] * 1000:5.1f} mm, "
                f"crash steps apart {r['crash_step_gap']:.0f}"
            )
        elif "crash_t_gap" in r:
            detail = f"crash times {r['crash_t_gap']:.2f} s apart"
        else:
            detail = (
                f"final distance gap {r['final_dist_gap']:.3f} m, "
                f"altitude loss gap {r['alt_loss_gap']:.3f} m"
            )
        if "max_gap_m" in r and "crash_step_gap" not in r:
            detail += f", max position gap {r['max_gap_m'] * 1000:.1f} mm"
        if "cmd_gap_n" in r:
            detail += f", motor command gap {r['cmd_gap_n']:.3f} N"
        same = "same" if r["crashed"] == r["ours_crashed"] else "DIFFERENT"
        verdict = "PASS" if r["ok"] else "FAIL"
        print(f"  seed {r['seed']:3d}: {crash} ({same} outcome), {detail} -> {verdict}")
    passed = all(r["ok"] for r in results)
    print(f"[RESULT] {sum(r['ok'] for r in results)}/{len(results)} seeds pass")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
