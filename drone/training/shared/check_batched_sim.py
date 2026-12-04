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

Simulator-independent: reads the batch's CSVs, needs numpy + pandas + torch only.

Usage (from the drone folder):
    # the sample batches shipped in sample_run/
    python training/shared/check_batched_sim.py sample_run/mujoco
    python training/shared/check_batched_sim.py sample_run/isaac
    # or a new batch
    ./run.sh 03_fly_batch.py --sim mujoco --name mj1 --runs 10 --headless
    python training/shared/check_batched_sim.py data/mj1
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
from training.shared.batched_sim import BatchedDroneSim

POS_TOL = 0.01  # m, step by step against MuJoCo
CRASH_STEP_TOL = 2  # steps
FINAL_DIST_TOL = 0.05  # m, against Isaac
ALT_LOSS_TOL = 0.10  # m, against Isaac
CRASH_T_TOL = 0.5  # s, against Isaac


def fly_batched(seeds, steps) -> dict:
    """Zero-correction flights of these seeds: {seed: DataFrame like flight.csv}."""
    sim = BatchedDroneSim(len(seeds), rewards=rewards, seeds=seeds)
    zero = torch.zeros(len(seeds), sim.num_actions)
    log = {s: [] for s in seeds}
    for k in range(steps):
        pos, quat, (sp, _) = sim.pos.clone(), sim.quat.clone(), sim._targets()
        t = k * SIM_DT
        sim.step(zero)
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


def compare(reference: dict, sim_name: str) -> list:
    """reference = {seed: d0 DataFrame}; returns one result dict per seed."""
    seeds = sorted(reference)
    ours = fly_batched(seeds, max(len(df) for df in reference.values()))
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
        if sim_name == "mujoco":
            # compare up to the first crash (afterwards the wreck's motion is noise)
            end = len(ref)
            if m_ref["crashed"]:
                end = round(m_ref["crash_t"] / SIM_DT)
            cols = [f"pos_{a}" for a in "xyz"]
            gap = np.linalg.norm(
                ref[cols].to_numpy()[:end] - mine[cols].to_numpy()[:end], axis=1
            ).max()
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
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    batch = pathlib.Path(sys.argv[1])
    sim_name = json.loads((batch / "manifest.json").read_text())["sim"]
    reference = {
        int(p.parent.parent.name.removeprefix("seed")): pd.read_csv(p)
        for p in sorted(batch.glob("seed*/d0/flight.csv"))
    }
    if not reference:
        raise SystemExit(f"[ERROR] no seed*/d0/flight.csv in {batch}")
    results = compare(reference, sim_name)
    print(
        f"[CHECK] batched simulator vs {sim_name} batch {batch} (d0, zero correction)"
    )
    for r in results:
        crash = "crash" if r["crashed"] else "ok   "
        if sim_name == "mujoco":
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
        same = "same" if r["crashed"] == r["ours_crashed"] else "DIFFERENT"
        verdict = "PASS" if r["ok"] else "FAIL"
        print(f"  seed {r['seed']:3d}: {crash} ({same} outcome), {detail} -> {verdict}")
    passed = all(r["ok"] for r in results)
    print(f"[RESULT] {sum(r['ok'] for r in results)}/{len(results)} seeds pass")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
