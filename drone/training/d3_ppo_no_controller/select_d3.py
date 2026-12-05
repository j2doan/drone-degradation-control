"""Pick the shipped D3 policy from trainings that differ only in their PPO seed.

D1's rule (training/d1_residual_ppo/select_d1.py, selection_weights.py): drop the
policies whose crash rate on survivable faults is above CRASH_GATE or whose no-arrival
rate (survivable faults flown without a crash but never within 0.10 m of B) is above
ARRIVAL_GATE, then take the lowest score S; a tie goes to the lower crash rate. S
compares time to reach B,
recovery time, largest tilt and motor jitter with a reference, here the shipped D1 on
the same validation flights: S = 1.0 is as good as D1, lower is better.

Every run must have flown the validation seeds first (evaluate_d3.py), and its flights
must be verified: their metrics.json names the sha256 of data/d3/<run>/policy.pt as it
is now, and their summary.csv holds exactly the validation seeds. The D0 and D1
flights must match their baseline.json in the same way. Prints one row per run and
their mean and standard deviation, and writes data/d3/selection.md and
selection.json. --install copies the chosen policy to
training/d3_ppo_no_controller/policy.pt (the file to give 03_fly_batch.py as --d3),
its last checkpoint to model.pt and its settings, validation metrics and sha256 to
policy_config.json.

Usage (from the drone folder; .venv-mujoco/Scripts/python on Windows):
    .venv-mujoco/bin/python training/d3_ppo_no_controller/evaluate_d3.py \\
        data/d3/run_s0/policy.pt data/d3/run_s1/policy.pt
    .venv-mujoco/bin/python training/d3_ppo_no_controller/select_d3.py \\
        --runs run_s0 run_s1 --install
"""

import argparse
import json
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import numpy as np
import pandas as pd

from training.d1_residual_ppo import selection_weights
from training.d1_residual_ppo.results_table import score
from training.d3_ppo_no_controller import evaluate_d3
from training.d3_ppo_no_controller.evaluate_d3 import (
    BASELINES,
    EVAL,
    baseline_state,
    fingerprint,
    metrics_of,
    policy_state,
    seeds_of,
)

DRONE_DIR = pathlib.Path(__file__).resolve().parents[2]
D3_DIR = DRONE_DIR / "data" / "d3"
SHIPPED = DRONE_DIR / "training" / "d3_ppo_no_controller"
SHOWN = [
    "crash_rate",
    "no_arrival_rate",
    "S",
    "duration_s",
    "recovery_s",
    "alt_loss_m",
    "max_tilt_deg",
    "smoothness",
    "final_dist_m",
]


def passes(row: dict) -> bool:
    """Within both gates: the crash rate and the no-arrival rate."""
    return (
        row["crash_rate"] <= selection_weights.CRASH_GATE
        and row["no_arrival_rate"] <= selection_weights.ARRIVAL_GATE
    )


def choose(rows: list) -> dict | None:
    """rows = [{"run", "crash_rate", "no_arrival_rate", "S", ...}]; the row D1's rule
    picks, or None."""
    passed = [r for r in rows if passes(r)]
    return min(passed, key=lambda r: (r["S"], r["crash_rate"])) if passed else None


def no_nan(d: dict) -> dict:
    """The dict with NaN as None, so it is valid JSON."""
    return {
        k: None if isinstance(v, float) and np.isnan(v) else v for k, v in d.items()
    }


WHY = {  # evaluate_d3.stored_state: why a run's stored flights cannot be scored
    "none": "has not flown the validation seeds yet",
    "other": "its validation flights were made by another policy file than {}",
    "other seeds": "its validation flights are not exactly the validation seeds",
    "unverified": "nothing shows that {} flew its validation flights",
}


def verified_runs(runs, root: pathlib.Path) -> dict:
    """{run: sha256 of data/d3/<run>/policy.pt}, after checking that each run's
    validation flights in `root` were flown by that file on exactly the validation
    seeds, and that the D0 and D1 flights match their baseline.json. Refuses
    otherwise."""
    seeds = seeds_of("validation")
    state = baseline_state(root / BASELINES, "validation", seeds)
    if state != "verified":
        raise SystemExit(
            f"[ERROR] the D0 and D1 flights in {root / BASELINES} are {state!r}, not "
            f"verified against {evaluate_d3.D1_SHIPPED}: fly them again "
            "with evaluate_d3.py"
        )
    shas = {}
    for run in runs:
        policy = D3_DIR / run / "policy.pt"
        if not policy.is_file():
            raise SystemExit(f"[ERROR] no file {policy}")
        state = policy_state(root / run, policy, seeds)
        if state != "verified":
            raise SystemExit(
                f"[ERROR] {run}: {WHY[state].format(policy)}. "
                "Fly it with evaluate_d3.py first."
            )
        shas[run] = fingerprint(policy)
    return shas


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", nargs="+", required=True, help="data/d3/<run> names.")
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    root = EVAL / "validation"
    shas = verified_runs(args.runs, root)
    both = pd.read_csv(root / BASELINES / "summary.csv")
    ref = {d: metrics_of(both[both["drone"] == d], "validation") for d in ("d0", "d1")}
    rows = []
    for run in args.runs:
        m = metrics_of(pd.read_csv(root / run / "summary.csv"), "validation")
        s = float(score(m, ref["d1"], selection_weights))
        rows.append({"run": run, **m, "S": s})
    chosen = choose(rows)

    table = pd.DataFrame(rows).set_index("run")[SHOWN]
    for name, m in (("D0 (PID)", ref["d0"]), ("D1 (shipped)", ref["d1"])):
        s = float(score(m, ref["d1"], selection_weights))
        table.loc[name] = [s if k == "S" else m[k] for k in SHOWN]
    runs = table.loc[args.runs]
    table.loc["D3 mean"], table.loc["D3 std"] = runs.mean(), runs.std(ddof=1)
    lines = [
        "# D3 selection on the validation seeds (MuJoCo)",
        "",
        (
            "Gates: crash rate on survivable faults <= "
            f"{selection_weights.CRASH_GATE:.0%} and no-arrival rate <= "
            f"{selection_weights.ARRIVAL_GATE:.0%}; "
            "then the lowest S (1.0 = the shipped D1 on the same flights)."
        ),
        "",
        "| | " + " | ".join(SHOWN) + " |",
        "|---|" + "---|" * len(SHOWN),
    ]
    for name, r in table.iterrows():
        cells = [f"{r[k]:.1%}" if k.endswith("_rate") else f"{r[k]:.3f}" for k in SHOWN]
        mark = " (chosen)" if chosen and name == chosen["run"] else ""
        lines.append(f"| {name}{mark} | " + " | ".join(cells) + " |")
    within = sum(passes(r) for r in rows)
    lines += ["", f"Trainings within both gates: {within} of {len(rows)}."]
    lines += [f"Chosen: {chosen['run'] if chosen else 'none'}.", ""]
    text = "\n".join(lines)
    print(text)
    (D3_DIR / "selection.md").write_text(text)
    record = {
        "runs": [no_nan(r) for r in rows],
        "chosen": None if chosen is None else no_nan(chosen),
        "reference": {k: no_nan(v) for k, v in ref.items()},
        "policy_sha256": shas,  # of each run's policy.pt, checked against its flights
    }
    (D3_DIR / "selection.json").write_text(json.dumps(record, indent=1))
    if args.install:
        if chosen is None:
            raise SystemExit(
                "[ERROR] no training is within the gates: nothing to install"
            )
        run = D3_DIR / chosen["run"]
        sha = shas[chosen["run"]]  # the file its validation flights were flown with
        new = SHIPPED / "policy.pt.new"  # checked before it replaces the shipped one
        shutil.copyfile(run / "policy.pt", new)
        if fingerprint(new) != sha:
            new.unlink()
            raise SystemExit(
                f"[ERROR] {run / 'policy.pt'} is not the file that flew the "
                f"validation seeds (sha256 {sha}): nothing installed"
            )
        new.replace(SHIPPED / "policy.pt")
        # the checkpoint too: to save the policy again with another torch version
        # (training/shared/ppo.export_checkpoint) or to train on (train_d3.py --resume)
        last = max(run.glob("model_*.pt"), key=lambda f: int(f.stem.split("_")[1]))
        shutil.copyfile(last, SHIPPED / "model.pt")
        config = json.loads((run / "config.json").read_text())
        config["validation"] = no_nan(chosen)
        config["policy_sha256"] = sha
        (SHIPPED / "policy_config.json").write_text(json.dumps(config, indent=2))
        print(f"[RESULT] installed {chosen['run']} -> {SHIPPED / 'policy.pt'}")


if __name__ == "__main__":
    main()
