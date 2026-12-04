"""Pick the shipped D1 policy from the confirmed weight sets (tune_d1.py --confirm).

Rule: drop the weight sets whose mean crash rate is above CRASH_GATE or whose mean
no-arrival rate is above ARRIVAL_GATE, then take the lowest score S, recomputed from
the mean metrics with the current selection_weights.py (editing the weights re-ranks
without retraining). A tie goes to the lower crash rate. The pick is repeated with each
weight doubled alone. The shipped policy is the chosen set's rep with the lowest
per-rep S among those within both gates. The metrics are read from the saved
validation flights (data/d1/selection_val/). Writes data/d1/selection/selection.md.

--test flies the chosen set's policies and D0 once on the test seeds and appends the
results (D1 in data/d1/selection_test/, D0 in data/d0/selection_test/). The test seeds
are used once: it refuses to run when data/d1/selection_test/ exists, unless --force.
Without --test, the table of an earlier test flight is rebuilt from its saved flights.

Usage (from the drone folder):
    .venv-mujoco/Scripts/python.exe training/d1_residual_ppo/select_d1.py
    # the one flight of the test seeds
    .venv-mujoco/Scripts/python.exe training/d1_residual_ppo/select_d1.py --test
"""

import argparse
import json
import pathlib
import sys
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import numpy as np

from training.d1_residual_ppo import selection_weights
from training.d1_residual_ppo.results_table import score
from training.d1_residual_ppo.tune_d1 import (
    DRONE_DIR,
    SEL,
    SPACE,
    STUDY_NAME,
    finish_eval,
    make_study,
    mean_metrics,
    metrics_of,
    seed_lists,
    start_eval,
    weights,
)

METRICS = [
    "crash_rate",
    "no_arrival_rate",
    "duration_s",
    "recovery_s",
    "max_tilt_deg",
    "smoothness",
    "final_dist_m",
    "alt_loss_m",
    "max_dev_m",
]
GATE = selection_weights.CRASH_GATE
ARRIVAL_GATE = selection_weights.ARRIVAL_GATE


def passes(m):
    """Within both gates: the crash rate and the no-arrival rate."""
    return m["crash_rate"] <= GATE and m["no_arrival_rate"] <= ARRIVAL_GATE


def saved_metrics(trial, rep):
    """Metrics of one trained policy from its saved validation flights."""
    name = f"model{int(trial):03d}_rep{rep}"
    return metrics_of(
        DRONE_DIR / "data" / "d1" / "selection_val" / name / "summary.csv"
    )


def pick(sets, ref, w):
    """(chosen set, gates passed) under weights w; each set gets its 'S' updated."""
    for c in sets:
        c["S"] = float(score(c["mean"], ref, w))
    ok = [c for c in sets if passes(c["mean"])]
    pool = ok or sets
    key = (lambda c: (c["S"], c["crash_rate"])) if ok else (lambda c: c["crash_rate"])
    return min(pool, key=key), bool(ok)


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(lines)


def f(x):
    return f"{x:.4g}"


def pm(values):
    return f"{np.mean(values):.4g} ± {np.std(values):.2g}"


def rewards_str(r):
    return ", ".join(f"{k}={v:.4g}" for k, v in r.items())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--test_limit", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()
    test_dir = DRONE_DIR / "data" / "d1" / "selection_test"
    if args.test and test_dir.exists() and not args.force:
        sys.exit(f"{test_dir} exists: the test seeds were already flown (--force)")

    sets = json.loads((SEL / "confirmed.json").read_text())
    for c in sets:
        c["per_seed"] = {k: saved_metrics(c["trial"], k) for k in c["per_seed"]}
        c["mean"] = mean_metrics(list(c["per_seed"].values()))
        c["crash_rate"] = c["mean"]["crash_rate"]
    study = make_study()
    ref = study.user_attrs["reference"]
    w = weights()
    best, passed = pick(sets, ref, w)
    shipped_s = {}
    for k, m in best["per_seed"].items():
        shipped_s[k] = float(score(m, ref, w))
    seeds_ok = [k for k, m in best["per_seed"].items() if passes(m)]
    if seeds_ok:
        seed = min(seeds_ok, key=lambda k: shipped_s[k])
    else:
        seed = min(best["per_seed"], key=lambda k: best["per_seed"][k]["crash_rate"])
    policy = f"data/d1/selection_train/model{best['trial']:03d}_rep{seed}/policy.pt"

    sens = []
    for name in [k for k in vars(w) if k.startswith("W_")]:
        w2 = types.SimpleNamespace(**{**vars(w), name: 2 * getattr(w, name)})
        other, _ = pick([dict(c) for c in sets], ref, w2)
        sens.append((name, other["trial"], other["trial"] != best["trial"]))
    pick(sets, ref, w)  # restore S for the current weights

    val, test = seed_lists()
    n_trials = len(study.trials)
    n_done = sum(t.state.name == "COMPLETE" for t in study.trials)
    out = ["# D1 policy selection", ""]
    out += ["## Seeds", "", f"Validation: {' '.join(map(str, val))}", ""]
    out += [f"Test: {' '.join(map(str, test))}", ""]
    out += ["## Search space", "", "Magnitudes, log-uniform; the sign is fixed.", ""]
    out += [f"- {k}: {sg * lo:g} to {sg * hi:g}" for k, (sg, lo, hi) in SPACE.items()]
    out += ["", f"Trials: {n_trials} ({n_done} complete), study {STUDY_NAME}.", ""]
    out += ["## Pareto front (crash rate, S)", ""]
    header = ["trial", "rewards", "crash_rate", "S"] + METRICS[1:]
    rows = []
    for t in sorted(study.best_trials, key=lambda t: tuple(t.values)):
        reps = [d["train_seed"] for d in t.user_attrs["per_seed"]]
        m = mean_metrics([saved_metrics(t.number, k) for k in reps])
        rows.append(
            [
                t.number,
                rewards_str(t.user_attrs["rewards"]),
                f(t.values[0]),
                f(t.values[1]),
            ]
            + [f(m[k]) for k in METRICS[1:]]
        )
    out += [
        table(header, rows),
        "",
        "## Confirmed (mean ± std over reps)",
        "",
    ]
    rows = []
    for c in sets:
        ps = list(c["per_seed"].values())
        rows.append(
            [c["trial"], rewards_str(c["rewards"]), f(c["S"])]
            + [pm([p[k] for p in ps]) for k in METRICS]
        )
    out += [table(["trial", "rewards", "S"] + METRICS, rows), ""]
    out += ["## Rule", "", f"Gates: mean crash_rate <= {GATE} and mean no_arrival_rate"]
    out += [f"<= {ARRIVAL_GATE}. Lowest S wins; ties go to the lower crash rate.", ""]
    if passed:
        out += [f"Outcome: trial {best['trial']} (S {f(best['S'])}, crash_rate "]
        out[-1] += f"{f(best['crash_rate'])})."
    else:
        out += ["**No weight set passes the gates.** Fallback: the lowest crash rate, "]
        out[-1] += f"trial {best['trial']} (crash_rate {f(best['crash_rate'])})."
    out += ["", "## Sensitivity (each weight doubled alone)", ""]
    out += [
        table(
            ["weight", "pick", "changed"],
            [(a, b, "yes" if c else "no") for a, b, c in sens],
        ),
        "",
    ]
    out += ["## Shipped policy", "", f"`{policy}` (rep {seed})", ""]
    text = "\n".join(out)
    md = SEL / "selection.md"
    md.write_text(text, encoding="utf-8")

    names = [f"model{best['trial']:03d}_rep{k}" for k in best["per_seed"]]
    d0_test = DRONE_DIR / "data" / "d0" / "selection_test" / "summary.csv"
    res = {}
    if args.test:
        tseeds = test[: args.test_limit]
        for name in names:
            p = DRONE_DIR / "data" / "d1" / "selection_train" / name / "policy.pt"
            res[name] = finish_eval(
                start_eval(name, tseeds, args.jobs, "d1/selection_test", p)
            )
        res["d0"] = finish_eval(start_eval("selection_test", tseeds, args.jobs, "d0"))
    elif d0_test.is_file() and all(
        (test_dir / n / "summary.csv").is_file() for n in names
    ):
        # an earlier test flight of this pick: rebuild its table from the saved flights
        res = {n: metrics_of(test_dir / n / "summary.csv") for n in names}
        res["d0"] = metrics_of(d0_test)
    if res:
        rows = [[k] + [f(m[c]) for c in METRICS] for k, m in res.items()]
        d1 = [m for k, m in res.items() if k != "d0"]
        rows.append(["d1 mean ± std"] + [pm([m[c] for m in d1]) for c in METRICS])
        text += "\n## Test seeds (flown once)\n\n" + table(["policy"] + METRICS, rows)
        md.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nwrote {md}")


if __name__ == "__main__":
    main()
