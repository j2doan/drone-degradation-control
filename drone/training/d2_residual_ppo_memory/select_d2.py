"""Choose D2's memory length k on the validation seeds; fly it once on the test seeds.

A candidate is one trained policy, data/d2/d2_k<k>_rep<r>/policy.pt (from
train_d2.py --name d2_k<k>_rep<r> --k <k> --seed <r>). Its config.json must record
the same k, so the flights stack exactly what the network was trained on.

Validation (the default): every candidate flies the validation seeds of D1 (1-50 +
severe_seeds(51)) in MuJoCo through 03_fly_batch.py (--drones d2 --d2 ... --d2_k k)
into data/d2/selection_val/model<k>_rep<r>/. results_table.policy_metrics gives each
policy's metrics; a k's metrics are the mean over its reps. k is chosen with D1's rule
(select_d1.pick): drop every k whose mean crash rate is above CRASH_GATE or whose mean
no-arrival rate is above ARRIVAL_GATE, then take the lowest score S of
selection_weights.py against the reference k (--ref_k); with no k within both gates,
the lowest crash rate. The shipped policy is the chosen k's rep with the lowest per-rep
S among the reps within both gates (D1's rule for its shipped policy). A policy whose
summary.csv exists is not flown again. Writes selection.md and selection.json (the
chosen k and shipped rep) in data/d2/selection_val/.

--test: the reps of the k in selection.json fly the selection test seeds (the second
list of seed_lists()) once, into data/d2/selection_test/model<k>_rep<r>/, and
results.md there gives each rep and the mean ± std in the columns of the D1 table.
D0 and D1 rows are added when data/d0/selection_test/ and data/d1/selection_test/
exist. The test seeds are flown once: --test refuses when data/d2/selection_test/
exists, unless --force. They never choose anything. Without --test, when the chosen
k's test flights are already saved, results.md is rebuilt from them (nothing flies).

Usage (from the drone folder):
    # k = 4 only, reps 0-4
    .venv-mujoco/bin/python training/d2_residual_ppo_memory/select_d2.py
    # compare k = 2, 4 and 8
    .venv-mujoco/bin/python training/d2_residual_ppo_memory/select_d2.py --ks 2 4 8
    # the one flight of the test seeds, for the chosen k
    .venv-mujoco/bin/python training/d2_residual_ppo_memory/select_d2.py --test
"""

import argparse
import json
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import numpy as np
import pandas as pd

from training.d1_residual_ppo import selection_weights
from training.d1_residual_ppo.hard_seeds import severe_seeds
from training.d1_residual_ppo.results_table import score
from training.d1_residual_ppo.select_d1 import METRICS, f, passes, pick, pm, table
from training.d1_residual_ppo.tune_d1 import mean_metrics, metrics_of, weights

DRONE_DIR = pathlib.Path(__file__).resolve().parents[2]
PATTERN = "data/d2/d2_k{k}_rep{rep}"
# the columns of the D1 table: (metric, header, format)
REPORT = [
    ("crash_rate", "Crash rate", lambda v: f"{100 * v:.1f}%"),
    ("no_arrival_rate", "Never reaches B", lambda v: f"{100 * v:.1f}%"),
    ("duration_s", "Time to B", lambda v: f"{v:.1f} s"),
    ("recovery_s", "Recovery", lambda v: f"{v:.1f} s"),
    ("alt_loss_m", "Altitude lost", lambda v: f"{v:.2f} m"),
    ("max_tilt_deg", "Largest tilt", lambda v: f"{v:.1f}°"),
    ("smoothness", "Motor jitter", lambda v: f"{v:.3f}"),
]


def seed_lists():
    """(validation, test) seeds, the same as D1's."""
    val = list(range(1, 51)) + severe_seeds(51)
    test = list(range(301, 351)) + severe_seeds(351)
    return val, test


def policy_of(pattern, k, rep):
    """The candidate's policy.pt; refuses a missing file or a config with another k."""
    run = DRONE_DIR / pattern.format(k=k, rep=rep)
    policy, config = run / "policy.pt", run / "config.json"
    if not policy.is_file() or not config.is_file():
        raise SystemExit(f"[ERROR] no policy.pt and config.json in {run}")
    trained_k = json.loads(config.read_text()).get("k")
    if trained_k != k:
        raise SystemExit(f"[ERROR] {config} says k={trained_k}, expected k={k}")
    return policy


def fly(policy, k, seeds, out, jobs):
    """Fly the D2 policy on the seeds in `jobs` parallel chunks; return its metrics.

    The chunks go to out/part<j>/ and their summary.csv files are merged into
    out/summary.csv.
    """
    chunks = [c.tolist() for c in np.array_split(seeds, min(jobs, len(seeds)))]
    name = out.relative_to(DRONE_DIR / "data")
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    procs = []
    for j, chunk in enumerate(chunks):
        cmd = [
            sys.executable,
            "03_fly_batch.py",
            *("--sim", "mujoco"),
            *("--name", f"{name}/part{j}"),
            "--seeds",
            *map(str, chunk),
            "--headless",
            *("--drones", "d2"),
            *("--d2", str(policy), "--d2_k", str(k)),
            "--overwrite",
        ]
        log = open(logs / f"part{j}.log", "w")  # noqa: SIM115 (closed below)
        procs.append(
            (subprocess.Popen(cmd, cwd=DRONE_DIR, stdout=log, stderr=log), log)
        )
    codes = []
    for p, log in procs:
        codes.append(p.wait())
        log.close()
    parts = [out / f"part{j}" / "summary.csv" for j in range(len(chunks))]
    if any(codes) or not all(p.is_file() for p in parts):
        raise RuntimeError(f"flights into {out} failed (logs in {logs})")
    pd.concat([pd.read_csv(p) for p in parts]).to_csv(out / "summary.csv", index=False)
    return metrics_of(out / "summary.csv")


def candidate(k, per_rep):
    """One k: its per-rep metrics, their mean, and the mean crash rate."""
    mean = mean_metrics(list(per_rep.values()))
    return {"k": k, "per_seed": per_rep, "mean": mean, "crash_rate": mean["crash_rate"]}


def reference(cands, ref_k):
    """The mean metrics of ref_k, the k that S is relative to."""
    return next(c for c in cands if c["k"] == ref_k)["mean"]


def choose_k(cands, ref_k, w):
    """(chosen candidate, gates passed) with D1's rule; S is relative to ref_k."""
    return pick(cands, reference(cands, ref_k), w)


def ship_rep(best, ref, w):
    """(rep, its S): the lowest per-rep S among the reps within both gates.

    With no rep within both gates, the rep with the lowest crash rate.
    """
    per_s = {rep: float(score(m, ref, w)) for rep, m in best["per_seed"].items()}
    ok = [rep for rep, m in best["per_seed"].items() if passes(m)]
    if ok:
        rep = min(ok, key=lambda r: per_s[r])
    else:
        rep = min(best["per_seed"], key=lambda r: best["per_seed"][r]["crash_rate"])
    return rep, per_s[rep]


def report_row(label, metrics):
    """A row in the columns of the D1 table; metrics is a list of per-rep dicts."""
    row = [label]
    for key, _, fmt in REPORT:
        values = [m[key] for m in metrics]
        cell = fmt(np.mean(values))
        if len(values) > 1:
            cell += " ± " + fmt(np.std(values))
        row.append(cell)
    return row


def validation(args, val, sel_dir):
    w = weights()
    cands = []
    for k in args.ks:
        per_rep = {}
        for rep in args.reps:
            policy = policy_of(args.pattern, k, rep)
            out = sel_dir / f"model{k}_rep{rep}"
            if (out / "summary.csv").is_file():
                per_rep[rep] = metrics_of(out / "summary.csv")
                print(f"[EVAL] model{k}_rep{rep}: flown before, reusing", flush=True)
                continue
            print(f"[EVAL] model{k}_rep{rep}: {len(val)} seeds ...", flush=True)
            per_rep[rep] = fly(policy, k, val, out, args.jobs)
        cands.append(candidate(k, per_rep))
    best, passed = choose_k(cands, args.ref_k, w)
    shipped, shipped_s = ship_rep(best, reference(cands, args.ref_k), w)

    out = ["# D2 memory length selection (validation seeds)", ""]
    out += [f"Validation seeds: {' '.join(map(str, val))}", ""]
    out += [f"Candidates: k in {args.ks}, reps {args.reps}, policies {args.pattern}."]
    out += ["", "## Per policy", ""]
    rows = []
    for c in cands:
        for rep, m in c["per_seed"].items():
            rows.append([f"model{c['k']}_rep{rep}"] + [f(m[x]) for x in METRICS])
    out += [table(["policy"] + METRICS, rows), ""]
    out += [f"## Per k (mean ± std over reps; S against k={args.ref_k})", ""]
    rows = []
    for c in cands:
        ps = list(c["per_seed"].values())
        rows.append([c["k"], f(c["S"])] + [pm([p[x] for p in ps]) for x in METRICS])
    out += [table(["k", "S"] + METRICS, rows), ""]
    gate, arrival = selection_weights.CRASH_GATE, selection_weights.ARRIVAL_GATE
    out += ["## Rule", "", f"Gates: mean crash_rate <= {gate} and mean no_arrival_rate"]
    out += [f"<= {arrival}. Lowest S wins; ties go to the lower crash rate. With no k"]
    out += ["within both gates: the lowest crash rate.", ""]
    if passed:
        out += [f"Outcome: k = {best['k']} (S {f(best['S'])}, crash_rate "]
        out[-1] += f"{f(best['crash_rate'])}, no_arrival_rate "
        out[-1] += f"{f(best['mean']['no_arrival_rate'])})."
    else:
        out += ["**No k passes the gates.** Fallback: the lowest crash rate, "]
        out[-1] += f"k = {best['k']} (crash_rate {f(best['crash_rate'])})."
    policy = args.pattern.format(k=best["k"], rep=shipped) + "/policy.pt"
    out += ["", "## Shipped policy", ""]
    out += [f"`{policy}` (rep {shipped}, per-rep S {f(shipped_s)}):"]
    out += ["the lowest per-rep S among the chosen k's reps within both gates."]
    text = "\n".join(out) + "\n"
    (sel_dir / "selection.md").write_text(text, encoding="utf-8")
    choice = {
        "k": best["k"],
        "reps": args.reps,
        "pattern": args.pattern,
        "gate_passed": passed,
        "ship_rep": shipped,
    }
    (sel_dir / "selection.json").write_text(json.dumps(choice, indent=2) + "\n")
    print(text)
    print(f"wrote {sel_dir / 'selection.md'} and selection.json")


def read_choice(sel_dir):
    choice_file = sel_dir / "selection.json"
    if not choice_file.is_file():
        raise SystemExit(f"[ERROR] no {choice_file}: run the validation first")
    return json.loads(choice_file.read_text())


def test(args, test_seeds, sel_dir, test_dir):
    choice = read_choice(sel_dir)
    if test_dir.exists() and not args.force:
        raise SystemExit(
            f"[ERROR] {test_dir} exists: the test seeds were already flown (--force)"
        )
    k = choice["k"]
    seeds = test_seeds[: args.limit]
    per_rep = {}
    for rep in choice["reps"]:
        policy = policy_of(choice["pattern"], k, rep)
        print(f"[TEST] model{k}_rep{rep}: {len(seeds)} seeds ...", flush=True)
        per_rep[rep] = fly(policy, k, seeds, test_dir / f"model{k}_rep{rep}", args.jobs)
    write_test_report(k, per_rep, seeds, test_dir)


def rebuild_test(test_seeds, sel_dir, test_dir):
    """Rebuild results.md from the saved test flights of the chosen k, if all exist.

    Returns whether it did. Nothing flies.
    """
    choice = read_choice(sel_dir)
    k = choice["k"]
    paths = {r: test_dir / f"model{k}_rep{r}" / "summary.csv" for r in choice["reps"]}
    if not all(p.is_file() for p in paths.values()):
        return False
    per_rep = {r: metrics_of(p) for r, p in paths.items()}
    seeds = sorted(pd.read_csv(paths[choice["reps"][0]])["seed"].unique().tolist())
    print("[TEST] rebuilding results.md from the saved test flights", flush=True)
    write_test_report(k, per_rep, [s for s in test_seeds if s in seeds], test_dir)
    return True


def write_test_report(k, per_rep, seeds, test_dir):
    """results.md: each rep, the mean ± std, and the D1-table columns."""
    rows = [
        [f"model{k}_rep{rep}"] + [f(m[x]) for x in METRICS]
        for rep, m in per_rep.items()
    ]
    d2 = list(per_rep.values())
    rows.append([f"d2 (k={k}) mean ± std"] + [pm([m[x] for m in d2]) for x in METRICS])
    report = []
    d0_summary = DRONE_DIR / "data" / "d0" / "selection_test" / "summary.csv"
    if d0_summary.is_file():
        report.append(report_row("D0", [metrics_of(d0_summary)]))
    d1_summaries = sorted(
        (DRONE_DIR / "data" / "d1" / "selection_test").glob("*/summary.csv")
    )
    if d1_summaries:
        report.append(report_row("D1", [metrics_of(p) for p in d1_summaries]))
    report.append(report_row(f"D2 (k={k})", d2))
    out = [f"# D2 on the test seeds (k = {k}, flown once)", ""]
    out += [f"Test seeds: {' '.join(map(str, seeds))}", ""]
    out += ["## Per policy", "", table(["policy"] + METRICS, rows), ""]
    out += ["## In the columns of the D1 table (mean ± std over reps)", ""]
    out += [table(["", *(h for _, h, _ in REPORT)], report), ""]
    text = "\n".join(out)
    (test_dir / "results.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {test_dir / 'results.md'}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ks", type=int, nargs="+", default=[4], help="k to compare.")
    ap.add_argument("--reps", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument(
        "--ref_k", type=int, default=4, help="The k that S is relative to (S = 1.0)."
    )
    ap.add_argument(
        "--pattern",
        default=PATTERN,
        help="Training run folder of each candidate, relative to the drone folder, "
        "with {k} and {rep}. Default: %(default)s",
    )
    ap.add_argument("--jobs", type=int, default=4, help="Parallel flight processes.")
    ap.add_argument("--test", action="store_true", help="Fly the test seeds once.")
    ap.add_argument("--force", action="store_true")
    # dry runs: fly only the first seeds, write under data/<out_root>/
    ap.add_argument("--limit", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--out_root", default="d2", help=argparse.SUPPRESS)
    args = ap.parse_args()
    args.ks, args.reps = list(dict.fromkeys(args.ks)), list(dict.fromkeys(args.reps))
    if args.ref_k not in args.ks:
        ap.error(f"--ref_k {args.ref_k} must be one of --ks {args.ks}")
    if min(args.ks) < 1 or args.jobs < 1:
        ap.error("--ks and --jobs must be >= 1")

    val, test_seeds = seed_lists()
    sel_dir = DRONE_DIR / "data" / args.out_root / "selection_val"
    test_dir = DRONE_DIR / "data" / args.out_root / "selection_test"
    if args.test:
        test(args, test_seeds, sel_dir, test_dir)
    else:
        sel_dir.mkdir(parents=True, exist_ok=True)
        validation(args, val[: args.limit], sel_dir)
        rebuild_test(test_seeds, sel_dir, test_dir)


if __name__ == "__main__":
    main()
