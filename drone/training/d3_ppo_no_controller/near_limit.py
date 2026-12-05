"""D1 against D3 near the level-hover limit: how do the controllers fail there?

The final test counts "never reaches B" over the flights that did not crash, so it says
little where many flights crash. This script flies trained D1 and D3 runs on seeds that
no other sweep uses (the non-validation seeds up to 300 that the crash curves do not
use: 100 seeds) at three fixed fault sizes, 48%, 48.25% and 48.5% of one motor's thrust,
close to the sizes where half the flights crash (crash_curves.py). Each seed keeps its
route, faulty motor and onset, IMU noise and motor parameters.

Two statistics per run, over its flights at the three sizes together:
    H1: the median time from the fault to the crash, over its flights that crash;
        larger means its crashes come later.
    H2: the share of its flights that do not crash that reach B.
Each is tested with an exact one-sided permutation test of the difference of the
means of the D3 runs and the D1 runs (one value per run), in the direction D3 larger.
Holm's correction covers the two tests: the smaller p must be at most 0.025, and only
then the other at most 0.05. Both statistics compare each run's own flights, which are
different flights, and a later crash is not a safer one; the crash counts of D1 and D3
overlap, so the result says how they fail, not that D3 crashes less.

--d1 and --d3 name the run folders under test (each holds policy.pt). --earlier_d1 and
--earlier_d3 name further runs, for example those of crash_curves.py; they fly the same
seeds and are tested the same way without the correction, as a check. The shipped D2 is
flown beside them and described, not tested (one run), unless --no_d2 is given.

Output in --out (default data/d3/near_limit/):
    near_limit_flights.csv: one row per run, seed and fault size
    near_limit.md: crashes, H1 and H2 per run, the tests

Usage (from the drone folder; .venv-mujoco/Scripts/python on Windows):
    # a quick look: 5 seeds (a few minutes)
    .venv-mujoco/bin/python training/d3_ppo_no_controller/near_limit.py --seeds 5 \\
        --d1 data/d1/rsl_rl_s3 data/d1/rsl_rl_s4 \\
        --d3 data/d3/tune_tilt3_cc20_s5 data/d3/tune_tilt3_cc20_s6 \
        --out data/d3/nl_quick
    # the full run: five D1 and five D3 runs (flights: runs x 100 seeds x 3 sizes)
    .venv-mujoco/bin/python training/d3_ppo_no_controller/near_limit.py --jobs 8 \\
        --d1 data/d1/rsl_rl_s3 data/d1/rsl_rl_s4 data/d1/rsl_rl_s5 data/d1/rsl_rl_s6 \\
            data/d1/rsl_rl_s7 \\
        --d3 data/d3/tune_tilt3_cc20_s5 data/d3/tune_tilt3_cc20_s6 \\
            data/d3/tune_tilt3_cc20_s7 data/d3/tune_tilt3_cc20_s8 \
            data/d3/tune_tilt3_cc20_s9
    # the tables again from the stored flights
    .venv-mujoco/bin/python training/d3_ppo_no_controller/near_limit.py --report_only
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import numpy as np
import pandas as pd

from training.shared import crash_stats

DRONE_DIR = pathlib.Path(__file__).resolve().parents[2]
OUT = DRONE_DIR / "data" / "d3" / "near_limit"
D2_SHIPPED = DRONE_DIR / "training" / "d2_residual_ppo_memory" / "policy.pt"
SIZES = (0.48, 0.4825, 0.485)
HYPOTHESES = {
    "H1": "median time from the fault to the crash [s]",
    "H2": "share of the surviving flights that reach B",
}


def build_runs(args) -> tuple:
    """({run: (kind, policy file)}, {run: group}), the groups being "tested", "earlier"
    and "shipped", in the order of the tables."""
    runs, groups = {}, {}
    for group, kind, folders in (
        ("tested", "D1", args.d1),
        ("tested", "D3", args.d3),
        ("earlier", "D1", args.earlier_d1),
        ("earlier", "D3", args.earlier_d3),
    ):
        for folder in folders:
            runs[f"{kind.lower()}_{folder.name}"] = (kind, folder / "policy.pt")
            groups[f"{kind.lower()}_{folder.name}"] = group
    if not args.no_d2:
        runs["d2"], groups["d2"] = ("D2", D2_SHIPPED), "shipped"
    return runs, groups


def group_values(stats: pd.DataFrame, runs: list, kind: str, h: str) -> list:
    return [stats.loc[r, h] for r in runs if stats.loc[r, "kind"] == kind]


def tests(stats: pd.DataFrame, tested: list, earlier: list) -> dict:
    """One-sided tests of D3's H1 and H2 values against D1's, for two groups of runs.

    {"tested": {h: (D3 values, D1 values, p)}, "passed": {h: Holm verdict},
    "earlier": {h: (D3 values, D1 values, p)}}; a group with fewer than two D1 or two
    D3 runs, or a missing value (no crash or no survivor), gives {}.
    """
    out = {}
    for name, runs in (("tested", tested), ("earlier", earlier)):
        out[name] = {}
        for h in HYPOTHESES:
            a, b = (
                group_values(stats, runs, "D3", h),
                group_values(stats, runs, "D1", h),
            )
            if len(a) < 2 or len(b) < 2 or not np.isfinite(a + b).all():
                out[name] = {}
                break
            out[name][h] = (a, b, crash_stats.permutation_test(a, b))
    p = {h: v[2] for h, v in out["tested"].items()}
    out["passed"] = crash_stats.holm(p) if p else {}
    return out


def report(flights: pd.DataFrame) -> str:
    """The markdown report of a flight table with a `group` column (see build_runs)."""
    runs = list(dict.fromkeys(flights["run"]))
    group = dict(zip(flights["run"], flights["group"], strict=True))
    tested = [r for r in runs if group[r] == "tested"]
    earlier = [r for r in runs if group[r] == "earlier"]
    stats = crash_stats.survivor_statistics(flights, SIZES)
    seeds = flights["seed"].nunique()
    sizes = ", ".join(f"{100 * s:g}%" for s in SIZES)
    text = [
        f"## D1 against D3 near the limit: {seeds} seeds, MuJoCo",
        "",
        (
            "Each seed keeps its route, faulty motor and onset, IMU noise and motor "
            f"parameters; the faulty motor loses {sizes} of its thrust in turn. Runs "
            "are named kind_folder; d2 is the shipped D2."
        ),
        "",
        f"### Crashes in {seeds} flights",
        "",
        "| | " + " | ".join(f"{100 * s:g}%" for s in SIZES) + " |",
        "|---|" + "---|" * len(SIZES),
    ]
    for run in runs:
        part = flights[flights["run"] == run]
        counts = [
            str(int(part.loc[part["loss"] == s, "crashed"].astype(bool).sum()))
            for s in SIZES
        ]
        text.append(f"| {run} | " + " | ".join(counts) + " |")
    text += [
        "",
        "### Per run",
        "",
        (
            "Over each run's flights at the sizes together: H1, the median time from "
            "the fault to the crash over the flights that crash; H2, the share of the "
            "flights that do not crash that reach B (come within 0.10 m of it); and, "
            "described only, the share of all its flights that reach B without "
            "crashing."
        ),
        "",
        (
            f"| | Flights that crash | H1: {HYPOTHESES['H1']} | Flights that survive "
            f"| H2: {HYPOTHESES['H2']} | Share of all flights that reach B |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for run in runs:
        s = stats.loc[run]
        text.append(
            f"| {run} | {s['crashes']} | {s['H1']:.3f} | {s['survivors']} | "
            f"{s['H2']:.3f} | {s['reach_all']:.3f} |"
        )
    result = tests(stats, tested, earlier)
    text += ["", "### The two tests"]
    for title, key in (
        ("the runs under test, with Holm's correction", "tested"),
        ("the earlier runs, a check without correction", "earlier"),
    ):
        text += ["", f"For {title}:", ""]
        if not result[key]:
            text.append(
                "Not made: it needs at least two D1 and two D3 runs, all finite."
            )
        for h, (a, b, p) in result[key].items():
            verdict = (
                ("passed" if result["passed"][h] else "not passed")
                if key == "tested"
                else ("holds" if p <= crash_stats.ALPHA else "does not hold")
            )
            text.append(
                f"- **{h}** ({HYPOTHESES[h]}): D3 "
                f"{', '.join(f'{v:.3f}' for v in a)} (mean {np.mean(a):.3f}) against "
                f"D1 {', '.join(f'{v:.3f}' for v in b)} (mean {np.mean(b):.3f}); exact "
                f"one-sided permutation test, p = {p:.4f} ({verdict}). The difference "
                f"of the means is {np.mean(a) - np.mean(b):.3f}."
            )
    return "\n".join(text) + "\n"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("d1", "d3", "earlier_d1", "earlier_d3"):
        parser.add_argument(
            f"--{name}", nargs="*", default=[], type=pathlib.Path, help="Run folders."
        )
    parser.add_argument(
        "--no_d2", action="store_true", help="Do not fly the shipped D2."
    )
    parser.add_argument("--jobs", type=int, default=4, help="Worker processes.")
    parser.add_argument("--seeds", type=int, help="Fly only the first K seeds.")
    parser.add_argument("--out", type=pathlib.Path, default=OUT)
    parser.add_argument(
        "--report_only",
        action="store_true",
        help="Fly nothing: the tables from the flights in --out.",
    )
    args = parser.parse_args()
    csv = args.out / "near_limit_flights.csv"
    if not args.report_only:
        from training.shared import fixed_size_flights

        runs, groups = build_runs(args)
        seeds = crash_stats.fresh_seeds()[: args.seeds]
        flights = fixed_size_flights.fly_grid(runs, seeds, SIZES, args.jobs)
        flights.insert(2, "group", flights["run"].map(groups))
        args.out.mkdir(parents=True, exist_ok=True)
        flights.to_csv(csv, index=False)
    flights = pd.read_csv(csv)
    text = report(flights)
    (args.out / "near_limit.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"[RESULT] {args.out}")


if __name__ == "__main__":
    main()
