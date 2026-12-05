"""Crash curves at fixed fault sizes: where each controller stops working (L50).

Flights with faults of random size mix how large a fault is with how well a controller
handles it. Here the size is fixed. Each of 100 seeds keeps its route, faulty motor and
onset, IMU noise and motor parameters, and its faulty motor loses each fraction in
LEVELS of its thrust in turn. The share of the 100 flights that crash at each size is a
controller's crash curve. L50, where that share first reaches 50%, is where the
controller stops working; L10 and L90 are the same for 10% and 90%.

The level-hover limit is 1 - m g / (4 x 6 N), 49.3% for the 1.24 kg drone with every
motor command capped at 6 N: above it no setting of the four motors holds the drone up
without a roll, pitch or yaw torque. With a yaw torque allowed (the drone spinning,
which none of these controllers is trained to do) a hover exists up to about 98%.

Controllers: D0 (the PID), the shipped D1 and D2, and the shipped D3 unless --d3 names
others. --d1 and --d3 add trained runs: each argument is a run folder that holds
policy.pt (data/d1/<name>/, data/d3/<name>/). The seeds are the first 100 seeds from
51 up that are not validation seeds; seeds above 300 are never flown.

If both D1 and D3 have at least two runs, the report tests D3's L50 values against
D1's with an exact two-sided permutation test (one value per run).

Output in --out (default data/d3/crash_curves/):
    crash_curves_flights.csv: one row per run, seed and fault size
    crash_curves.md: crashes per size, L10, L50, L90, the test
    crash_curves.png: the crash curves, with the hover limit

Usage (from the drone folder; .venv-mujoco/Scripts/python on Windows):
    # a quick look: 5 seeds, the shipped controllers (a few minutes)
    .venv-mujoco/bin/python training/d3_ppo_no_controller/crash_curves.py \\
        --seeds 5 --out data/d3/crash_curves_quick
    # the full sweep with trained runs (flights: runs x 100 seeds x 22 sizes)
    .venv-mujoco/bin/python training/d3_ppo_no_controller/crash_curves.py --jobs 8 \\
        --d1 data/d1/rsl_rl_s0 data/d1/rsl_rl_s1 data/d1/rsl_rl_s2 \\
        --d3 data/d3/tune_tilt3_cc20_s0 data/d3/tune_tilt3_cc20_s1
    # the tables and figure again from the stored flights
    .venv-mujoco/bin/python training/d3_ppo_no_controller/crash_curves.py --report_only
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import numpy as np
import pandas as pd
from core.flight_setup import MAX_MOTOR_THRUST
from faults.thrust_loss import GRAVITY
from simulators.mujoco_backend import MASS

from training.shared import crash_stats

DRONE_DIR = pathlib.Path(__file__).resolve().parents[2]
OUT = DRONE_DIR / "data" / "d3" / "crash_curves"
D1_SHIPPED = DRONE_DIR / "training" / "d1_residual_ppo" / "policy.pt"
D2_SHIPPED = DRONE_DIR / "training" / "d2_residual_ppo_memory" / "policy.pt"
D3_SHIPPED = DRONE_DIR / "training" / "d3_ppo_no_controller" / "policy.pt"
# the fraction of its thrust that the faulty motor loses, in turn
LEVELS = (
    0.30,
    0.35,
    0.38,
    0.40,
    0.42,
    0.44,
    0.45,
    0.46,
    0.47,
    0.475,
    0.48,
    0.4825,
    0.485,
    0.4875,
    0.49,
    0.4925,
    0.495,
    0.4975,
    0.50,
    0.52,
    0.55,
    0.60,
)
LIMIT = 1.0 - MASS * GRAVITY / (4 * MAX_MOTOR_THRUST)  # no level hover above this
KINDS = ("D0", "D1", "D2", "D3")
COLORS = {"D0": "#8A94A6", "D1": "#00629B", "D2": "#6F42C1", "D3": "#B5438F"}


def build_runs(d1_dirs, d3_dirs) -> dict:
    """{run: (kind, policy file or None)} in the order of the tables."""
    runs = {"d0": ("D0", None), "d1": ("D1", D1_SHIPPED)}
    for folder in d1_dirs:
        runs[f"d1_{folder.name}"] = ("D1", folder / "policy.pt")
    runs["d2"] = ("D2", D2_SHIPPED)
    if d3_dirs:
        for folder in d3_dirs:
            runs[folder.name] = ("D3", folder / "policy.pt")
    else:
        runs["d3"] = ("D3", D3_SHIPPED)
    return runs


def pct(size: float, digits: int = 2) -> str:
    """A fault size or a crossing as a percentage."""
    if size == -np.inf:
        return f"<= {LEVELS[0]:.0%}"
    if size == np.inf:
        return f"> {LEVELS[-1]:.0%}"
    return f"{100 * size:.{digits}f}%"


def report(flights: pd.DataFrame) -> str:
    """The markdown report of a flight table."""
    runs = list(dict.fromkeys(flights["run"]))
    kind = dict(zip(flights["run"], flights["kind"], strict=True))
    sizes = sorted(flights["loss"].unique())
    cliffs = {run: crash_stats.cliff(flights[flights["run"] == run]) for run in runs}
    crashes = flights.pivot_table(
        index="loss", columns="run", values="crashed", aggfunc="sum"
    )
    text = [
        f"## Crash curves: {flights['seed'].nunique()} seeds, {len(sizes)} fault sizes",
        "",
        (
            "Each seed keeps its route, faulty motor and onset, IMU noise and motor "
            "parameters; the faulty motor loses each fault size in turn. The "
            f"level-hover limit is {pct(LIMIT, 3)} (a ‡ marks the sizes above it)."
        ),
        "",
        f"### Crashes in {flights['seed'].nunique()} flights, by fault size",
        "",
        "| Fault size | " + " | ".join(runs) + " |",
        "|---|" + "---|" * len(runs),
    ]
    for size in sizes:
        mark = " ‡" if size > LIMIT else ""
        cells = " | ".join(str(int(crashes.loc[size, r])) for r in runs)
        text.append(f"| {100 * size:g}%{mark} | {cells} |")
    text += [
        "",
        "### Where the cliff sits",
        "",
        (
            "L50 is the fault size at which half of a run's flights crash, read on a "
            "straight line between the two sizes that surround 50%; L10 and L90 the "
            "same for 10% and 90%. The gap is the hover limit minus L50, in "
            "percentage points. Mean ± sd (n - 1) over the runs of a kind."
        ),
        "",
        "| | L10 | L50 | L90 | L90 - L10 | Gap to the limit |",
        "|---|---|---|---|---|---|",
    ]

    def cells(c: dict, spread: dict | None = None) -> str:
        out = []
        for key in ("L10", "L50", "L90"):
            plus = "" if spread is None else f" ± {100 * spread[key]:.2f}"
            out.append(pct(c[key]) + plus if np.isfinite(c[key]) else pct(c[key]))
        for value in (c["width"], LIMIT - c["L50"]):
            out.append(f"{100 * value:.2f}" if np.isfinite(value) else "-")
        return " | ".join(out)

    for run in runs:
        text.append(f"| {run} | {cells(cliffs[run])} |")
    values = {}
    for k in KINDS:
        found = [cliffs[r] for r in runs if kind[r] == k]
        values[k] = [c["L50"] for c in found]
        if len(found) > 1:
            table = pd.DataFrame(found)
            mean, sd = table.mean().to_dict(), table.std(ddof=1).to_dict()
            text.append(f"| **{k}: mean ± sd of {len(found)}** | {cells(mean, sd)} |")
    d3, d1 = values["D3"], values["D1"]
    text += ["", "### Test of L50", ""]
    if len(d3) > 1 and len(d1) > 1 and np.isfinite(d3 + d1).all():
        p = crash_stats.permutation_test(d3, d1, two_sided=True)
        text.append(
            f"D3's {len(d3)} L50 values (mean {pct(np.mean(d3))}) against D1's "
            f"{len(d1)} (mean {pct(np.mean(d1))}): exact two-sided permutation test "
            f"of the difference of means, p = {p:.3f}."
        )
    else:
        text.append("Not made: it needs at least two D3 and two D1 runs.")
    return "\n".join(text) + "\n"


def figure(flights: pd.DataFrame, path: pathlib.Path) -> None:
    """The crash share per fault size: each run thin, each kind's mean thick."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.4), dpi=150)
    share = flights.pivot_table(
        index="loss", columns="run", values="crashed", aggfunc="mean"
    )
    kind = dict(zip(flights["run"], flights["kind"], strict=True))
    x = 100 * share.index.to_numpy()
    for k in KINDS:
        names = [r for r in share.columns if kind[r] == k]
        if not names:
            continue
        for run in names if len(names) > 1 else []:
            ax.plot(x, 100 * share[run], color=COLORS[k], lw=0.6, alpha=0.45)
        ax.plot(
            x,
            100 * share[names].mean(axis=1),
            color=COLORS[k],
            lw=1.6,
            marker="o",
            ms=3,
            label=f"{k} ({len(names)} run{'s' if len(names) > 1 else ''})",
        )
    ax.axvline(100 * LIMIT, color="0.4", lw=0.9, ls=":")
    ax.text(100 * LIMIT, 102, f" hover limit {100 * LIMIT:.1f}%", fontsize=8)
    ax.set_xlim(43, 61)
    ax.set_ylim(-2, 108)
    ax.set_xlabel("Thrust the faulty motor loses [%]")
    ax.set_ylabel("Flights that crash [%]")
    ax.grid(color="0.9", lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--d1", nargs="*", default=[], type=pathlib.Path, help="D1 run folders."
    )
    parser.add_argument(
        "--d3", nargs="*", default=[], type=pathlib.Path, help="D3 run folders."
    )
    parser.add_argument("--jobs", type=int, default=4, help="Worker processes.")
    parser.add_argument("--seeds", type=int, help="Fly only the first K seeds.")
    parser.add_argument("--out", type=pathlib.Path, default=OUT)
    parser.add_argument(
        "--report_only",
        action="store_true",
        help="Fly nothing: the tables and figure from the flights in --out.",
    )
    args = parser.parse_args()
    csv = args.out / "crash_curves_flights.csv"
    if not args.report_only:
        from training.shared import fixed_size_flights

        runs = build_runs(args.d1, args.d3)
        seeds = crash_stats.curve_seeds()[: args.seeds]
        flights = fixed_size_flights.fly_grid(runs, seeds, LEVELS, args.jobs)
        args.out.mkdir(parents=True, exist_ok=True)
        flights.to_csv(csv, index=False)
    flights = pd.read_csv(csv)
    text = report(flights)
    (args.out / "crash_curves.md").write_text(text, encoding="utf-8")
    figure(flights, args.out / "crash_curves.png")
    print(text)
    print(f"[RESULT] {args.out}")


if __name__ == "__main__":
    main()
