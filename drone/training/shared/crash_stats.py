"""Statistics for flights at fixed fault sizes: crash curves, L50 and exact tests.

A flight table has one row per controller run, seed and fault size, with the columns
that fixed_size_flights.py writes: run, kind, seed, loss, crashed, crash_after_onset_s
and reached_b. The functions here turn it into
    - the crash curve of a run: the share of its flights that crash at each fault size,
      and L50, the size at which that share first reaches 50%;
    - the two statistics of a run that compare how controllers fail near the hover
      limit: H1, the median time from the fault to the crash over the flights that
      crash, and H2, the share of the flights that do not crash that reach B;
    - exact permutation tests of a difference of means with one value per run, and
      Holm's correction for several of them;
    - the seed sets the sweeps fly: never a validation seed and never a test seed.

Simulator-independent: numpy and pandas only.

Usage:
    from training.shared import crash_stats
    sizes, shares = crash_stats.crash_curve(flights[flights["run"] == "d3"])
    crash_stats.crossing(sizes, shares, 0.5)  # L50 of that run
"""

import itertools
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import numpy as np
import pandas as pd

from training.d1_residual_ppo.hard_seeds import severe_seeds

ALPHA = 0.05  # the level of a test, or of Holm's procedure for several
TIE = 1e-9  # means closer than this (relative) are equal whatever the summing order
MAX_SEED = 300  # seeds from 301 up are the test seeds and are never flown here
CURVE_FIRST_SEED = 51  # the crash curves use the first seeds from here up
SEEDS = 100  # seeds per sweep


def validation_seeds() -> list:
    """Seeds 1-50 and the 50 severe seeds (40-49% thrust loss) from 51 up."""
    return list(range(1, 51)) + severe_seeds(51)


def curve_seeds() -> list:
    """The first 100 seeds from 51 up that are not validation seeds (all below 301)."""
    used = set(validation_seeds())
    seeds = [s for s in range(CURVE_FIRST_SEED, MAX_SEED + 1) if s not in used]
    return seeds[:SEEDS]


def fresh_seeds() -> list:
    """The seeds up to 300 that are neither validation seeds nor curve seeds."""
    used = set(validation_seeds()) | set(curve_seeds())
    return [s for s in range(1, MAX_SEED + 1) if s not in used]


def crossing(sizes, shares, target: float) -> float:
    """The fault size at which `shares` first reaches `target`.

    The size is read on a straight line from the size before it. It is -inf when the
    first size already reaches the target, and inf when no size does.
    """
    for k, (size, share) in enumerate(zip(sizes, shares, strict=True)):
        if share >= target:
            if k == 0:
                return -np.inf
            before_size, before = sizes[k - 1], shares[k - 1]
            return before_size + (target - before) / (share - before) * (
                size - before_size
            )
    return np.inf


def crash_curve(flights: pd.DataFrame) -> tuple:
    """(fault sizes, share of the flights that crash at each) for one run's flights."""
    shares = flights["crashed"].astype(bool).groupby(flights["loss"]).mean()
    return list(shares.index), list(shares.to_numpy())


def cliff(flights: pd.DataFrame) -> dict:
    """L10, L50 and L90 of one run's flights, and the width L90 - L10."""
    sizes, shares = crash_curve(flights)
    out = {f"L{round(q * 100)}": crossing(sizes, shares, q) for q in (0.1, 0.5, 0.9)}
    out["width"] = out["L90"] - out["L10"]
    return out


def survivor_statistics(flights: pd.DataFrame, sizes=None) -> pd.DataFrame:
    """One row per run, over its flights at `sizes` together (all sizes if None).

    crashes and survivors count its flights. H1 is the median time from the fault to
    the crash over the flights that crash. H2 is the share of the flights that do not
    crash that reach B. reach_all is the share of all its flights that reach B without
    crashing.
    """
    if sizes is not None:
        flights = flights[flights["loss"].isin(sizes)]
    rows = []
    for run, part in flights.groupby("run", sort=False):
        crashed = part["crashed"].astype(bool)
        reached = part["reached_b"].astype(bool)
        rows.append(
            {
                "run": run,
                "kind": part["kind"].iloc[0],
                "flights": len(part),
                "crashes": int(crashed.sum()),
                "survivors": int((~crashed).sum()),
                "H1": float(part.loc[crashed, "crash_after_onset_s"].median())
                if crashed.any()
                else np.nan,
                "H2": float(reached[~crashed].mean()) if (~crashed).any() else np.nan,
                "reach_all": float(reached.mean()),
            }
        )
    return pd.DataFrame(rows).set_index("run")


def permutation_test(a, b, two_sided: bool = False) -> float:
    """Exact permutation test of the difference of the means of `a` and `b`.

    p is the share of all ways to split the values of a and b into groups of len(a)
    and len(b) whose first group's mean exceeds the other's by at least as much as a's
    exceeds b's (two-sided: whose means differ by at least as much, either way).
    """
    values = list(a) + list(b)
    seen = sum(a) / len(a) - sum(b) / len(b)
    tolerance = TIE * max(1.0, max(abs(v) for v in values))
    total = hits = 0
    for picked in itertools.combinations(range(len(values)), len(a)):
        first = [values[i] for i in picked]
        rest = [v for i, v in enumerate(values) if i not in picked]
        gap = sum(first) / len(first) - sum(rest) / len(rest)
        total += 1
        hits += (
            (abs(gap) >= abs(seen) - tolerance)
            if two_sided
            else (gap >= seen - tolerance)
        )
    return hits / total


def holm(p: dict, alpha: float = ALPHA) -> dict:
    """{name: passed} for p-values {name: p} by Holm's procedure.

    The smallest p must be at most alpha / len(p), the next at most alpha / (len(p) - 1)
    and only if the one before passed, and so on.
    """
    passed = {}
    for k, name in enumerate(sorted(p, key=p.get)):
        passed[name] = p[name] <= alpha / (len(p) - k) and all(passed.values())
    return passed
