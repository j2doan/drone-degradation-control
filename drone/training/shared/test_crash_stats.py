"""Self-test for crash_stats.py.

Run: python training/shared/test_crash_stats.py (or with pytest)

Checks the seed sets (disjoint, below 301), the straight-line reading of L50, the exact
permutation test against a count by hand, Holm's procedure, and H1 and H2 on a small
table of flights whose answers are known.
"""

import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import numpy as np
import pandas as pd

from training.shared import crash_stats


def test_seed_sets():
    validation = set(crash_stats.validation_seeds())
    curve, fresh = crash_stats.curve_seeds(), crash_stats.fresh_seeds()
    assert len(validation) == 100
    assert len(curve) == crash_stats.SEEDS and len(fresh) == crash_stats.SEEDS
    for seeds in (curve, fresh):
        assert max(seeds) <= crash_stats.MAX_SEED
        assert not set(seeds) & validation
    assert not set(curve) & set(fresh)
    assert min(curve) >= crash_stats.CURVE_FIRST_SEED


def test_crossing():
    sizes, shares = [0.4, 0.5, 0.6], [0.0, 0.2, 1.0]
    # 0.5 lies a quarter of the way from 0.2 (at 0.5) to 1.0 (at 0.6)
    assert math.isclose(crash_stats.crossing(sizes, shares, 0.4), 0.5 + 0.025)
    assert crash_stats.crossing(sizes, shares, 1.0) == 0.6
    assert crash_stats.crossing(sizes, [0.6, 0.7, 0.8], 0.5) == -np.inf
    assert crash_stats.crossing(sizes, [0.0, 0.1, 0.2], 0.5) == np.inf


def test_permutation_test_counts():
    # five values, 10 ways to choose which two go first: [4, 5] is the largest mean
    assert crash_stats.permutation_test([4, 5], [1, 2, 3]) == 1 / 10
    # two-sided: the same and the mirror image ([1, 2] is the smallest mean)
    assert crash_stats.permutation_test([4, 5], [1, 2, 3], two_sided=True) == 2 / 10
    # equal means are a tie and count: every split is at least as extreme
    assert crash_stats.permutation_test([1, 2], [1, 2]) > 0.5
    # the order of the values does not matter
    a = crash_stats.permutation_test([0.1, 0.2, 0.3], [0.2, 0.5])
    b = crash_stats.permutation_test([0.3, 0.1, 0.2], [0.5, 0.2])
    assert a == b


def test_holm():
    assert crash_stats.holm({"a": 0.004, "b": 0.004}) == {"a": True, "b": True}
    # the smaller p must be at most 0.025, and only then the other at most 0.05
    assert crash_stats.holm({"a": 0.03, "b": 0.001}) == {"b": True, "a": True}
    assert crash_stats.holm({"a": 0.03, "b": 0.04}) == {"a": False, "b": False}
    assert crash_stats.holm({"a": 0.01, "b": 0.06}) == {"a": True, "b": False}


def flights() -> pd.DataFrame:
    """Two runs, 4 flights each at two sizes: known crashes, times and arrivals."""
    rows = []
    for run, kind in (("a", "D1"), ("b", "D3")):
        for loss in (0.48, 0.49):
            for seed in range(1, 5):
                crashed = (run == "a" and seed <= 2) or (run == "b" and seed == 1)
                rows.append(
                    {
                        "run": run,
                        "kind": kind,
                        "seed": seed,
                        "loss": loss,
                        "crashed": crashed,
                        "crash_after_onset_s": 2.0 + seed if crashed else np.nan,
                        "reached_b": (not crashed) and seed == 3,
                    }
                )
    return pd.DataFrame(rows)


def test_survivor_statistics():
    stats = crash_stats.survivor_statistics(flights())
    a, b = stats.loc["a"], stats.loc["b"]
    assert (a["crashes"], a["survivors"], b["crashes"], b["survivors"]) == (4, 4, 2, 6)
    assert a["H1"] == 3.5 and b["H1"] == 3.0  # medians of {3, 4, 3, 4} and {3, 3}
    assert a["H2"] == 0.5 and math.isclose(b["H2"], 2 / 6)
    assert a["reach_all"] == 2 / 8
    one = crash_stats.survivor_statistics(flights(), sizes=(0.48,))
    assert one.loc["a", "flights"] == 4


def test_cliff():
    part = pd.DataFrame(
        {
            "loss": [0.4] * 2 + [0.5] * 2 + [0.6] * 2,
            "crashed": [False, False, True, False, True, True],
        }
    )
    sizes, shares = crash_stats.crash_curve(part)
    assert sizes == [0.4, 0.5, 0.6] and shares == [0.0, 0.5, 1.0]
    assert math.isclose(crash_stats.cliff(part)["L50"], 0.5)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"[PASS] {name}")
