"""Self-test for training/d1_residual_ppo/results_table.py (policy_metrics, score).

Run: python training/d1_residual_ppo/test_selection.py (or with pytest)
"""

import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import pandas as pd

from training.d1_residual_ppo import selection_weights
from training.d1_residual_ppo.results_table import policy_metrics, score

NAN = float("nan")
COLS = [
    "seed", "fault_feasible", "crashed", "time_to_arrive", "recovery_time",
    "fault_onset_t", "duration_s", "max_tilt_deg", "smoothness",
    "final_dist_to_B", "max_alt_loss_after_fault", "max_deviation",
]  # fmt: skip
ROWS = [
    # seed, feasible, crashed, arrive, recover, onset, duration, tilt, smooth, ...
    (0, True, False, 10.0, NAN, NAN, 20.0, 5.0, 0.01, 0.02, 0.0, 0.1),
    (1, True, False, 12.0, 2.0, 5.0, 20.0, 10.0, 0.02, 0.03, 0.1, 0.2),
    (2, True, False, NAN, 4.0, 5.0, 20.0, 20.0, 0.04, 0.50, 0.3, 0.6),  # no arrival
    (3, True, False, 14.0, NAN, 6.0, 20.0, 30.0, 0.03, 0.04, 0.2, 0.4),  # no recovery
    (4, True, True, NAN, NAN, 5.0, 8.0, 90.0, 0.09, NAN, 1.0, 1.0),  # survivable crash
    (5, False, True, NAN, NAN, 5.0, 8.0, 90.0, 0.09, NAN, 1.0, 1.0),  # unsurvivable
]


def fake():
    return pd.DataFrame(ROWS, columns=COLS)


def test_counts_and_crash_rate():
    m = policy_metrics(fake())
    assert m["seeds"] == 6
    assert m["survivable_faults"] == 4
    assert m["crashes"] == 2
    assert m["survivable_crashes"] == 1
    assert m["crash_rate"] == 0.25
    # seed 2 flies on but never arrives: it counts here, not as a crash
    assert m["no_arrival_rate"] == 0.25


def test_pick_needs_both_gates():
    from training.d1_residual_ppo.select_d1 import pick

    ref = {"duration_s": 10.0, "recovery_s": 2.0, "max_tilt_deg": 10.0,
           "smoothness": 0.02}  # fmt: skip
    # the better score, but too many flights that never arrive
    late = {**ref, "duration_s": 5.0, "crash_rate": 0.01, "no_arrival_rate": 0.05}
    good = {**ref, "crash_rate": 0.015, "no_arrival_rate": 0.0}
    sets = [{"trial": 1, "mean": late, "crash_rate": 0.01},
            {"trial": 2, "mean": good, "crash_rate": 0.015}]  # fmt: skip
    best, passed = pick(sets, ref, selection_weights)
    assert passed and best["trial"] == 2


def test_censoring():
    m = policy_metrics(fake())
    # ok flights: arrive 12, 20 (censored to duration), 14 -> median 14
    assert m["duration_s"] == 14.0
    # recovery 2, 4, 20 - 6 = 14 (censored) -> median 4
    assert m["recovery_s"] == 4.0
    assert m["max_tilt_deg"] == 20.0
    assert m["smoothness"] == 0.03
    assert m["final_dist_m"] == 0.04
    assert math.isclose(m["alt_loss_m"], 0.2)
    assert m["max_dev_m"] == 0.4


def test_no_faults_gives_nan_rate():
    assert math.isnan(policy_metrics(fake().iloc[:1])["crash_rate"])


def test_score():
    ref = {"duration_s": 10.0, "recovery_s": 2.0, "max_tilt_deg": 10.0,
           "smoothness": 0.02}  # fmt: skip
    assert score(ref, ref, selection_weights) == 1.0
    m = {"duration_s": 5.0, "recovery_s": 4.0, "max_tilt_deg": 10.0,
         "smoothness": 0.01}  # fmt: skip
    # (0.5 + 2.0 + 1.0 + 0.5) / 4
    assert math.isclose(score(m, ref, selection_weights), 1.0)

    class W:
        W_DURATION, W_RECOVERY, W_MAX_TILT, W_SMOOTHNESS = 2.0, 0.0, 1.0, 1.0

    # recovery skipped: (2 * 0.5 + 1.0 + 0.5) / 4
    assert math.isclose(score(m, ref, W), 0.625)


def test_score_rejects_bad_reference():
    ref = {"duration_s": 0.0, "recovery_s": 2.0, "max_tilt_deg": 10.0,
           "smoothness": 0.02}  # fmt: skip
    try:
        score(ref, ref, selection_weights)
    except ValueError:
        return
    raise AssertionError("ValueError expected")


def test_summary_without_tilt_columns():
    m = policy_metrics(fake().drop(columns=["duration_s", "max_tilt_deg"]))
    assert math.isnan(m["duration_s"]) and math.isnan(m["max_tilt_deg"])
    assert m["crash_rate"] == 0.25


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("[PASS] test_selection: all checks passed")
