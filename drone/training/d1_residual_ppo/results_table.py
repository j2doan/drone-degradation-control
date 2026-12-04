"""The selection metrics of one policy and its score S (used by tune_d1.py and
select_d1.py). Seed 0 is the healthy flight; seeds > 0 are the faulted flights.
"""

import math

import pandas as pd


def policy_metrics(df: pd.DataFrame) -> dict:
    """Metrics of one policy from its summary rows (seed 0 = healthy, > 0 faulted).

    crash_rate is survivable_crashes / survivable_faults. no_arrival_rate is the share
    of survivable faults whose flight did not crash but never came within the arrival
    distance of B. The other metrics are over the faulted flights that did not crash.
    A flight that never arrives counts its
    whole duration as time to arrive; one that never recovers counts the time from
    the fault onset to its end. A summary without the duration_s or max_tilt_deg
    column gives NaN for the metrics that need it.
    """
    nan = float("nan")
    faulted = df[df["seed"] > 0]
    crashed = faulted["crashed"].astype(bool)
    feasible = faulted["fault_feasible"].astype(bool)
    survivable = int(feasible.sum())
    survivable_crashes = int((crashed & feasible).sum())
    no_arrival = int((~crashed & feasible & faulted["time_to_arrive"].isna()).sum())
    ok = faulted[~crashed]
    duration = ok["duration_s"] if "duration_s" in ok else pd.Series(nan, ok.index)
    tilt = ok["max_tilt_deg"] if "max_tilt_deg" in ok else pd.Series(nan, ok.index)
    healthy = df[df["seed"] == 0]["final_dist_to_B"]
    return {
        "seeds": len(df),
        "survivable_faults": survivable,
        "crashes": int(crashed.sum()),
        "survivable_crashes": survivable_crashes,
        "crash_rate": survivable_crashes / survivable if survivable else nan,
        "no_arrival_rate": no_arrival / survivable if survivable else nan,
        "duration_s": (
            ok["time_to_arrive"].fillna(duration).median()
            if "duration_s" in ok
            else nan
        ),
        "recovery_s": ok["recovery_time"]
        .fillna(duration - ok["fault_onset_t"])
        .median(),
        "max_tilt_deg": tilt.median(),
        "smoothness": ok["smoothness"].median(),
        "final_dist_m": ok["final_dist_to_B"].median(),
        "alt_loss_m": ok["max_alt_loss_after_fault"].mean(),
        "max_dev_m": ok["max_deviation"].median(),
        "healthy_final_dist_m": healthy.iloc[0] if len(healthy) else nan,
    }


def score(m: dict, ref: dict, weights) -> float:
    """S = sum(w * m[k] / ref[k]) / sum(w); 1.0 = as good as ref, lower is better.

    A metric that is NaN in both m and ref (not logged) is left out of the sum.
    """
    terms = {
        "duration_s": weights.W_DURATION,
        "recovery_s": weights.W_RECOVERY,
        "max_tilt_deg": weights.W_MAX_TILT,
        "smoothness": weights.W_SMOOTHNESS,
    }
    total = norm = 0.0
    for key, w in terms.items():
        if w == 0:
            continue
        if math.isnan(m[key]) and math.isnan(ref[key]):
            continue
        if not ref[key] > 0:  # also catches NaN
            raise ValueError(f"reference {key} must be > 0, got {ref[key]}")
        total += w * m[key] / ref[key]
        norm += w
    return total / norm
