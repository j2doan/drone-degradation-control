"""Self-test for select_d2.py: seed sets, candidate checks, k and rep rules, reports.

Nothing is flown. Needs the MuJoCo venv (numpy, pandas, optuna).

Run: .venv-mujoco/bin/python training/d2_residual_ppo_memory/test_select_d2.py
(or with pytest)
"""

import json
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

from training.d1_residual_ppo import selection_weights
from training.d1_residual_ppo.hard_seeds import severe_seeds
from training.d2_residual_ppo_memory import select_d2


def metrics(
    crash_rate, duration=10.0, recovery=3.0, tilt=10.0, smooth=0.04, no_arrival=0.0
):
    return {
        "crash_rate": crash_rate,
        "no_arrival_rate": no_arrival,
        "duration_s": duration,
        "recovery_s": recovery,
        "max_tilt_deg": tilt,
        "smoothness": smooth,
        "final_dist_m": 0.05,
        "alt_loss_m": 0.3,
        "max_dev_m": 0.5,
    }


def test_seed_sets_match_d1():
    val, test = select_d2.seed_lists()
    assert val == list(range(1, 51)) + severe_seeds(51)
    assert test == list(range(301, 351)) + severe_seeds(351)
    assert len(val) == len(test) == 100
    assert not set(val) & set(test), "validation and test seeds overlap"
    assert 0 not in val + test
    print("seeds: validation and test are D1's (100 each, disjoint)")


def test_policy_of_checks_k():
    with tempfile.TemporaryDirectory(dir=select_d2.DRONE_DIR / "data") as tmp:
        run = pathlib.Path(tmp) / "d2_k4_rep0"
        run.mkdir()
        (run / "policy.pt").write_bytes(b"")
        (run / "config.json").write_text(json.dumps({"k": 4}))
        pattern = str(pathlib.Path(tmp).relative_to(select_d2.DRONE_DIR))
        pattern += "/d2_k{k}_rep{rep}"
        assert select_d2.policy_of(pattern, 4, 0) == run / "policy.pt"
        (run / "config.json").write_text(json.dumps({"k": 2}))
        for k, rep in ((4, 0), (4, 1)):  # wrong k in config.json; missing run
            try:
                select_d2.policy_of(pattern, k, rep)
            except SystemExit:
                continue
            raise AssertionError("expected SystemExit")
    print("candidates: a config.json with another k, or a missing run, is refused")


def test_choose_k():
    w = selection_weights
    gate = selection_weights.CRASH_GATE
    # k=8 is faster but above the gate; k=2 is within the gate and better than k=4
    cands = [
        select_d2.candidate(2, {0: metrics(gate / 2, duration=8.0)}),
        select_d2.candidate(4, {0: metrics(gate / 2), 1: metrics(gate / 2)}),
        select_d2.candidate(8, {0: metrics(gate * 3, duration=5.0)}),
    ]
    best, passed = select_d2.choose_k(cands, 4, w)
    assert passed and best["k"] == 2, best
    assert next(c for c in cands if c["k"] == 4)["S"] == 1.0, "S of ref_k must be 1"
    # k=2 is faster and within the crash gate, but above the no-arrival gate
    arrival = selection_weights.ARRIVAL_GATE
    cands = [
        select_d2.candidate(2, {0: metrics(0.0, duration=5.0, no_arrival=arrival * 2)}),
        select_d2.candidate(4, {0: metrics(0.0, no_arrival=arrival / 2)}),
    ]
    best, passed = select_d2.choose_k(cands, 4, w)
    assert passed and best["k"] == 4, best
    # nothing within the gates: the lowest crash rate wins
    cands = [
        select_d2.candidate(2, {0: metrics(0.20, duration=5.0)}),
        select_d2.candidate(4, {0: metrics(0.10)}),
    ]
    best, passed = select_d2.choose_k(cands, 4, w)
    assert not passed and best["k"] == 4, best
    print("rule: both gates on the mean, then lowest S; fallback lowest crash rate")


def test_ship_rep():
    w = selection_weights
    gate = selection_weights.CRASH_GATE
    arrival = selection_weights.ARRIVAL_GATE
    # rep 0 is fastest but above the crash gate, rep 1 above the no-arrival gate;
    # of the reps within both gates, rep 3 has the lower S
    best = select_d2.candidate(
        4,
        {
            0: metrics(gate * 2, duration=5.0),
            1: metrics(0.0, duration=6.0, no_arrival=arrival * 2),
            2: metrics(0.0, duration=10.0),
            3: metrics(0.0, duration=8.0),
        },
    )
    rep, s = select_d2.ship_rep(best, best["mean"], w)
    assert rep == 3, rep
    assert s < float(select_d2.score(best["per_seed"][2], best["mean"], w)), s
    # no rep within both gates: the lowest crash rate
    best = select_d2.candidate(4, {0: metrics(0.3), 1: metrics(0.1), 2: metrics(0.2)})
    assert select_d2.ship_rep(best, best["mean"], w)[0] == 1
    print("shipped rep: lowest per-rep S within both gates; fallback lowest crash rate")


def test_report_row():
    row = select_d2.report_row(
        "D2", [metrics(0.08, no_arrival=0.01), metrics(0.10, no_arrival=0.03)]
    )
    assert row[0] == "D2"
    assert row[1] == "9.0% ± 1.0%", row[1]
    assert row[2] == "2.0% ± 1.0%", row[2]
    assert row[3] == "10.0 s ± 0.0 s", row[3]
    assert select_d2.report_row("D0", [metrics(0.26)])[1] == "26.0%"
    print("report: D1-table columns with mean ± std over reps")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("ALL SELECT D2 TESTS PASSED")
