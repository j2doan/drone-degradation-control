"""Self-test for fixed_size_flights.py.

Run: python training/shared/test_fixed_size_flights.py (or with pytest)

Flies D0 and the shipped D1, D2 and D3 in MuJoCo (needs the MuJoCo venv: torch and
mujoco). Checks that D0 and the shipped D3 hold seed 51 at a 30% thrust loss and crash
at 60%, that every documented column is there, that the rows keep the order of the
runs, and that a test seed is refused. The test seeds above 300 are never flown.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

from training.shared import fixed_size_flights

DRONE_DIR = pathlib.Path(__file__).resolve().parents[2]
RUNS = {
    "d0": ("D0", None),
    "d1": ("D1", DRONE_DIR / "training/d1_residual_ppo/policy.pt"),
    "d2": ("D2", DRONE_DIR / "training/d2_residual_ppo_memory/policy.pt"),
    "d3": ("D3", DRONE_DIR / "training/d3_ppo_no_controller/policy.pt"),
}
COLUMNS = [
    "kind",
    "run",
    "seed",
    "loss",
    "motor",
    "onset_s",
    "duration_s",
    "crashed",
    "crash_after_onset_s",
    "reached_b",
    "time_to_b_s",
    "final_dist_to_b_m",
    "alt_loss_m",
    "feasible",
]


def test_grid():
    flights = fixed_size_flights.fly_grid(RUNS, seeds=[51], losses=[0.30, 0.60], jobs=2)
    assert list(flights.columns) == COLUMNS
    assert list(flights["run"].unique()) == list(RUNS)
    assert len(flights) == len(RUNS) * 2
    for run in ("d0", "d3"):
        mild = flights[(flights["run"] == run) & (flights["loss"] == 0.30)].iloc[0]
        severe = flights[(flights["run"] == run) & (flights["loss"] == 0.60)].iloc[0]
        assert not mild["crashed"], run
        assert severe["crashed"], run
        assert severe["crash_after_onset_s"] >= 0.0
    assert flights[flights["loss"] == 0.30]["feasible"].all()
    assert not flights[flights["loss"] == 0.60]["feasible"].any()


def test_worker_in_process():
    fixed_size_flights.start_worker({"d0": RUNS["d0"]})
    metrics, log = fixed_size_flights.fly_one(
        51, fixed_size_flights.WORKER["drones"]["d0"], 0.30
    )
    assert metrics["fault_loss"] == 0.30
    assert len(log) > 100


def test_test_seed_refused():
    try:
        fixed_size_flights.fly_one(301, None, 0.30)
    except ValueError:
        return
    raise AssertionError("seed 301 was flown")


if __name__ == "__main__":
    test_grid()
    test_worker_in_process()
    test_test_seed_refused()
    print("[PASS] test_fixed_size_flights")
