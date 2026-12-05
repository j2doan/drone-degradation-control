"""Fly controllers at fixed fault sizes in MuJoCo and return one row per flight.

Each seed fixes a route, a faulty motor and its onset, the IMU noise and the motor
parameters (the fault the seed would draw for 03_fly_batch.py --fault random). Here the
faulty motor loses a fixed fraction of its thrust instead, the same fraction for every
controller, so the flights of two controllers differ only in the controller.

A controller is named by `run` and described by (kind, policy file): kind is "D0" (the
PID, no file), "D1", "D2" or "D3". The flights run in worker processes, one MuJoCo
world and one set of loaded policies in each. Seeds above 300 are the test seeds and
are refused.

Rows: kind, run, seed, loss, motor, onset_s, duration_s, crashed, crash_after_onset_s,
reached_b, time_to_b_s, final_dist_to_b_m, alt_loss_m, feasible (a level hover is
possible at that loss). A flight crashes by the pipeline's rule (height below 0.30 m
after 0.5 s, or tilt above 60 degrees); it reaches B if it does not crash and comes
within 0.10 m of B.

Usage (from the drone folder; .venv-mujoco/Scripts/python on Windows):
    from training.shared import fixed_size_flights
    runs = {"d0": ("D0", None), "d3": ("D3", pathlib.Path("training/.../policy.pt"))}
    flights = fixed_size_flights.fly_grid(runs, seeds=[51, 52], losses=[0.48], jobs=4)
"""

import argparse
import dataclasses
import json
import multiprocessing
import pathlib
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import numpy as np
import pandas as pd
from analysis.metrics import compute_metrics
from core import flight_setup
from core.drone_registry import DRONES
from core.flight_setup import MAX_MOTOR_THRUST
from faults.thrust_loss import sample_fault
from paths.curve import sample_path

from training.shared.crash_stats import MAX_SEED

DRONE_DIR = pathlib.Path(__file__).resolve().parents[2]
D2_DIR = DRONE_DIR / "training" / "d2_residual_ppo_memory"
# columns of the flight table rounded to these decimals (times are steps of 0.01 s)
ROUND = {
    "onset_s": 2,
    "duration_s": 2,
    "crash_after_onset_s": 2,
    "time_to_b_s": 2,
    "final_dist_to_b_m": 4,
    "alt_loss_m": 4,
}
WORKER = {}  # each worker process's MuJoCo world and loaded controllers


def flight_args(fault: str) -> argparse.Namespace:
    """The options of `03_fly_batch.py --sim mujoco --headless --fault <fault>`."""
    return argparse.Namespace(
        sim="mujoco",
        speed=0.5,
        hold=3.0,
        max_steps=-1,
        controller="pid",
        fault=fault,
        fault_motor=0,
        fault_loss=0.25,
        fault_onset=4.0,
        max_thrust=MAX_MOTOR_THRUST,
        headless=True,
        visualizer=[],
        device="cpu",
    )


def load_drones(runs: dict) -> dict:
    """{run: DroneSpec} with each policy loaded."""
    from training.d2_residual_ppo_memory.history_policy import HistoryPolicy
    from training.shared.load_policy import ThrustPolicy, TorchScriptPolicy

    k = json.loads((D2_DIR / "policy_config.json").read_text())["k"]
    out = {}
    for run, (kind, path) in runs.items():
        if kind == "D0":
            out[run] = DRONES["d0"]
        elif kind == "D1":
            policy = TorchScriptPolicy(path)
            out[run] = dataclasses.replace(DRONES["d1"], policy=policy)
        elif kind == "D2":
            policy = HistoryPolicy(TorchScriptPolicy(path), k)
            out[run] = dataclasses.replace(DRONES["d2"], policy=policy)
        elif kind == "D3":
            out[run] = dataclasses.replace(DRONES["d3"], policy=ThrustPolicy(path))
        else:
            raise ValueError(f"{run}: unknown kind {kind!r}")
    return out


def start_worker(runs: dict) -> None:
    import torch

    torch.set_num_threads(1)  # one core per worker
    holder = SimpleNamespace(viewer=None)
    WORKER["world"] = flight_setup.make_world(flight_args("fixed"), holder)
    WORKER["drones"] = load_drones(runs)


def fly_one(seed: int, drone, loss: float) -> tuple:
    """One flight of the seed with its faulty motor losing `loss`.

    Returns (the pipeline's metrics of the flight, its step log). Needs a worker's
    world, so it is called from start_worker's process or after start_worker().
    """
    if not 1 <= seed <= MAX_SEED:
        raise ValueError(f"seed {seed}: the test seeds are not flown here")
    args = flight_args("fixed")
    own = sample_fault(seed, sample_path(seed).travel_time(args.speed))
    args.fault_motor, args.fault_onset, args.fault_loss = own.motor, own.onset_t, loss
    flight = flight_setup.prepare_flight(args, WORKER["world"], seed, drone)
    rows = list(flight_setup.fly(args, WORKER["world"], flight))
    df = pd.DataFrame(rows, columns=flight_setup.STATE_COLUMNS)
    start, goal = ([float(v) for v in p] for p in (flight.path.start, flight.path.goal))
    metrics = compute_metrics(df, start, goal)
    metrics["fault_feasible"] = flight.feasibility["feasible"]
    return metrics, df


def row_of(m: dict) -> dict:
    """The columns of one flight's row from its metrics."""
    return {
        "motor": int(m["fault_motor"]),
        "onset_s": m["fault_onset_t"],
        "duration_s": m["duration_s"],
        "crashed": bool(m["crashed"]),
        "crash_after_onset_s": m["crash_t"] - m["fault_onset_t"],
        "reached_b": bool(not m["crashed"] and not np.isnan(m["time_to_arrive"])),
        "time_to_b_s": m["time_to_arrive"],
        "final_dist_to_b_m": m["final_dist_to_B"],
        "alt_loss_m": m["max_alt_loss_after_fault"],
        "feasible": bool(m["fault_feasible"]),
    }


def fly_task(task: tuple) -> list:
    """Every controller on one seed with one fault size: one row per controller."""
    seed, loss, runs = task
    rows = []
    for run, drone in WORKER["drones"].items():
        metrics, _ = fly_one(seed, drone, loss)
        if metrics["fault_loss"] != loss:
            raise RuntimeError(f"seed {seed}, {run}: flew {metrics['fault_loss']}")
        base = {"kind": runs[run][0], "run": run, "seed": seed, "loss": loss}
        rows.append({**base, **row_of(metrics)})
    return rows


def fly_grid(runs: dict, seeds, losses, jobs: int = 4) -> pd.DataFrame:
    """Every controller of `runs` on every seed at every fault size in `losses`.

    Rows come back in the order of `runs`, then by seed and fault size.
    """
    missing = [f"{run}: {p}" for run, (_, p) in runs.items() if p and not p.is_file()]
    if missing:
        raise FileNotFoundError("no policy file for " + "; ".join(missing))
    tasks = [(seed, loss, runs) for seed in seeds for loss in losses]
    total = len(runs) * len(tasks)
    print(f"[FLY] {len(runs)} runs x {len(tasks)} flights each = {total}", flush=True)
    rows, start = [], time.time()
    every = max(1, len(tasks) // 20)
    context = multiprocessing.get_context("spawn")
    with context.Pool(jobs, initializer=start_worker, initargs=(runs,)) as pool:
        for k, part in enumerate(pool.imap_unordered(fly_task, tasks), 1):
            rows += part
            if k % every == 0 or k == len(tasks):
                spent = time.time() - start
                print(f"[FLY] {k}/{len(tasks)} done, {spent:.0f} s", flush=True)
    df = pd.DataFrame(rows).sort_values(["seed", "loss"]).reset_index(drop=True)
    order = {run: i for i, run in enumerate(runs)}
    df = df.sort_values("run", key=lambda c: c.map(order), kind="stable")
    return df.round(ROUND).reset_index(drop=True)
