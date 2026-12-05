"""Step 3: fly a batch of seeded flights and save them into one folder per run name.

Run (from the drone folder):
    # seed 0 (healthy) + seeds 1-5 (random faults)
    ./run.sh 03_fly_batch.py --name run1 --runs 5 --headless
    # only the healthy flight, with the viewer
    ./run.sh 03_fly_batch.py --name test --runs 0
    # only seeds 3 and 7
    ./run.sh 03_fly_batch.py --name s37 --seeds 3 7 --headless
    # the same batch in MuJoCo (no Isaac)
    ./run.sh 03_fly_batch.py --sim mujoco --name mj1 --runs 5 --headless
    # only D0
    ./run.sh 03_fly_batch.py --name d0_10 --runs 10 --headless --drones d0
    # another trained D1 in place of the shipped one
    ./run.sh 03_fly_batch.py --name d1_10 --runs 10 --headless \
        --d1 data/d1/<name>/policy.pt
    # a trained D2 (k = 4) as well
    ./run.sh 03_fly_batch.py --name d2_10 --runs 10 --headless \
        --d2 data/d2/<name>/policy.pt --d2_k 4
    # a trained D3 (PPO, no controller) as well
    ./run.sh 03_fly_batch.py --sim mujoco --name d3_10 --runs 10 --headless \
        --d3 data/d3/<name>/policy.pt

Each seed has its own random curved path; seeds >= 1 also get a random fault (seed 0 is
the healthy reference). Every available drone flies every seed, or only those named
with --drones: d0 (the PID), d1 (the selected D1 policy shipped in
training/d1_residual_ppo/policy.pt, or the one given with --d1), and, only when given,
d2 (--d2, a policy that sees its last --d2_k observations) and d3 (--d3).
--summary_only writes only manifest.json and summary.csv (for large evaluations).
Output in data/<name>/:
    manifest.json: receipt (simulator, GPU, versions, gains, settings, code hashes)
    summary.csv: one row per seed x drone (path, fault, feasibility, metrics)
    seed<k>/<drone>/flight.csv: one row per physics step (columns = STATE_COLUMNS)
    seed<k>/<drone>/flight.png: distance to B, altitude and motor thrust over time
    seed<k>/<drone>/flight.json: path, fault, feasibility, metrics
An existing data/<name>/ is never overwritten unless --overwrite is given. Plots and
metrics can be redone later without a simulator:
    python analysis/plots.py data/<name>/seed1/d0/flight.csv
"""

import json
import pathlib
import shutil

from core import flight_setup
from core.drone_registry import DRONES

parser = flight_setup.build_parser(__doc__)
parser.add_argument(
    "--name", required=True, help="Run name: everything goes into data/<name>/."
)
parser.add_argument(
    "--runs",
    type=int,
    default=5,
    help="Number of faulted seeds (1..N) besides the healthy seed 0.",
)
parser.add_argument(
    "--seeds",
    type=int,
    nargs="+",
    default=None,
    help="Fly exactly these seeds instead of 0..runs.",
)
parser.add_argument(
    "--overwrite", action="store_true", help="Replace an existing data/<name>/."
)
parser.add_argument(
    "--d1",
    default="training/d1_residual_ppo/policy.pt",
    help="The D1 policy.pt to fly, relative to the drone folder or absolute. Default: "
    "the selected D1 shipped with this folder.",
)
parser.add_argument(
    "--d2",
    default=None,
    help="A D2 policy.pt (training/d2_residual_ppo_memory/train_d2.py) to fly as d2, "
    "relative to the drone folder or absolute. Default: none, d2 does not fly.",
)
parser.add_argument(
    "--d2_k",
    type=int,
    default=4,
    help="Observations the D2 policy was trained to see (its --k). Default: 4.",
)
parser.add_argument(
    "--d3",
    default=None,
    help="A D3 policy.pt (training/d3_ppo_no_controller/train_d3.py) to fly as d3, "
    "relative to the drone folder or absolute. Default: none, d3 does not fly.",
)
parser.add_argument(
    "--summary_only",
    action="store_true",
    help="Write only manifest.json and summary.csv: no per-flight CSV, plot or JSON.",
)
parser.add_argument(
    "--drones",
    nargs="+",
    default=None,
    metavar="NAME",
    help="Fly only these drones (d0..d3). Default: every available drone.",
)
args = flight_setup.parse_args(__doc__, parser)
DRONE_DIR = pathlib.Path(__file__).resolve().parent
# run.sh starts Isaac runs from the Isaac Lab folder, so not from the cwd
args.d1 = DRONE_DIR / args.d1
if not args.d1.is_file():
    parser.error(f"--d1: no file {args.d1}")
for _name in ("d2", "d3"):
    if getattr(args, _name) is not None:
        setattr(args, _name, DRONE_DIR / getattr(args, _name))
        if not getattr(args, _name).is_file():
            parser.error(f"--{_name}: no file {getattr(args, _name)}")
if args.d2_k < 1:
    parser.error("--d2_k must be >= 1")
if args.drones is not None:
    # no duplicates
    args.drones = list(dict.fromkeys(args.drones))
    for name in args.drones:
        if name not in DRONES:
            parser.error(
                f"--drones: unknown drone {name!r}; expected one of {list(DRONES)}"
            )
        if name in ("d2", "d3") and getattr(args, name) is None:
            parser.error(
                f"--drones: {name} needs a trained policy: add --{name} <policy.pt>"
            )

RUN_DIR = DRONE_DIR / "data" / args.name
# no duplicates
SEEDS = (
    list(dict.fromkeys(args.seeds))
    if args.seeds is not None
    else list(range(args.runs + 1))
)
if args.runs < 0 or any(s < 0 for s in SEEDS):
    parser.error("--runs and --seeds must be >= 0")

# Refuse to overwrite an earlier run (checked before the simulator starts).
if RUN_DIR.exists():
    if not args.overwrite:
        raise SystemExit(
            f"[ERROR] {RUN_DIR} already exists. Pick a new --name, or add --overwrite."
        )
    shutil.rmtree(RUN_DIR)


def main():
    from core.drone_registry import available, register_policy
    from training.shared.load_policy import ThrustPolicy, TorchScriptPolicy

    register_policy("d1", TorchScriptPolicy(args.d1))
    if args.d2 is not None:
        from training.d2_residual_ppo_memory.history_policy import HistoryPolicy

        # D2's network sees the last d2_k observations, stacked by HistoryPolicy
        register_policy("d2", HistoryPolicy(TorchScriptPolicy(args.d2), args.d2_k))
    if args.d3 is not None:
        register_policy("d3", ThrustPolicy(args.d3))
    drones = [d for d in available() if args.drones is None or d.name in args.drones]
    # with Isaac the process ends when the `with` block exits, so all saving happens
    # inside it
    with flight_setup.session(args) as physics_cfg:
        world = flight_setup.make_world(args, physics_cfg)
        RUN_DIR.mkdir(parents=True)
        (RUN_DIR / "manifest.json").write_text(
            json.dumps(flight_setup.make_receipt(args), indent=2)
        )
        summary = []
        for seed in SEEDS:
            for drone in drones:
                flight = flight_setup.prepare_flight(args, world, seed, drone)
                print(
                    f"[FLIGHT] seed {seed} {drone.name}: "
                    f"path {flight.path.length:.1f} m, "
                    f"fault {flight.fault.to_dict() if flight.fault else None}, "
                    f"{flight.duration:.1f} s",
                    flush=True,
                )
                rows = list(flight_setup.fly(args, world, flight))
                summary.append(
                    save_flight(RUN_DIR / f"seed{seed}" / drone.name, rows, flight)
                )
                # rewritten after every flight: a batch cut short keeps its rows
                save_summary(summary, final=False)
        save_summary(summary)


def save_flight(folder: pathlib.Path, rows, flight) -> dict:
    """Write flight.csv/.png/.json; return the summary row."""
    import pandas as pd
    from analysis.metrics import compute_metrics
    from analysis.plots import make_plots

    df = pd.DataFrame(rows, columns=flight_setup.STATE_COLUMNS)
    goal = [float(v) for v in flight.path.goal]
    start = [float(v) for v in flight.path.start]
    controller = args.controller if flight.drone.mode == "pid" else flight.drone.label
    if not args.summary_only:
        folder.mkdir(parents=True)
        df.to_csv(folder / "flight.csv", index=False)
        make_plots(
            df,
            start,
            goal,
            folder / "flight.png",
            controller=controller,
            fault_feasible=flight.feasibility["feasible"],
        )
    metrics = compute_metrics(df, start, goal)
    info = {
        "seed": flight.seed,
        "drone": flight.drone.name,
        "drone_label": flight.drone.label,
        "controller": args.controller,
        "start": start,
        "goal": goal,
        "path": flight.path.to_dict(),
        "speed": args.speed,
        "hold": args.hold,
        "max_motor_thrust_n": args.max_thrust,
        "fault": flight.fault.to_dict() if flight.fault is not None else None,
        # could the damaged drone hover? if not, a crash is not the controller's fault
        "feasibility": flight.feasibility,
        "metrics": metrics,
    }
    if not args.summary_only:
        (folder / "flight.json").write_text(json.dumps(info, indent=2))

    print(
        f"[RESULT] seed {flight.seed} {flight.drone.name}: "
        + (
            f"CRASHED at {metrics['crash_t']:.2f} s"
            if metrics["crashed"]
            else f"final {metrics['final_dist_to_B']:.3f} m from B"
        )
        + f" | survivable={flight.feasibility['feasible']}",
        flush=True,
    )
    fault = flight.fault
    return {
        "seed": flight.seed,
        "drone": flight.drone.name,
        "route_length_m": round(flight.path.length, 3),
        "fault_motor": fault.motor if fault else -1,
        "fault_loss": round(fault.loss, 4) if fault else 0.0,
        "fault_onset_s": round(fault.onset_t, 3) if fault else None,
        "fault_feasible": flight.feasibility["feasible"],
        **metrics,
    }


def save_summary(summary, final: bool = True):
    import pandas as pd

    df = pd.DataFrame(summary)
    df.to_csv(RUN_DIR / "summary.csv", index=False)
    if not final:
        return
    faulted = df[df["seed"] > 0]
    print(f"[RESULT] {len(df)} flights -> {RUN_DIR}")
    if len(faulted):
        print(
            f"[RESULT] faulted flights: "
            f"{int(faulted['crashed'].sum())}/{len(faulted)} crashed "
            f"({int((~faulted['fault_feasible']).sum())} physically unsurvivable)"
        )


if __name__ == "__main__":
    main()
