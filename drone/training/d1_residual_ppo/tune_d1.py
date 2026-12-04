"""Search the D1 reward weights with multi-objective TPE (Optuna), one trial at a time.

A trial draws the 7 reward weights and trains D1 once per rep: the same weights with
another PPO random seed (--seed of train_d1.py; the training flights themselves always
use flight seeds >= 1,000,000). Outputs are named model<trial>_rep<k>. It flies every
policy on the validation seeds in MuJoCo and records two objectives, both minimised:
the crash rate on survivable faults and the score S of selection_weights.py against
the reference (trial 0, the weights in rewards.py, which has S = 1.0). The study is
stored in data/d1/selection/study.log, so a restarted run continues where it stopped.

--confirm retrains the Pareto-front trials with more training seeds and writes
data/d1/selection/confirmed.json, which select_d1.py ranks.

Usage (from the drone folder):
    # search until 40 trials are done or the clock passes 07:30
    .venv-mujoco/Scripts/python.exe training/d1_residual_ppo/tune_d1.py \
        --trials 40 --stop_at 07:30
    # more training seeds for the 5 best Pareto trials
    .venv-mujoco/Scripts/python.exe training/d1_residual_ppo/tune_d1.py --confirm
"""

import argparse
import datetime
import json
import pathlib
import subprocess
import sys
import types
import warnings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import numpy as np
import optuna
import pandas as pd
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import TrialState

from training.d1_residual_ppo import rewards, selection_weights
from training.d1_residual_ppo.hard_seeds import severe_seeds
from training.d1_residual_ppo.results_table import policy_metrics, score

DRONE_DIR = pathlib.Path(__file__).resolve().parents[2]
SEL = DRONE_DIR / "data" / "d1" / "selection"
LOGS = SEL / "logs"
STUDY_NAME = "d1_selection"

# name: (sign, low, high) of the weight's magnitude, sampled log-uniformly
SPACE = {
    "STILL_IN_AIR": (+1, 0.3, 3),
    "DISTANCE_OFF_TARGET": (-1, 0.3, 5),
    "TILTING": (-1, 0.05, 3),
    "SPINNING": (-1, 1e-4, 0.1),
    "CORRECTION_SIZE": (-1, 0.005, 0.5),
    "LATE_TO_B": (-1, 0.1, 5),
    "CRASHING": (-1, 20, 1000),
}
CONFIRM_SEEDS = [2, 3, 4]
NO_SCORE = 10.0  # S of a trial whose faulted flights all crashed


def weights():
    """The score weights: a copy of the selection_weights.py module's W_* values."""
    return types.SimpleNamespace(**vars(selection_weights))


def seed_lists():
    """(validation, test) seeds; written to data/d1/selection/ on the first call."""
    val = list(range(1, 51)) + severe_seeds(51)
    test = list(range(301, 351)) + severe_seeds(351)
    SEL.mkdir(parents=True, exist_ok=True)
    for name, seeds in (("validation", val), ("test", test)):
        f = SEL / f"seeds_{name}.txt"
        if not f.exists():
            f.write_text(" ".join(map(str, seeds)) + "\n")
    return val, test


def log(msg):
    print(f"[{datetime.datetime.now().astimezone():%H:%M:%S}] {msg}", flush=True)


def bash(args, logfile, wait=True):
    """Run `bash run.sh <args>` in the drone folder with its output in logfile."""
    logfile.parent.mkdir(parents=True, exist_ok=True)
    f = open(logfile, "w")  # noqa: SIM115 (closed with the process in finish_eval)
    p = subprocess.Popen(
        ["bash", "run.sh", *args], cwd=DRONE_DIR, stdout=f, stderr=subprocess.STDOUT
    )
    p.log_file = f
    if wait:
        p.wait()
        f.close()
    return p


# ---------------------------------------------------------------- evaluation
def start_eval(name, seeds, jobs, root="d1/selection_val", policy=None):
    """Fly the policy (D0 if None) on the seeds in `jobs` parallel chunks."""
    chunks = [c.tolist() for c in np.array_split(seeds, min(jobs, len(seeds)))]
    procs = []
    for j, chunk in enumerate(chunks):
        drone = ["--drones", "d0"] if policy is None else ["--drones", "d1", "--d1"]
        if policy is not None:
            drone.append(str(policy.relative_to(DRONE_DIR)))
        args = [
            "03_fly_batch.py",
            *("--sim", "mujoco"),
            *("--name", f"{root}/{name}/part{j}"),
            "--seeds",
            *map(str, chunk),
            "--headless",
            *drone,
            "--overwrite",
        ]
        procs.append(
            bash(args, LOGS / f"{root}_{name}_{j}.log".replace("/", "_"), False)
        )
    return root, name, procs


def finish_eval(handle):
    """Wait for the chunks, merge their summary.csv, return the policy metrics."""
    root, name, procs = handle
    codes = []
    for p in procs:
        codes.append(p.wait())
        p.log_file.close()
    out = DRONE_DIR / "data" / root / name
    parts = [out / f"part{j}" / "summary.csv" for j in range(len(procs))]
    if any(codes) or not all(f.is_file() for f in parts):
        raise RuntimeError(f"evaluation of {root}/{name} failed (logs in {LOGS})")
    pd.concat([pd.read_csv(f) for f in parts]).to_csv(out / "summary.csv", index=False)
    return metrics_of(out / "summary.csv")


def metrics_of(summary):
    df = pd.read_csv(summary)
    return {k: float(v) for k, v in policy_metrics(df).items()}


# ------------------------------------------------------------------ training
def train(name, seed, iterations, reward_flags):
    """Train one policy; keep only the last model_*.pt of the run."""
    log_file = LOGS / f"{name.split('/')[-1]}_train.log"
    args = ["training/d1_residual_ppo/train_d1.py", "--name", f"selection_train/{name}"]
    args += ["--iterations", str(iterations), "--seed", str(seed), "--overwrite"]
    code = bash(args + reward_flags, log_file).returncode
    run = DRONE_DIR / "data" / "d1" / "selection_train" / name
    if code or not (run / "policy.pt").is_file():
        raise RuntimeError(f"training of {name} failed: {log_file}")
    models = sorted(run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    for m in models[:-1]:
        m.unlink()
    return run / "policy.pt"


def train_and_eval(n, seeds, args, flags, val, per_seed):
    """Train and evaluate trial n for each seed; the evaluation of one seed overlaps
    the training of the next. Fills per_seed {seed: metrics}; skips a seed whose
    evaluation summary exists."""
    pending = {}
    for k in seeds:
        name = f"model{n:03d}_rep{k}"
        summary = DRONE_DIR / "data" / "d1" / "selection_val" / name / "summary.csv"
        if summary.is_file():
            per_seed[k] = metrics_of(summary)
            continue
        log(f"{name}: train start")
        policy = train(name, k, args.iterations, flags)
        log(f"{name}: train done")
        pending[k] = start_eval(name, val, args.jobs, policy=policy)
    for k, handle in pending.items():
        per_seed[k] = finish_eval(handle)
        log(f"model{n:03d}_rep{k}: eval done")


def mean_metrics(dicts):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {k: float(np.nanmean([d[k] for d in dicts])) for k in dicts[0]}


def reward_args(rewards_signed):
    out = []
    for k, v in rewards_signed.items():
        out += ["--reward", f"{k}={v!r}"]
    return out


# -------------------------------------------------------------------- search
def make_study():
    path = str(SEL / "study.log")
    # the default symlink lock fails on Windows
    lock = JournalFileOpenLock(path)
    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=JournalStorage(JournalFileBackend(path, lock_obj=lock)),
        directions=["minimize", "minimize"],
        sampler=optuna.samplers.TPESampler(
            seed=0, n_startup_trials=10, multivariate=True
        ),
        load_if_exists=True,
    )
    # a crash leaves its trial RUNNING; it can never finish
    for t in study.get_trials(states=(TrialState.RUNNING,)):
        study.tell(t.number, state=TrialState.FAIL)
    return study


def search(study, args, val):
    if not study.trials:
        study.enqueue_trial({k: abs(getattr(rewards, k)) for k in SPACE})
    stop = None
    if args.stop_at:
        h, m = map(int, args.stop_at.split(":"))
        now = datetime.datetime.now().astimezone()
        stop = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if stop <= now:
            stop += datetime.timedelta(days=1)
    done = 0
    while done < args.trials and not (
        stop and datetime.datetime.now().astimezone() >= stop
    ):
        trial = study.ask()
        n = trial.number
        signed = {
            k: sign * trial.suggest_float(k, lo, hi, log=True)
            for k, (sign, lo, hi) in SPACE.items()
        }
        log(f"model{n:03d}: rewards {signed}")
        per_seed = {}
        try:
            train_and_eval(
                n, args.train_seeds, args, reward_args(signed), val, per_seed
            )
        except RuntimeError as e:
            log(f"model{n:03d}: FAIL {e}")
            study.tell(trial, state=TrialState.FAIL)
            continue
        mean = mean_metrics([per_seed[k] for k in args.train_seeds])
        if "reference" not in study.user_attrs:
            study.set_user_attr("reference", mean)
        s = float(score(mean, study.user_attrs["reference"], weights()))
        if np.isnan(s):
            # every faulted flight crashed: no metrics to score, so record it as far
            # worse than the reference instead of dropping the trial
            s = NO_SCORE
        trial.set_user_attr("rewards", signed)
        trial.set_user_attr(
            "per_seed", [{"train_seed": k, **per_seed[k]} for k in args.train_seeds]
        )
        trial.set_user_attr("mean", mean)
        study.tell(trial, [mean["crash_rate"], s])
        done += 1
        log(
            f"model{n:03d}: crash_rate {mean['crash_rate']:.4f} S {s:.4f}, "
            f"Pareto size {len(study.best_trials)}"
        )


# ------------------------------------------------------------------- confirm
def confirm(study, args, val):
    ref = study.user_attrs["reference"]
    best = sorted(study.best_trials, key=lambda t: tuple(t.values))[: args.top]
    out = []
    for t in best:
        n = t.number
        per_seed = {d["train_seed"]: d for d in t.user_attrs["per_seed"]}
        per_seed = {
            k: {m: v for m, v in d.items() if m != "train_seed"}
            for k, d in per_seed.items()
        }
        new = {}
        flags = reward_args(t.user_attrs["rewards"])
        try:
            train_and_eval(n, args.confirm_seeds, args, flags, val, new)
        except RuntimeError as e:
            log(f"model{n:03d}: confirm FAIL {e}")
            continue
        per_seed.update(new)
        mean = mean_metrics(list(per_seed.values()))
        out.append(
            {
                "trial": n,
                "rewards": t.user_attrs["rewards"],
                "per_seed": {str(k): v for k, v in sorted(per_seed.items())},
                "mean": mean,
                "crash_rate": mean["crash_rate"],
                "S": float(score(mean, ref, weights())),
            }
        )
        log(
            f"model{n:03d}: confirmed crash_rate {mean['crash_rate']:.4f} "
            f"S {out[-1]['S']:.4f}"
        )
        (SEL / "confirmed.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--trials", type=int, default=1000, help="Trials to finish now.")
    ap.add_argument("--stop_at", help="HH:MM; start no new trial after this time.")
    ap.add_argument("--iterations", type=int, default=1000)
    ap.add_argument("--train_seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--jobs", type=int, default=4, help="Parallel flight chunks.")
    ap.add_argument("--val_limit", type=int, help="Fly only the first K val seeds.")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--confirm_seeds", type=int, nargs="+", default=CONFIRM_SEEDS)
    args = ap.parse_args()
    val, _ = seed_lists()
    val = val[: args.val_limit]
    study = make_study()
    if args.confirm:
        confirm(study, args, val)
    else:
        search(study, args, val)


if __name__ == "__main__":
    main()
