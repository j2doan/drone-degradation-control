"""Train D3 (PPO, no controller) in the batched simulator and save it as policy.pt.

D3 commands the four motors itself: no PID underneath. It reads the same observation
as D1 and is trained like D1, on thousands of seeded flights at once in
training/shared/batched_sim.py (mode "replace"), with the PPO of training/shared/ppo.py
(D1's algorithm and settings, in plain PyTorch). The reward weights are read from
rewards.py next to this file. No Isaac, no GPU and no rsl_rl are needed: the MuJoCo venv
is enough.

Output in data/d3/<name>/:
    policy.pt: the trained D3 (TorchScript, input normalisation included), flown with
        ./run.sh 03_fly_batch.py --sim mujoco ... --d3 data/d3/<name>/policy.pt
    config.json: reward weights, PPO settings and flags of this run
    progress.csv: one row per PPO iteration; model_<iteration>.pt: checkpoints
An existing data/d3/<name>/ is never overwritten unless --overwrite is given. The one
exception is --resume with a checkpoint inside data/d3/<name>/: the training goes on in
that folder, nothing is deleted, progress.csv loses the rows after the checkpoint's
iteration, and config.json keeps its record and gets one more entry under "resumes".
The simulator's flights are not in the checkpoint, so a resumed training does not
repeat an uninterrupted one exactly (training/shared/ppo.py, train()).

--rsl_rl_update trains with rsl_rl's update (see training/shared/ppo.py for the
differences) and keeps D3's two additions. --rsl_rl_setting NAME takes only that one of
the four settings from rsl_rl (repeatable), to find which of them matters.

Usage (from the drone folder; .venv-mujoco/Scripts/python on Windows):
    # quick check that everything connects (under a minute)
    .venv-mujoco/bin/python training/d3_ppo_no_controller/train_d3.py --name smoke \
        --iterations 10 --num_envs 512
    # a full training
    .venv-mujoco/bin/python training/d3_ppo_no_controller/train_d3.py --name my_run
    # override reward weights from rewards.py for one run
    .venv-mujoco/bin/python training/d3_ppo_no_controller/train_d3.py --name my_run2 \
        --reward COMMAND_CHANGE=-0.2
"""

import argparse
import json
import pathlib
import shutil
import sys
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import torch

from training.d3_ppo_no_controller import rewards
from training.shared import ppo
from training.shared.batched_sim import D3_REWARD_NAMES, BatchedDroneSim

DRONE_DIR = pathlib.Path(__file__).resolve().parents[2]


def ppo_settings(args) -> dict:
    """ppo.SETTINGS with this run's options: --entropy_coef, --init_std, --save_at, and
    the update settings taken from ppo.RSL_RL (all four with --rsl_rl_update, the named
    ones with --rsl_rl_setting). last_layer_scale and max_kl, D3's two additions, are
    never taken from rsl_rl here."""
    settings = dict(ppo.SETTINGS)
    if args.entropy_coef is not None:
        settings["entropy_coef"] = args.entropy_coef
    if args.init_std is not None:
        settings["init_std"] = args.init_std
    from_rsl_rl = list(ppo.CHOICES) if args.rsl_rl_update else args.rsl_rl_setting or []
    settings.update({k: ppo.RSL_RL[k] for k in from_rsl_rl})
    settings["save_at"] = args.save_at
    return settings


def trained_choices(checkpoint: pathlib.Path, iteration: int) -> dict:
    """The ppo.CHOICES settings that trained a checkpoint, from the config.json next to
    it: those of the part of the run that reached `iteration` (the last entry under
    "resumes" that started before it, else the first part). A setting missing from an
    config.json without it has ppo.py's default. {} if there is no config.json."""
    source = checkpoint.parent / "config.json"
    if not source.is_file():
        return {}
    config = json.loads(source.read_text())
    part = config
    for later in config.get("resumes", []):
        if later["from_iteration"] < iteration:
            part = later
    return {k: part.get("ppo", {}).get(k, ppo.SETTINGS[k]) for k in ppo.CHOICES}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--name", required=True, help="Output: data/d3/<name>/")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--num_envs", type=int, default=4096, help="Drones at once.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--net_device",
        help="Where the networks train if not on --device, e.g. mps: an Apple GPU for "
        "the networks while the simulator steps on the CPU.",
    )
    parser.add_argument("--threads", type=int, help="CPU threads (default: torch's).")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--reward",
        action="append",
        metavar="NAME=VALUE",
        help="Override one reward weight from rewards.py; repeatable.",
    )
    parser.add_argument(
        "--healthy_frac",
        type=float,
        default=0.2,
        help="Fraction of episodes flown without a fault (0..1).",
    )
    parser.add_argument("--entropy_coef", type=float, default=None)
    parser.add_argument("--init_std", type=float, default=None)
    parser.add_argument(
        "--resume",
        help="A model_<iteration>.pt to continue training from. If it is in "
        "data/d3/<name>/, the training goes on there without --overwrite and "
        "without deleting anything; --iterations more iterations are trained.",
    )
    parser.add_argument(
        "--rsl_rl_update",
        action="store_true",
        help="Update like rsl_rl: grad_clip, norm_update, shuffle and std_type from "
        "ppo.RSL_RL. D3's two additions stay: last_layer_scale, because an untrained "
        "D3 starts near a hover only with the small last layer, and max_kl, which "
        "prevents a single oversized update from collapsing the policy.",
    )
    parser.add_argument(
        "--rsl_rl_setting",
        action="append",
        choices=sorted(ppo.CHOICES),
        help="Take only this one of --rsl_rl_update's four settings from ppo.RSL_RL "
        "and keep ppo.py's way for the others; repeatable. D3's two additions stay.",
    )
    parser.add_argument(
        "--save_at",
        type=int,
        nargs="+",
        default=[],
        help="Checkpoint these iterations too (every 50th and the last always are).",
    )
    parser.add_argument(
        "--print_every", type=int, default=25, help="Iterations between prints."
    )
    args = parser.parse_args()
    if args.iterations < 1 or args.num_envs < 1:
        parser.error("--iterations and --num_envs must be >= 1")
    if not 0 <= args.healthy_frac <= 1:
        parser.error("--healthy_frac must be between 0 and 1")
    named = args.rsl_rl_setting or []
    if args.rsl_rl_update and named:
        parser.error("--rsl_rl_update takes all four: leave out --rsl_rl_setting")
    if len(set(named)) < len(named):
        parser.error("--rsl_rl_setting names the same setting twice")
    overrides = {}
    for item in args.reward or []:
        name, _, value = item.partition("=")
        try:
            overrides[name] = float(value)
        except ValueError:
            parser.error(f"--reward expects NAME=VALUE with a number, got {item!r}")
        if name not in D3_REWARD_NAMES:
            parser.error(
                f"--reward {name!r} is not one of {', '.join(D3_REWARD_NAMES)}"
            )
    weights = types.SimpleNamespace(
        **{k: overrides.get(k, getattr(rewards, k)) for k in D3_REWARD_NAMES}
    )
    settings = ppo_settings(args)
    if args.threads:
        torch.set_num_threads(args.threads)

    run_dir = DRONE_DIR / "data" / "d3" / args.name
    first, resume_here = 0, False
    if args.resume:
        resume = pathlib.Path(args.resume).resolve()
        if not resume.is_file():
            parser.error(f"--resume {args.resume}: no such file")
        saved = torch.load(str(resume), map_location="cpu", weights_only=True)
        first = saved["iteration"]
        std_type = "log" if "log_std" in saved["model"] else "scalar"
        if std_type != settings["std_type"]:
            parser.error(
                f"{args.resume} stores the standard deviation as std_type "
                f"{std_type!r}; resume it with --rsl_rl_update or --rsl_rl_setting "
                "std_type only if it was trained with one of them"
            )
        trained = trained_choices(resume, first)
        differ = [k for k in trained if trained[k] != settings[k]]
        if differ:
            parser.error(
                f"{args.resume} was trained with "
                + ", ".join(f"{k} {trained[k]!r}" for k in differ)
                + "; resume it with the same settings (--rsl_rl_update or "
                "--rsl_rl_setting)"
            )
        resume_here = resume.parent == run_dir.resolve()
        if args.overwrite and run_dir.resolve() in resume.parents:
            parser.error(
                "--overwrite would delete the checkpoint being resumed; leave it out "
                "to go on in the same folder"
            )
    if resume_here:
        print(f"[INFO] going on from iteration {first} in {run_dir}", flush=True)
    elif run_dir.exists():
        if not args.overwrite:
            raise SystemExit(
                f"[ERROR] {run_dir} already exists. "
                "Pick a new --name, or add --overwrite."
            )
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=resume_here)

    torch.manual_seed(args.seed)
    sim = BatchedDroneSim(
        args.num_envs,
        rewards=weights,
        device=args.device,
        seed=args.seed,
        healthy_frac=args.healthy_frac,
        mode="replace",
    )
    record = {
        "rewards": sim.reward_weights,
        "ppo": settings,
        "args": vars(args),
        "observation_size": sim.num_obs,
        "torch": torch.__version__,
    }
    config_file = run_dir / "config.json"
    if resume_here and config_file.exists():
        # keep the record of the first part; add this part's under "resumes"
        config = json.loads(config_file.read_text())
        for part in ("rewards", "ppo"):
            # a setting missing from config.json has ppo.py's default
            before = {**(ppo.SETTINGS if part == "ppo" else {}), **config.get(part, {})}
            changed = [
                k
                for k in record[part]
                if k != "save_at" and before.get(k) != record[part][k]
            ]
            if changed:
                print(
                    f"[WARN] {part} differ from config.json in: {', '.join(changed)}",
                    flush=True,
                )
        config.setdefault("resumes", []).append({"from_iteration": first, **record})
    else:
        config = record
    config_file.write_text(json.dumps(config, indent=2))
    print(f"[INFO] reward weights: {sim.reward_weights}", flush=True)

    def report(row):
        last = row["iteration"] == first + args.iterations
        if row["iteration"] % args.print_every and not last:
            return
        print(
            f"[TRAIN] it {row['iteration']:5d}  {row['env_steps'] / 1e6:6.1f}M steps  "
            f"{row['seconds']:6.0f} s  reward/step {row['reward_per_step']:8.3f}  "
            f"crashes/1000 steps {row['crashes_per_1000_steps']:6.3f}  "
            f"flight {row['mean_flight_seconds']:5.1f} s  "
            f"std {row['action_std']:.3f}  lr {row['learning_rate']:.1e}",
            flush=True,
        )

    ppo.train(
        sim,
        run_dir,
        args.iterations,
        seed=args.seed,
        settings=settings,
        resume=args.resume,
        on_iteration=report,
        device=args.net_device,
    )
    print(f"[RESULT] trained D3 -> {run_dir / 'policy.pt'}")


if __name__ == "__main__":
    main()
