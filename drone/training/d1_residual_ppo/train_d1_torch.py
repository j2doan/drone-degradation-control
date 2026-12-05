"""Train D1 (PID + residual PPO) with training/shared/ppo.py instead of rsl_rl.

train_d1.py needs rsl_rl, which comes with Isaac Lab. This script trains the same D1,
with the same reward (rewards.py), simulator and PPO settings, using the plain-PyTorch
PPO that D3 is trained with: the MuJoCo venv is enough, and a CPU will do. It serves
as a check of that PPO against rsl_rl's on a known case (the shipped D1), and for
anyone without an Isaac installation.

Output in data/d1/<name>/: policy.pt (flown with 03_fly_batch.py --d1), config.json,
progress.csv and model_<iteration>.pt checkpoints.

By default it uses ppo.py's defaults, which differ from rsl_rl in six ways (listed in
training/shared/ppo.py). --without_additions switches off the two that D3 adds on
purpose; --rsl_rl switches off all six. config.json records the settings used. The D1
runs that near_limit.py and crash_curves.py compare were trained with --rsl_rl
(train_near_limit_policies.sh in training/d3_ppo_no_controller/ trains them all).

Usage (from the drone folder; .venv-mujoco/Scripts/python on Windows):
    .venv-mujoco/bin/python training/d1_residual_ppo/train_d1_torch.py --name my_run
    .venv-mujoco/bin/python training/d1_residual_ppo/train_d1_torch.py --name my_run2 \\
        --rsl_rl
"""

import argparse
import json
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import torch

from training.d1_residual_ppo import rewards
from training.shared import ppo
from training.shared.batched_sim import BatchedDroneSim

DRONE_DIR = pathlib.Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--name", required=True, help="Output: data/d1/<name>/")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--num_envs", type=int, default=4096, help="Drones at once.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--net_device", help="Where the networks train, e.g. mps.")
    parser.add_argument("--threads", type=int, help="CPU threads (default: torch's).")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--print_every", type=int, default=25)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument(
        "--without_additions",
        action="store_true",
        help="Switch off ppo.py's two additions only: the small start of the actor's "
        "last layer and the undoing of update steps that go too far. The other "
        "differences from rsl_rl stay.",
    )
    variant.add_argument(
        "--rsl_rl",
        action="store_true",
        help="Train like rsl_rl: all six settings of ppo.RSL_RL (see "
        "training/shared/ppo.py for the differences).",
    )
    args = parser.parse_args()
    settings = dict(ppo.SETTINGS)
    if args.without_additions:
        settings.update(last_layer_scale=1.0, max_kl=None)
    if args.rsl_rl:
        settings.update(ppo.RSL_RL)
    if args.threads:
        torch.set_num_threads(args.threads)
    run_dir = DRONE_DIR / "data" / "d1" / args.name
    if run_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"[ERROR] {run_dir} already exists.")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    torch.manual_seed(args.seed)
    sim = BatchedDroneSim(
        args.num_envs, rewards=rewards, device=args.device, seed=args.seed
    )
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "rewards": sim.reward_weights,
                "ppo": settings,
                "args": vars(args),
                "observation_size": sim.num_obs,
                "torch": torch.__version__,
            },
            indent=2,
        )
    )

    def report(row):
        if row["iteration"] % args.print_every and row["iteration"] != args.iterations:
            return
        print(
            f"[TRAIN] it {row['iteration']:5d}  {row['seconds']:6.0f} s  "
            f"reward/step {row['reward_per_step']:8.3f}  "
            f"crashes/1000 steps {row['crashes_per_1000_steps']:6.3f}  "
            f"std {row['action_std']:.3f}",
            flush=True,
        )

    ppo.train(
        sim,
        run_dir,
        args.iterations,
        seed=args.seed,
        settings=settings,
        on_iteration=report,
        device=args.net_device,
    )
    print(f"[RESULT] trained D1 -> {run_dir / 'policy.pt'}")


if __name__ == "__main__":
    main()
