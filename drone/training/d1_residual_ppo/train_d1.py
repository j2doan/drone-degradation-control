"""Train D1 (PID + residual PPO) in the batched simulator and save it as policy.pt.

PPO comes from rsl_rl (the library Isaac Lab trains its own robots with); its settings
start from Isaac Lab's ARL Robot 1 drone task. The reward weights are read from
rewards.py next to this file. Thousands of drones fly at once in
training/shared/batched_sim.py; Isaac Sim is never started. run.sh runs it with Isaac
Lab's Python, which has CUDA PyTorch and rsl_rl.

Output in data/d1/<name>/:
    policy.pt: the trained D1 (TorchScript, input normalisation included), flown with
        ./run.sh 03_fly_batch.py ... --d1 data/d1/<name>/policy.pt
    config.json: reward weights, PPO settings and flags of this run
    model_<iteration>.pt: rsl_rl checkpoints; events.out.tfevents.*: TensorBoard logs
An existing data/d1/<name>/ is never overwritten unless --overwrite is given.

Usage (from the drone folder):
    # quick check that everything connects (a minute or two)
    ./run.sh training/d1_residual_ppo/train_d1.py --name smoke --iterations 10 \
        --num_envs 512
    # the settings of the selected D1
    ./run.sh training/d1_residual_ppo/train_d1.py --name my_run --iterations 1000
    # override reward weights from rewards.py for one run
    ./run.sh training/d1_residual_ppo/train_d1.py --name my_run2 --iterations 1000 \
        --reward TILTING=-2 --reward SPINNING=-0.05
"""

import argparse
import copy
import json
import pathlib
import shutil
import sys
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import torch
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from training.d1_residual_ppo import rewards
from training.shared.batched_sim import REWARD_NAMES, BatchedDroneSim

DRONE_DIR = pathlib.Path(__file__).resolve().parents[2]
MLP = {"class_name": "MLPModel", "hidden_dims": [256, 128, 64], "activation": "elu"}
TRAIN_CFG = {
    "num_steps_per_env": 24,
    "save_interval": 50,
    "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
    # the inputs have very different scales (thrust ~3 N, quaternion ~1, IMU ~10)
    "actor": {
        **MLP,
        "obs_normalization": True,
        "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.5},
    },
    "critic": {**MLP, "obs_normalization": True},
    "algorithm": {
        "class_name": "PPO",
        "value_loss_coef": 1.0,
        "use_clipped_value_loss": True,
        "clip_param": 0.2,
        "entropy_coef": 0.001,
        "num_learning_epochs": 4,
        "num_mini_batches": 4,
        "learning_rate": 4.0e-4,
        "schedule": "adaptive",
        # 100 steps per second: 0.99 looks about 1 s ahead, long enough for a recovery
        "gamma": 0.99,
        "lam": 0.95,
        "desired_kl": 0.01,
        "max_grad_norm": 1.0,
    },
    "logger": "tensorboard",
}


class SimForRslRl(VecEnv):
    """The batched simulator in the shape rsl_rl's runner expects."""

    def __init__(self, sim: BatchedDroneSim):
        self.sim, self.cfg = sim, {}
        self.num_envs, self.num_actions = sim.num_envs, sim.num_actions
        self.max_episode_length, self.device = sim.max_steps, sim.device

    @property
    def episode_length_buf(self):
        return self.sim.step_count

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.sim.step_count = value

    def get_observations(self) -> TensorDict:
        return TensorDict({"policy": self.sim.obs}, batch_size=[self.num_envs])

    def step(self, actions):
        obs, reward, crashed, timed_out = self.sim.step(actions)
        extras = {
            # time-outs are not failures: PPO keeps valuing the rest of the flight
            "time_outs": timed_out,
            "log": {
                "/crash_rate_per_step": crashed.float().mean(),
                "/correction_size": actions.clamp(-1, 1).abs().mean(),
            },
        }
        observations = TensorDict({"policy": obs}, batch_size=[self.num_envs])
        return observations, reward, (crashed | timed_out).long(), extras


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--name", required=True, help="Output: data/d1/<name>/")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--num_envs", type=int, default=4096, help="Drones at once.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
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
    args = parser.parse_args()
    if args.iterations < 1 or args.num_envs < 1:
        parser.error("--iterations and --num_envs must be >= 1")
    if not 0 <= args.healthy_frac <= 1:
        parser.error("--healthy_frac must be between 0 and 1")
    overrides = {}
    for item in args.reward or []:
        name, _, value = item.partition("=")
        try:
            overrides[name] = float(value)
        except ValueError:
            parser.error(f"--reward expects NAME=VALUE with a number, got {item!r}")
        if name not in REWARD_NAMES:
            parser.error(f"--reward {name!r} is not one of {', '.join(REWARD_NAMES)}")
    weights = types.SimpleNamespace(
        **{k: overrides.get(k, getattr(rewards, k)) for k in REWARD_NAMES}
    )
    train_cfg = copy.deepcopy(TRAIN_CFG)
    if args.entropy_coef is not None:
        train_cfg["algorithm"]["entropy_coef"] = args.entropy_coef
    if args.init_std is not None:
        train_cfg["actor"]["distribution_cfg"]["init_std"] = args.init_std

    run_dir = DRONE_DIR / "data" / "d1" / args.name
    if run_dir.exists():
        if not args.overwrite:
            raise SystemExit(
                f"[ERROR] {run_dir} already exists. "
                "Pick a new --name, or add --overwrite."
            )
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    torch.manual_seed(args.seed)
    sim = BatchedDroneSim(
        args.num_envs,
        rewards=weights,
        device=args.device,
        seed=args.seed,
        healthy_frac=args.healthy_frac,
    )
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "rewards": sim.reward_weights,
                "train_cfg": train_cfg,
                "args": vars(args),
                "observation_size": sim.num_obs,
                "torch": torch.__version__,
            },
            indent=2,
        )
    )
    print(f"[INFO] reward weights: {sim.reward_weights}")
    runner = OnPolicyRunner(
        SimForRslRl(sim), json.loads(json.dumps(train_cfg)), str(run_dir), args.device
    )
    runner.learn(args.iterations)
    runner.save(str(run_dir / f"model_{args.iterations}.pt"))
    runner.export_policy_to_jit(str(run_dir), "policy.pt")
    print(f"[RESULT] trained D1 -> {run_dir / 'policy.pt'}")


if __name__ == "__main__":
    main()
