"""Train D2 (PID + residual PPO + memory) in the batched simulator; save policy.pt.

D2 is trained exactly like D1 (training/d1_residual_ppo/train_d1.py): the same
BatchedDroneSim, the same PPO settings (TRAIN_CFG), the same reward weights
(training/d1_residual_ppo/rewards.py) and the same flags. The only difference is the
observation: the actor and the critic see the last k observations of each drone,
stacked oldest -> newest, shape (N, k * len(OBS_NAMES)). When a flight ends (crash or
time-out), that drone's whole history is refilled with the first observation of its
next flight. history_policy.HistoryPolicy stacks the same way in the flight scripts.

Output in data/d2/<name>/:
    policy.pt: the trained network (TorchScript, input normalisation included), taking
        (N, k * len(OBS_NAMES)); flown with
        ./run.sh 03_fly_batch.py ... --drones d2 \
            --d2 data/d2/<name>/policy.pt --d2_k <k>
    config.json: k, reward weights, PPO settings and flags of this run
    model_<iteration>.pt: rsl_rl checkpoints; events.out.tfevents.*: TensorBoard logs
An existing data/d2/<name>/ is never overwritten unless --overwrite is given.

Usage (from the drone folder):
    # quick check that everything connects
    .venv-mujoco/bin/python training/d2_residual_ppo_memory/train_d2.py \
        --name d2_smoke --iterations 10 --num_envs 512 --device cpu
    # D1's settings, k = 4
    ./run.sh training/d2_residual_ppo_memory/train_d2.py --name d2_k4_rep0 \
        --iterations 1000 --seed 0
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
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from training.d1_residual_ppo import rewards
from training.d1_residual_ppo.train_d1 import TRAIN_CFG, SimForRslRl
from training.shared.batched_sim import REWARD_NAMES, BatchedDroneSim

DRONE_DIR = pathlib.Path(__file__).resolve().parents[2]


class HistorySimForRslRl(SimForRslRl):
    """SimForRslRl whose observation is the last k observations of each drone.

    history is (N, k, len(OBS_NAMES)), oldest first. Each step drops the oldest slot
    and appends the newest observation; a drone whose flight ended gets its whole
    history filled with the observation step() returned for it, which is already the
    first observation of its next flight (BatchedDroneSim restarts finished drones).
    """

    def __init__(self, sim: BatchedDroneSim, k: int):
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        super().__init__(sim)
        self.k = k
        # every drone starts a flight: repeat its first observation k times
        self.history = sim.obs.unsqueeze(1).repeat(1, k, 1)

    def stacked(self) -> torch.Tensor:
        """The policy input (N, k * len(OBS_NAMES)), oldest observation first."""
        return self.history.reshape(self.num_envs, -1)

    def get_observations(self) -> TensorDict:
        return TensorDict({"policy": self.stacked()}, batch_size=[self.num_envs])

    def step(self, actions):
        observations, reward, dones, extras = super().step(actions)
        obs = observations["policy"]
        self.history = torch.cat([self.history[:, 1:], obs.unsqueeze(1)], dim=1)
        ended = dones.bool()
        self.history[ended] = obs[ended].unsqueeze(1).expand(-1, self.k, -1)
        return self.get_observations(), reward, dones, extras


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--name", required=True, help="Output: data/d2/<name>/")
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
    parser.add_argument(
        "--k", type=int, default=4, help="Observations kept per drone (memory length)."
    )
    args = parser.parse_args()
    if args.iterations < 1 or args.num_envs < 1:
        parser.error("--iterations and --num_envs must be >= 1")
    if not 0 <= args.healthy_frac <= 1:
        parser.error("--healthy_frac must be between 0 and 1")
    if args.k < 1:
        parser.error("--k must be >= 1")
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

    run_dir = DRONE_DIR / "data" / "d2" / args.name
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
    env = HistorySimForRslRl(sim, args.k)
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "k": args.k,
                "history": "oldest first; repeat-fill with the first observation",
                "rewards": sim.reward_weights,
                "train_cfg": train_cfg,
                "args": vars(args),
                "observation_size": args.k * sim.num_obs,
                "torch": torch.__version__,
            },
            indent=2,
        )
    )
    print(f"[INFO] k = {args.k}, policy input {args.k} x {sim.num_obs}")
    print(f"[INFO] reward weights: {sim.reward_weights}")
    runner = OnPolicyRunner(
        env, json.loads(json.dumps(train_cfg)), str(run_dir), args.device
    )
    runner.learn(args.iterations)
    runner.save(str(run_dir / f"model_{args.iterations}.pt"))
    runner.export_policy_to_jit(str(run_dir), "policy.pt")
    print(f"[RESULT] trained D2 (k = {args.k}) -> {run_dir / 'policy.pt'}")


if __name__ == "__main__":
    main()
