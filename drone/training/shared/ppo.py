"""PPO for the batched simulator, in plain PyTorch (no rsl_rl needed).

D1 is trained with rsl_rl's PPO, which comes with Isaac Lab. This file is the same
algorithm with the same settings (SETTINGS below = train_d1.py's TRAIN_CFG), written
out so that a drone can be trained anywhere the MuJoCo venv runs, on a CPU too:
  - one MLP for the actor and one for the critic, inputs normalised with running
    statistics of the observations;
  - a Gaussian policy with one learned standard deviation per motor;
  - returns from GAE, with a time-out treated as "the flight would have gone on";
  - the clipped PPO objective, a clipped value loss, an entropy bonus, and a learning
    rate that follows the measured KL divergence between updates.
It was compared line by line with rsl_rl's source (the main branch, whose API
train_d1.py uses). These match: the advantage normalisation over the whole batch, the
time-out bootstrap, the adaptive learning rate, the value clipping, the entropy bonus,
Adam, PyTorch's default initialisation, the normaliser's formula and the export.

With the default SETTINGS it differs from rsl_rl in six ways. Each is a setting:
  1. last_layer_scale 0.01: the actor's last layer starts small, so an untrained
     network outputs about zero. rsl_rl: 1.0.
  2. max_kl 0.05: an update step that leaves the policy farther than this from the one
     that flew is undone and the learning rate halved. rsl_rl: None (never).
  3. std_type "log": the standard deviation is stored as its logarithm. rsl_rl
     ("scalar") stores the standard deviation itself and clamps it to [1e-6, 1e6]
     when it is used.
  4. grad_clip "joint": the gradient norm of all parameters together is clipped to
     max_grad_norm. rsl_rl ("separate") clips the actor's (its layers and the standard
     deviation) and the critic's separately, each to max_grad_norm. The critic's
     gradient is 10 to 200 times the actor's (measured on the rollouts of two D1s),
     so "joint" cuts the actor's step to about 3% of rsl_rl's.
  5. norm_update "every_step": the observation normaliser is updated at every step of
     the rollout. rsl_rl ("after_update") keeps it fixed through the rollout and the
     update, then updates it once per iteration with that iteration's observations.
  6. shuffle "every_epoch": a new minibatch order is drawn in every epoch. rsl_rl
     ("once") draws one order per iteration and uses it in every epoch.
1 and 2 are D3's additions; 3 to 6 are the places where rsl_rl does it differently.
The defaults are the update the shipped D3 trainings (data/d3/tune_tilt3_cc20_s*) ran
with. settings=RSL_RL makes all six behave like rsl_rl. train_d3.py --rsl_rl_update
takes 3 to 6 from RSL_RL and keeps 1 and 2, and train_d3.py --rsl_rl_setting NAME takes
only the named ones of 3 to 6.

Why max_kl: the learning rate reacts to the KL one step late, so once the policy's
standard deviation is small, a single step at a high learning rate can change its
actions completely. With a PID underneath (D1) that costs little; without one (D3) the
drones crash. max_kl 0.05 undoes such a step and halves the learning rate, so an update
cannot end far from the policy that flew.

Training stops with a FloatingPointError if the simulator returns a non-finite
observation or reward, or the loss is not finite.

train() writes into run_dir:
    policy.pt: TorchScript network, observation -> mean action, normalisation included
        (the format training/shared/load_policy.py loads)
    model_<iteration>.pt: checkpoints to resume or inspect
    progress.csv: one row per iteration

Simulator-independent: torch only.

Usage:
    sim = BatchedDroneSim(4096, rewards=rewards, mode="replace")
    train(sim, run_dir, iterations=1000, seed=0)
    train(sim, run_dir, iterations=1000, seed=0, settings=RSL_RL)  # like rsl_rl
"""

import copy
import csv
import math
import pathlib
import time

import torch
from torch import nn

SETTINGS = {
    "hidden_dims": [256, 128, 64],
    "init_std": 0.5,
    # the actor's last layer is multiplied by this at the start (1.0 = rsl_rl's start)
    "last_layer_scale": 0.01,
    "num_steps_per_env": 24,
    "num_learning_epochs": 4,
    "num_mini_batches": 4,
    "learning_rate": 4.0e-4,
    "desired_kl": 0.01,  # the learning rate is adapted to keep the KL near this
    # a step that leaves the policy farther than this from the one that flew is undone
    # and the learning rate halved; None = never (rsl_rl's behaviour)
    "max_kl": 0.05,
    # 100 steps per second: 0.99 looks about 1 s ahead
    "gamma": 0.99,
    "lam": 0.95,
    "clip_param": 0.2,
    "value_loss_coef": 1.0,
    "entropy_coef": 0.001,
    "max_grad_norm": 1.0,
    # "joint": clip the gradient of all parameters together; "separate": the actor's
    # (with the standard deviation) and the critic's each on its own (rsl_rl)
    "grad_clip": "joint",
    # "every_step": update the observation normaliser at every rollout step;
    # "after_update": once per iteration, after the update (rsl_rl)
    "norm_update": "every_step",
    # "every_epoch": a new minibatch order in every epoch; "once": one per iteration
    # (rsl_rl)
    "shuffle": "every_epoch",
    # "log": learn the logarithm of the standard deviation; "scalar": the standard
    # deviation itself, clamped to STD_RANGE when used (rsl_rl)
    "std_type": "log",
    "save_interval": 50,
    "save_at": [],  # further iterations to checkpoint, e.g. early ones
}
# the allowed values of the settings that choose between ppo.py's and rsl_rl's way
CHOICES = {
    "grad_clip": ("joint", "separate"),
    "norm_update": ("every_step", "after_update"),
    "shuffle": ("every_epoch", "once"),
    "std_type": ("log", "scalar"),
}
# settings={**SETTINGS, **RSL_RL} trains like rsl_rl's PPO
RSL_RL = {
    "grad_clip": "separate",
    "norm_update": "after_update",
    "shuffle": "once",
    "std_type": "scalar",
    "last_layer_scale": 1.0,
    "max_kl": None,
}
LR_RANGE = (1.0e-5, 1.0e-2)  # limits of the adaptive learning rate
NORM_EPS = 1.0e-2  # added to the observation std before dividing
STD_RANGE = (1.0e-6, 1.0e6)  # limits of a "scalar" standard deviation (rsl_rl's)


class RunningNorm(nn.Module):
    """(x - mean) / (std + eps) with the running mean and std of everything seen."""

    def __init__(self, size: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.zeros(()))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        self.count += x.shape[0]
        rate = x.shape[0] / self.count
        mean, var = x.mean(dim=0), x.var(dim=0, unbiased=False)
        delta = mean - self.mean
        self.mean += rate * delta
        self.var += rate * (var - self.var + delta * (mean - self.mean))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / (self.var.sqrt() + NORM_EPS)


def mlp(inputs: int, hidden, outputs: int) -> nn.Sequential:
    layers, size = [], inputs
    for h in hidden:
        layers += [nn.Linear(size, h), nn.ELU()]
        size = h
    return nn.Sequential(*layers, nn.Linear(size, outputs))


class ActorCritic(nn.Module):
    """The actor, the critic, the normaliser and the policy's standard deviation.

    std_type "log" learns log_std; "scalar" learns std itself (rsl_rl's way).
    """

    def __init__(
        self,
        num_obs: int,
        num_actions: int,
        hidden_dims,
        init_std: float,
        last_layer_scale: float = 1.0,
        std_type: str = "log",
    ):
        super().__init__()
        if std_type not in CHOICES["std_type"]:
            raise ValueError(f"std_type must be one of {CHOICES['std_type']}")
        self.norm = RunningNorm(num_obs)
        self.actor = mlp(num_obs, hidden_dims, num_actions)
        self.critic = mlp(num_obs, hidden_dims, 1)
        self.std_type = std_type
        if std_type == "log":
            self.log_std = nn.Parameter(torch.full((num_actions,), math.log(init_std)))
        else:
            self.std = nn.Parameter(torch.full((num_actions,), float(init_std)))
        if last_layer_scale != 1.0:
            with torch.no_grad():
                self.actor[-1].weight.mul_(last_layer_scale)
                self.actor[-1].bias.zero_()

    def std_parameter(self) -> nn.Parameter:
        """The learned parameter behind the standard deviation."""
        return self.log_std if self.std_type == "log" else self.std

    def action_std(self) -> torch.Tensor:
        """The standard deviation of each action, one number per motor."""
        if self.std_type == "log":
            return self.log_std.exp()
        return self.std.clamp(*STD_RANGE)

    def entropy(self) -> torch.Tensor:
        """Entropy of the Gaussian policy, summed over the actions."""
        log_std = self.log_std if self.std_type == "log" else self.action_std().log()
        return (0.5 + 0.5 * math.log(2.0 * math.pi) + log_std).sum()

    def mean_std(self, obs: torch.Tensor):
        mean = self.actor(self.norm(obs))
        return mean, self.action_std().expand_as(mean)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.norm(obs)).squeeze(-1)


class ExportedPolicy(nn.Module):
    """What flies: observation -> mean action, with the normalisation frozen in."""

    def __init__(self, model: ActorCritic):
        super().__init__()
        self.register_buffer("mean", model.norm.mean.clone())
        self.register_buffer("scale", model.norm.var.sqrt() + NORM_EPS)
        self.actor = copy.deepcopy(model.actor)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor((obs - self.mean) / self.scale)


def export_policy(model: ActorCritic, path) -> None:
    exported = ExportedPolicy(model).to("cpu").eval()
    torch.jit.script(exported).save(str(path))


def export_checkpoint(checkpoint, path) -> None:
    """Save the policy inside a model_<iteration>.pt checkpoint as a policy.pt.

    Works for both std types: the state dict holds either "log_std" or "std".
    """
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)["model"]
    widths = [
        v.shape[0] for k, v in state.items() if k.startswith("actor.") and v.dim() == 2
    ]
    std_type = "log" if "log_std" in state else "scalar"
    model = ActorCritic(
        state["norm.mean"].shape[0], widths[-1], widths[:-1], 1.0, std_type=std_type
    )
    model.load_state_dict(state)
    export_policy(model, path)


def log_prob(mean, std, action) -> torch.Tensor:
    return torch.distributions.Normal(mean, std).log_prob(action).sum(dim=-1)


def mean_kl(old_mean, old_std, mean, std) -> torch.Tensor:
    """KL divergence from the old to the new Gaussian policy, batch average."""
    kl = (
        torch.log(std / old_std + 1e-5)
        + (old_std.pow(2) + (old_mean - mean).pow(2)) / (2.0 * std.pow(2))
        - 0.5
    )
    return kl.sum(dim=-1).mean()


def clip_gradients(model: ActorCritic, how: str, max_norm: float) -> None:
    """Clip the gradient norm: "joint" all parameters together, "separate" the actor
    (its layers and the standard deviation) and the critic each on its own."""
    if how == "joint":
        nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    else:
        actor = [*model.actor.parameters(), model.std_parameter()]
        nn.utils.clip_grad_norm_(actor, max_norm)
        nn.utils.clip_grad_norm_(model.critic.parameters(), max_norm)


def drop_rows_after(progress, iteration: int) -> None:
    """Keep only the progress.csv rows up to `iteration` (resuming from it)."""
    progress = pathlib.Path(progress)
    if not progress.exists():
        return
    with open(progress, newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [r for r in reader if int(r["iteration"]) <= iteration]
        fields = reader.fieldnames
    if fields is None:
        return
    with open(progress, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def check_finite(obs, reward, it: int, step: int, steps: int) -> None:
    """Stop with a FloatingPointError if the simulator returned NaN or inf."""
    for what, x in (("observation", obs), ("reward", reward)):
        if not torch.isfinite(x).all():
            raise FloatingPointError(
                f"the simulator returned a non-finite {what} at iteration {it}, "
                f"rollout step {step} of {steps}"
            )


def train(
    sim,
    run_dir,
    iterations: int,
    seed: int = 0,
    settings: dict | None = None,
    resume=None,
    on_iteration=None,
    device=None,
) -> ActorCritic:
    """Train on `sim` (a BatchedDroneSim) for `iterations` PPO iterations.

    settings: changes to SETTINGS, e.g. RSL_RL. on_iteration(row) is called with each
    progress.csv row (a dict). device: where the networks live (default: the
    simulator's device); e.g. "mps" trains the networks on an Apple GPU while the
    simulator steps on the CPU.

    resume: a model_<iteration>.pt to continue from. The networks, the normaliser,
    Adam's state and the learning rate are restored, and the iterations go on from the
    checkpoint's. The rows of run_dir/progress.csv after the checkpoint's iteration are
    dropped before new ones are added, and torch is seeded with seed + that iteration,
    so the exploration noise does not repeat the noise of iteration 1. The simulator's
    flights are not in the checkpoint and cannot be restored: `sim` goes on from the
    state it is in (a new BatchedDroneSim starts its first flights again). A resumed
    training therefore does not repeat an uninterrupted one exactly.
    """
    cfg = {**SETTINGS, **(settings or {})}
    for key, allowed in CHOICES.items():
        if cfg[key] not in allowed:
            raise ValueError(f"{key} must be one of {allowed}, got {cfg[key]!r}")
    run_dir = pathlib.Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    dev = sim.device if device is None else torch.device(device)
    n, steps = sim.num_envs, cfg["num_steps_per_env"]
    model = ActorCritic(
        sim.num_obs,
        sim.num_actions,
        cfg["hidden_dims"],
        cfg["init_std"],
        cfg["last_layer_scale"],
        cfg["std_type"],
    ).to(dev)
    lr = cfg["learning_rate"]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    progress = run_dir / "progress.csv"
    first = 0
    if resume is not None:
        saved = torch.load(str(resume), map_location=dev, weights_only=True)
        saved_type = "log" if "log_std" in saved["model"] else "scalar"
        if saved_type != cfg["std_type"]:
            raise ValueError(
                f"{resume} has std_type {saved_type!r}, the settings say "
                f"{cfg['std_type']!r}"
            )
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        lr, first = saved["learning_rate"], saved["iteration"]
        torch.manual_seed(seed + first)
        drop_rows_after(progress, first)

    def buffer(*shape):
        return torch.zeros(steps, n, *shape, device=dev)

    obs_buf, act_buf = buffer(sim.num_obs), buffer(sim.num_actions)
    mean_buf, std_buf = buffer(sim.num_actions), buffer(sim.num_actions)
    rew_buf, val_buf, logp_buf = buffer(), buffer(), buffer()
    done_buf = buffer()
    ep_return, ep_length = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    writer, handle, start = None, None, time.perf_counter()

    obs = sim.obs.to(dev)
    check_finite(obs, torch.zeros(()), first + 1, 0, steps)
    try:
        for it in range(first + 1, first + iterations + 1):
            # ---- fly: every drone, `steps` steps
            crashes, reward_sum, finished_returns, finished_lengths = 0, 0.0, [], []
            with torch.no_grad():
                for k in range(steps):
                    mean, std = model.mean_std(obs)
                    action = mean + std * torch.randn_like(mean)
                    obs_buf[k], act_buf[k], mean_buf[k], std_buf[k] = (
                        obs,
                        action,
                        mean,
                        std,
                    )
                    val_buf[k] = model.value(obs)
                    logp_buf[k] = log_prob(mean, std, action)
                    if cfg["norm_update"] == "every_step":
                        model.norm.update(obs)
                    obs, reward, crashed, timed_out = (
                        x.to(dev) for x in sim.step(action.to(sim.device))
                    )
                    check_finite(obs, reward, it, k + 1, steps)
                    # a time-out is not a failure: count the flight as going on
                    rew_buf[k] = reward + cfg["gamma"] * val_buf[k] * timed_out
                    done = crashed | timed_out
                    done_buf[k] = done
                    ep_return += reward
                    ep_length += 1
                    if done.any():
                        finished_returns.append(ep_return[done].clone())
                        finished_lengths.append(ep_length[done].clone())
                        ep_return[done], ep_length[done] = 0.0, 0.0
                    crashes += int(crashed.sum())
                    reward_sum += reward.sum().item()
                # ---- returns (GAE)
                next_value, advantage = model.value(obs), torch.zeros(n, device=dev)
                returns = buffer()
                for k in reversed(range(steps)):
                    alive = 1.0 - done_buf[k]
                    delta = rew_buf[k] + alive * cfg["gamma"] * next_value - val_buf[k]
                    advantage = delta + alive * cfg["gamma"] * cfg["lam"] * advantage
                    returns[k] = advantage + val_buf[k]
                    next_value = val_buf[k]
                advantages = returns - val_buf
                advantages = (advantages - advantages.mean()) / (
                    advantages.std() + 1e-8
                )

            # ---- learn
            flat = [
                b.flatten(0, 1)
                for b in (obs_buf, act_buf, mean_buf, std_buf, val_buf, logp_buf)
            ]
            flat += [returns.flatten(), advantages.flatten()]
            batch = n * steps // cfg["num_mini_batches"]
            kls, value_losses, surrogates, undone = [], [], [], 0
            if cfg["shuffle"] == "once":
                order = torch.randperm(batch * cfg["num_mini_batches"], device=dev)
            for _ in range(cfg["num_learning_epochs"]):
                if cfg["shuffle"] == "every_epoch":
                    order = torch.randperm(batch * cfg["num_mini_batches"], device=dev)
                for b in range(cfg["num_mini_batches"]):
                    idx = order[b * batch : (b + 1) * batch]
                    o, a, old_mean, old_std, old_val, old_logp, ret, adv = (
                        x[idx] for x in flat
                    )
                    mean, std = model.mean_std(o)
                    value = model.value(o)
                    with torch.no_grad():
                        kl = mean_kl(old_mean, old_std, mean, std)
                        if kl > cfg["desired_kl"] * 2.0:
                            lr = max(LR_RANGE[0], lr / 1.5)
                        elif 0.0 < kl < cfg["desired_kl"] / 2.0:
                            lr = min(LR_RANGE[1], lr * 1.5)
                        for group in optimizer.param_groups:
                            group["lr"] = lr
                    ratio = torch.exp(log_prob(mean, std, a) - old_logp)
                    clip = cfg["clip_param"]
                    surrogate = torch.max(
                        -adv * ratio, -adv * ratio.clamp(1.0 - clip, 1.0 + clip)
                    ).mean()
                    clipped = old_val + (value - old_val).clamp(-clip, clip)
                    value_loss = torch.max(
                        (value - ret).pow(2), (clipped - ret).pow(2)
                    ).mean()
                    loss = (
                        surrogate
                        + cfg["value_loss_coef"] * value_loss
                        - cfg["entropy_coef"] * model.entropy()
                    )
                    if not torch.isfinite(loss):
                        raise FloatingPointError(
                            f"loss is {loss.item()} at iteration {it}"
                        )
                    optimizer.zero_grad()
                    loss.backward()
                    clip_gradients(model, cfg["grad_clip"], cfg["max_grad_norm"])
                    if cfg["max_kl"] is not None:
                        before = [p.detach().clone() for p in model.parameters()]
                    optimizer.step()
                    if cfg["max_kl"] is not None:
                        with torch.no_grad():
                            new_mean, new_std = model.mean_std(o)
                            new_kl = mean_kl(old_mean, old_std, new_mean, new_std)
                            if new_kl > cfg["max_kl"]:
                                for param, saved in zip(model.parameters(), before):
                                    param.copy_(saved)
                                lr = max(LR_RANGE[0], lr / 2.0)
                                undone += 1
                    kls.append(kl.item())
                    value_losses.append(value_loss.item())
                    surrogates.append(surrogate.item())
            if cfg["norm_update"] == "after_update":
                model.norm.update(obs_buf.flatten(0, 1))

            # ---- report
            done_returns = torch.cat(finished_returns) if finished_returns else None
            row = {
                "iteration": it,
                "env_steps": it * n * steps,
                "seconds": round(time.perf_counter() - start, 1),
                "reward_per_step": reward_sum / (n * steps),
                "crashes_per_1000_steps": 1000.0 * crashes / (n * steps),
                "flights_finished": 0 if done_returns is None else len(done_returns),
                "mean_flight_return": (
                    float("nan") if done_returns is None else done_returns.mean().item()
                ),
                "mean_flight_seconds": (
                    float("nan")
                    if done_returns is None
                    else torch.cat(finished_lengths).mean().item() * 0.01
                ),
                "action_std": model.action_std().mean().item(),
                "learning_rate": lr,
                "kl": sum(kls) / len(kls),
                "value_loss": sum(value_losses) / len(value_losses),
                "surrogate_loss": sum(surrogates) / len(surrogates),
                "undone_steps": undone,
            }
            if writer is None:
                new = not progress.exists() or first == 0
                handle = open(progress, "w" if new else "a", newline="")  # noqa: SIM115
                writer = csv.DictWriter(handle, fieldnames=list(row))
                if new:
                    writer.writeheader()
            writer.writerow(row)
            handle.flush()
            if on_iteration is not None:
                on_iteration(row)
            last = it == first + iterations
            if it % cfg["save_interval"] == 0 or last or it in cfg["save_at"]:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "learning_rate": lr,
                        "iteration": it,
                    },
                    run_dir / f"model_{it}.pt",
                )
                export_policy(model, run_dir / "policy.pt")
    finally:
        if writer is not None:
            handle.close()
    return model
