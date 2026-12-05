"""Self-test for training/shared/ppo.py (torch only).

Run: .venv-mujoco/Scripts/python training/shared/test_ppo.py (or with pytest)
"""

import contextlib
import json
import math
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import torch

from training.shared import ppo
from training.shared.load_policy import TorchScriptPolicy

DRONE_DIR = pathlib.Path(__file__).resolve().parents[2]


class ReachSim:
    """A toy with the simulator's interface: the reward is highest when the action
    equals the first two observation entries (drawn anew every step)."""

    num_obs, num_actions = 3, 2

    def __init__(self, num_envs=256, seed=0, flight_steps=20):
        self.num_envs, self.device = num_envs, torch.device("cpu")
        self.gen = torch.Generator().manual_seed(seed)
        self.flight_steps = flight_steps
        self.count = torch.zeros(num_envs, dtype=torch.long)
        self._draw()

    def _draw(self):
        self.obs = torch.rand(self.num_envs, 3, generator=self.gen) * 2 - 1
        self.obs[:, 2] = 5.0 + 3.0 * self.obs[:, 2]  # a column with another scale

    def step(self, action):
        reward = -(action - self.obs[:, :2]).pow(2).sum(dim=1)
        self.count += 1
        timed_out = self.count >= self.flight_steps
        self.count[timed_out] = 0
        self._draw()
        return self.obs, reward, torch.zeros_like(timed_out), timed_out


@contextlib.contextmanager
def replaced(owner, name, new):
    """Swap owner.name for `new` inside a with block, e.g. to watch a call."""
    old = getattr(owner, name)
    setattr(owner, name, new)
    try:
        yield
    finally:
        setattr(owner, name, old)


def train_rows(sim, iterations, settings=None):
    """Train in a scratch folder; return the model and the progress rows."""
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        model = ppo.train(
            sim,
            tmp,
            iterations=iterations,
            seed=0,
            settings=settings,
            on_iteration=rows.append,
        )
    return model, rows


def test_running_norm():
    norm, gen = ppo.RunningNorm(4), torch.Generator().manual_seed(0)
    data = torch.randn(50, 30, 4, generator=gen) * torch.tensor(
        [1.0, 10.0, 0.1, 3.0]
    ) + torch.tensor([0.0, 5.0, -2.0, 100.0])
    for chunk in data:
        norm.update(chunk)
    flat = data.flatten(0, 1)
    assert torch.allclose(norm.mean, flat.mean(dim=0), atol=1e-3)
    assert torch.allclose(norm.var, flat.var(dim=0, unbiased=False), rtol=1e-3)
    out = norm(flat)
    assert out.mean(dim=0).abs().max() < 0.01 and (out.std(dim=0) - 1).abs().max() < 0.1


def test_untrained_actor_outputs_about_zero():
    torch.manual_seed(0)
    scale = ppo.SETTINGS["last_layer_scale"]
    model = ppo.ActorCritic(23, 4, [256, 128, 64], 0.5, scale)
    mean, std = model.mean_std(torch.randn(100, 23))
    assert mean.abs().max() < 0.05, "D3 starts near 3 N per motor: about a hover"
    assert torch.allclose(std, torch.full_like(std, 0.5))
    torch.manual_seed(0)
    plain = ppo.ActorCritic(23, 4, [256, 128, 64], 0.5)  # 1.0: PyTorch's own start
    assert plain.mean_std(torch.randn(100, 23))[0].abs().max() > 0.05


def test_learns_and_exports():
    with tempfile.TemporaryDirectory() as tmp:
        rows = []
        model = ppo.train(
            ReachSim(), tmp, iterations=60, seed=0, on_iteration=rows.append
        )
        assert rows[-1]["reward_per_step"] > rows[0]["reward_per_step"] + 0.3, rows[-1]
        assert rows[-1]["iteration"] == 60 and rows[-1]["env_steps"] == 60 * 256 * 24
        assert all(math.isfinite(r["kl"]) for r in rows)
        sim = ReachSim(seed=1)
        policy = TorchScriptPolicy(f"{tmp}/policy.pt")
        out = policy.act(sim.obs)
        assert out.shape == (256, 2)
        # the saved network is the trained actor with its input normalisation
        assert torch.allclose(out, model.mean_std(sim.obs)[0].clamp(-1, 1), atol=1e-5)
        assert (out - sim.obs[:, :2]).abs().mean() < 0.25, "it reaches for the target"
        files = {p.name for p in pathlib.Path(tmp).iterdir()}
        assert {"policy.pt", "progress.csv", "model_50.pt", "model_60.pt"} <= files


def test_resume_continues():
    with tempfile.TemporaryDirectory() as tmp:
        ppo.train(ReachSim(), tmp, iterations=50, seed=0)
        rows = []
        ppo.train(
            ReachSim(seed=2),
            tmp,
            iterations=5,
            seed=0,
            resume=f"{tmp}/model_50.pt",
            on_iteration=rows.append,
        )
        assert [r["iteration"] for r in rows] == [51, 52, 53, 54, 55]
        lines = pathlib.Path(tmp, "progress.csv").read_text().strip().splitlines()
        assert len(lines) == 1 + 55, "one header, then every iteration of both parts"


def test_a_step_too_far_is_undone():
    # a tiny standard deviation makes every step a large change of the policy; with
    # max_kl the steps beyond it are undone, without it the policy runs away
    def run(max_kl):
        rows = []
        settings = {"init_std": 0.002, "learning_rate": 1e-2, "max_kl": max_kl}
        with tempfile.TemporaryDirectory() as tmp:
            ppo.train(
                ReachSim(),
                tmp,
                iterations=4,
                seed=0,
                settings=settings,
                on_iteration=rows.append,
            )
        return rows

    guarded, free = run(0.05), run(None)
    assert sum(r["undone_steps"] for r in guarded) > 0
    assert all(r["undone_steps"] == 0 for r in free)
    # the KL the next step starts from stays near the limit only when guarded
    assert max(r["kl"] for r in guarded) < 0.2 < max(r["kl"] for r in free)


def test_time_out_is_not_a_failure():
    # a flight cut off by its run time must not look worse than one that goes on:
    # with a constant reward of 1 and no crashes, every return is the endless sum
    class Constant(ReachSim):
        def step(self, action):
            obs, _, crashed, timed_out = super().step(action)
            return obs, torch.ones(self.num_envs), crashed, timed_out

    with tempfile.TemporaryDirectory() as tmp:
        rows = []
        settings = {"learning_rate": 1e-3}
        ppo.train(
            Constant(flight_steps=7),
            tmp,
            iterations=150,
            seed=0,
            settings=settings,
            on_iteration=rows.append,
        )
        # the critic's target is 1 / (1 - gamma) = 100 everywhere, time-outs included
        assert rows[-1]["value_loss"] < 0.05 * 100**2, rows[-1]["value_loss"]
        assert rows[-1]["value_loss"] < 0.1 * rows[0]["value_loss"]


def test_rsl_rl_has_the_six_settings():
    assert ppo.RSL_RL == {
        "grad_clip": "separate",
        "norm_update": "after_update",
        "shuffle": "once",
        "std_type": "scalar",
        "last_layer_scale": 1.0,
        "max_kl": None,
    }
    # each of them differs from the default
    assert all(ppo.SETTINGS[k] != v for k, v in ppo.RSL_RL.items())
    # the four choices: the first value is ppo.py's own, the second rsl_rl's
    for key, (own, rsl_rl) in ppo.CHOICES.items():
        assert ppo.SETTINGS[key] == own and ppo.RSL_RL[key] == rsl_rl, key
    with tempfile.TemporaryDirectory() as tmp:
        try:
            ppo.train(ReachSim(64), tmp, iterations=1, settings={"shuffle": "never"})
        except ValueError:
            pass
        else:
            raise AssertionError("an unknown choice must be refused")


def test_defaults_are_the_shipped_settings():
    # the shipped D3 was trained with the defaults, so they must reproduce it
    path = DRONE_DIR / "training" / "d3_ppo_no_controller" / "policy_config.json"
    recorded = json.loads(path.read_text())["ppo"]
    for key, value in recorded.items():
        if key == "save_at":  # which checkpoints were written, not how it trained
            continue
        assert ppo.SETTINGS[key] == value, (key, ppo.SETTINGS[key], value)


def test_grad_clip_separate_keeps_the_actor_step():
    def clipped(how, actor_weight, critic_weight):
        torch.manual_seed(0)
        model = ppo.ActorCritic(3, 2, [16, 16], 0.5)
        obs = torch.randn(32, 3)
        mean, std = model.mean_std(obs)
        actor_loss = mean.pow(2).mean() + std.sum()
        critic_loss = model.value(obs).pow(2).mean()
        (actor_weight * actor_loss + critic_weight * critic_loss).backward()
        groups = {
            "actor": [*model.actor.parameters(), model.std_parameter()],
            "critic": list(model.critic.parameters()),
        }
        before = {g: [p.grad.clone() for p in ps] for g, ps in groups.items()}
        ppo.clip_gradients(model, how, 1.0)
        after = {g: [p.grad.clone() for p in ps] for g, ps in groups.items()}
        return before, after

    def norm(grads):
        return torch.cat([g.flatten() for g in grads]).norm().item()

    # a small actor gradient next to a huge critic gradient, as on real rollouts
    before, after = clipped("separate", 1e-3, 1e6)
    assert norm(before["actor"]) < 1.0 < norm(before["critic"])
    assert all(torch.equal(a, b) for a, b in zip(after["actor"], before["actor"]))
    assert abs(norm(after["critic"]) - 1.0) < 1e-4
    before, after = clipped("joint", 1e-3, 1e6)
    assert norm(after["actor"]) < 1e-3 * norm(before["actor"]), "joint shrinks it"
    # the standard deviation is clipped with the actor's layers, not the critic's
    before, after = clipped("separate", 1e6, 1e-3)
    ratios = [
        (a.norm() / b.norm()).item() for a, b in zip(after["actor"], before["actor"])
    ]
    assert max(ratios) < 1e-3 and max(ratios) - min(ratios) < 1e-6 * max(ratios)
    assert all(torch.equal(a, b) for a, b in zip(after["critic"], before["critic"]))
    # and train() clips the way the settings say
    hows, clip = [], ppo.clip_gradients

    def watched(model, how, max_norm):
        hows.append(how)
        clip(model, how, max_norm)

    with replaced(ppo, "clip_gradients", watched):
        train_rows(ReachSim(64), 1, {"grad_clip": "separate"})
        train_rows(ReachSim(64), 1)
    per_iteration = (
        ppo.SETTINGS["num_learning_epochs"] * ppo.SETTINGS["num_mini_batches"]
    )
    assert hows == ["separate"] * per_iteration + ["joint"] * per_iteration


def test_norm_update_after_update():
    def run(norm_update):
        updates, seen, flown = [], [], []
        update = ppo.RunningNorm.update

        def watched(self, x):
            updates.append(x.clone())
            update(self, x)

        class Watch(ReachSim):
            def step(self, action):
                seen.append(len(updates))  # normaliser updates before this step
                flown.append(self.obs.clone())
                return super().step(action)

        with replaced(ppo.RunningNorm, "update", watched):
            model, _ = train_rows(Watch(64), 1, {"norm_update": norm_update})
        return model, updates, seen, flown

    steps = ppo.SETTINGS["num_steps_per_env"]
    model, updates, seen, flown = run("after_update")
    assert seen == [0] * steps, "unchanged during the rollout"
    assert len(updates) == 1 and torch.equal(updates[0], torch.cat(flown))
    assert model.norm.count.item() == 64 * steps
    assert torch.allclose(model.norm.mean, torch.cat(flown).mean(dim=0), atol=1e-5)
    model, updates, seen, flown = run("every_step")
    assert seen == list(range(1, steps + 1)), "updated before every step"
    assert model.norm.count.item() == 64 * steps


def test_shuffle_once():
    def minibatches(shuffle):
        seen, value = [], ppo.ActorCritic.value

        def watched(self, obs):
            if torch.is_grad_enabled():  # only the update computes value with grad
                seen.append(obs.clone())
            return value(self, obs)

        with replaced(ppo.ActorCritic, "value", watched):
            train_rows(ReachSim(64), 1, {"shuffle": shuffle})
        epochs = ppo.SETTINGS["num_learning_epochs"]
        per = ppo.SETTINGS["num_mini_batches"]
        assert len(seen) == epochs * per
        return [seen[e * per : (e + 1) * per] for e in range(epochs)]

    once = minibatches("once")
    assert all(
        torch.equal(epoch[b], once[0][b]) for epoch in once for b in range(len(epoch))
    ), "every epoch uses the same minibatches"
    every = minibatches("every_epoch")
    assert not torch.equal(every[1][0], every[0][0])


def test_scalar_std():
    torch.manual_seed(0)
    model = ppo.ActorCritic(3, 2, [16], 0.5, std_type="scalar")
    names = {name for name, _ in model.named_parameters()}
    assert "std" in names and "log_std" not in names
    assert torch.equal(model.action_std(), torch.full((2,), 0.5))
    with torch.no_grad():
        model.std.copy_(torch.tensor([0.3, -1.0]))
    assert torch.allclose(model.action_std(), torch.tensor([0.3, 1e-6]))
    mean, std = model.mean_std(torch.randn(5, 3))
    assert torch.equal(std[0], model.action_std())
    torch.manual_seed(0)
    logged = ppo.ActorCritic(3, 2, [16], 0.3)
    for m in (model, logged):
        mean, std = m.mean_std(torch.randn(5, 3))
        expected = torch.distributions.Normal(mean, std).entropy().sum(dim=-1)
        assert torch.allclose(m.entropy(), expected[0])
    # the KL of the update is the Gaussian KL (up to its 1e-5 guard)
    gen = torch.Generator().manual_seed(0)
    m0, m1 = torch.randn(50, 4, generator=gen), torch.randn(50, 4, generator=gen)
    s0 = torch.rand(50, 4, generator=gen) + 0.1
    s1 = torch.rand(50, 4, generator=gen) + 0.1
    exact = torch.distributions.kl_divergence(
        torch.distributions.Normal(m0, s0), torch.distributions.Normal(m1, s1)
    )
    assert torch.allclose(ppo.mean_kl(m0, s0, m1, s1), exact.sum(dim=-1).mean(), 1e-3)
    # in training the reported action_std is the parameter itself
    model, rows = train_rows(ReachSim(64), 3, {"std_type": "scalar"})
    assert rows[-1]["action_std"] == model.std.clamp(1e-6, 1e6).mean().item()
    assert not torch.equal(model.std.detach(), torch.full((2,), 0.5)), "it learns"


def test_rsl_rl_settings_learn():
    _, rows = train_rows(ReachSim(), 60, ppo.RSL_RL)
    assert rows[-1]["reward_per_step"] > rows[0]["reward_per_step"] + 0.3, rows[-1]
    assert all(r["undone_steps"] == 0 for r in rows)


def test_non_finite_stops_training():
    class Broken(ReachSim):
        def __init__(self, what, at):
            super().__init__(64)
            self.what, self.at, self.calls = what, at, 0

        def step(self, action):
            obs, reward, crashed, timed_out = super().step(action)
            self.calls += 1
            if self.calls == self.at:
                obs, reward = obs.clone(), reward.clone()
                if self.what == "observation":
                    obs[3, 1] = float("nan")
                else:
                    reward[0] = float("inf")
            return obs, reward, crashed, timed_out

    steps = ppo.SETTINGS["num_steps_per_env"]
    for what, at, where in [
        ("observation", steps + 5, "iteration 2, rollout step 5"),
        ("reward", 1, "iteration 1, rollout step 1"),
    ]:
        seen, update = [], ppo.RunningNorm.update

        def watched(self, x, seen=seen, update=update):
            seen.append(bool(torch.isfinite(x).all()))
            update(self, x)

        with replaced(ppo.RunningNorm, "update", watched):
            try:
                train_rows(Broken(what, at), 3)
            except FloatingPointError as error:
                assert what in str(error) and where in str(error), str(error)
            else:
                raise AssertionError(f"a non-finite {what} must stop the training")
        assert all(seen), "the normaliser never sees it"


def test_resume_drops_later_rows():
    with tempfile.TemporaryDirectory() as tmp:
        progress = pathlib.Path(tmp, "progress.csv")
        ppo.train(ReachSim(64), tmp, iterations=8, seed=0, settings={"save_at": [5]})
        first = progress.read_text().splitlines()
        seeds, manual_seed, rows = [], torch.manual_seed, []

        def watched(seed):
            seeds.append(seed)
            return manual_seed(seed)

        with replaced(torch, "manual_seed", watched):
            ppo.train(
                ReachSim(64, seed=3),
                tmp,
                iterations=2,
                seed=7,
                resume=f"{tmp}/model_5.pt",
                on_iteration=rows.append,
            )
        assert [r["iteration"] for r in rows] == [6, 7]
        lines = progress.read_text().splitlines()
        assert lines[:6] == first[:6], "the header and rows 1-5 are kept"
        assert [int(line.split(",")[0]) for line in lines[1:]] == list(range(1, 8))
        assert seeds[-1] == 7 + 5, "seeded with seed + the checkpoint's iteration"
        try:
            ppo.train(
                ReachSim(64),
                tmp,
                iterations=1,
                settings={"std_type": "scalar"},
                resume=f"{tmp}/model_5.pt",
            )
        except ValueError:
            pass
        else:
            raise AssertionError("a log_std checkpoint cannot go on as std_type scalar")


def test_export_checkpoint_both_std_types():
    obs = ReachSim(seed=1).obs
    types = [("log", "log_std", "std"), ("scalar", "std", "log_std")]
    for std_type, key, other in types:
        with tempfile.TemporaryDirectory() as tmp:
            settings = {"std_type": std_type}
            model = ppo.train(ReachSim(64), tmp, iterations=2, settings=settings)
            state = torch.load(f"{tmp}/model_2.pt", weights_only=True)["model"]
            assert key in state and other not in state
            ppo.export_checkpoint(f"{tmp}/model_2.pt", f"{tmp}/again.pt")
            again = TorchScriptPolicy(f"{tmp}/again.pt").act(obs)
            assert torch.equal(again, TorchScriptPolicy(f"{tmp}/policy.pt").act(obs))
            expected = model.mean_std(obs)[0].clamp(-1, 1)
            assert torch.allclose(again, expected, atol=1e-5)


def test_export_checkpoint_of_the_shipped_run():
    # the shipped checkpoint (a "log_std" one) exports to the network the run itself
    # saved as policy.pt
    run = DRONE_DIR / "training" / "d3_ppo_no_controller"
    obs = torch.randn(200, 23, generator=torch.Generator().manual_seed(0))
    with tempfile.TemporaryDirectory() as tmp:
        ppo.export_checkpoint(run / "model.pt", f"{tmp}/again.pt")
        again = torch.jit.load(f"{tmp}/again.pt")(obs)
    assert torch.equal(again, torch.jit.load(str(run / "policy.pt"))(obs))


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"[OK] {fn.__name__}")
    print(f"[OK] {len(tests)} tests passed")
