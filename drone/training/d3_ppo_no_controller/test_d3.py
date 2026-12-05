"""Self-test for rewards.py, train_d3.py, evaluate_d3.py and select_d3.py.

Checks the rewards, seed sets, metrics, the selection rule, and the records that tie
stored flights to the policy file and seeds that made them. Nothing is flown and
nothing under data/ is touched: the evaluation and selection tests run in a scratch
folder with evaluate_d3.fly replaced and their own small flight tables.

Run: .venv-mujoco/Scripts/python training/d3_ppo_no_controller/test_d3.py (or pytest)
"""

import argparse
import contextlib
import hashlib
import io
import json
import math
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import pandas as pd
import torch
from core import flight_setup

from training.d1_residual_ppo import rewards as d1_rewards
from training.d3_ppo_no_controller import evaluate_d3, rewards, select_d3
from training.d3_ppo_no_controller.evaluate_d3 import (
    baseline_state,
    fingerprint,
    metrics_of,
    policy_state,
    same_policy,
    seeds_of,
    table,
)
from training.d3_ppo_no_controller.select_d3 import choose, no_nan
from training.shared.batched_sim import (
    D3_REWARD_NAMES,
    TRAIN_SEED_BASE,
    BatchedDroneSim,
)
from training.shared.load_policy import action_to_thrust

DRONE_DIR = pathlib.Path(__file__).resolve().parents[2]


def test_rewards_follow_d1s():
    # the weights D3 shares with D1 are D1's selected ones; TILTING and COMMAND_CHANGE
    # are D3's own; every cost is negative and only flying earns points
    for name in D3_REWARD_NAMES:
        assert hasattr(rewards, name), name
        if name not in ("COMMAND_CHANGE", "TILTING"):
            assert getattr(rewards, name) == getattr(d1_rewards, name), name
        assert (getattr(rewards, name) > 0) == (name == "STILL_IN_AIR"), name
    assert not hasattr(rewards, "CORRECTION_SIZE")


def test_shipped_policy_matches_its_config():
    # the shipped D3 was trained with the weights in rewards.py, and its saved network
    # is the checkpoint next to it
    import json

    from training.shared import ppo

    folder = pathlib.Path(__file__).resolve().parent
    config = json.loads((folder / "policy_config.json").read_text())
    assert config["rewards"] == {k: getattr(rewards, k) for k in D3_REWARD_NAMES}
    assert config["observation_size"] == 23 and config["ppo"]["max_kl"] == 0.05
    shipped = torch.jit.load(str(folder / "policy.pt"))
    with tempfile.TemporaryDirectory() as tmp:
        ppo.export_checkpoint(folder / "model.pt", f"{tmp}/policy.pt")
        again = torch.jit.load(f"{tmp}/policy.pt")
    obs = torch.randn(64, 23, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(shipped(obs), again(obs), atol=1e-6)


def test_action_to_thrust():
    action = torch.tensor([[-5.0, -1.0, 0.0, 1.0], [0.5, 2.0, -0.5, 0.0]])
    out = action_to_thrust(action)
    assert torch.equal(out, torch.tensor([[0.0, 0.0, 3.0, 6.0], [4.5, 6.0, 1.5, 3.0]]))


def test_seed_sets_never_meet():
    validation, test, healthy = (seeds_of(k) for k in ("validation", "test", "healthy"))
    assert len(validation) == len(test) == 100 and len(set(validation + test)) == 200
    assert validation[:50] == list(range(1, 51)) and test[:50] == list(range(301, 351))
    assert healthy == [0, *validation]
    # training flights are drawn far above every evaluation seed
    assert max(validation + test) < TRAIN_SEED_BASE
    sim = BatchedDroneSim(64, rewards=rewards, seed=0, mode="replace", num_routes=8)
    assert (sim.flight_seed >= TRAIN_SEED_BASE).all()


def _summary(crashed, feasible):
    n = len(crashed)
    return pd.DataFrame(
        {
            "seed": range(1, n + 1),
            "crashed": crashed,
            "fault_feasible": feasible,
            "time_to_arrive": [10.0] * n,
            "duration_s": [15.0] * n,
            "recovery_time": [1.0] * n,
            "fault_onset_t": [4.0] * n,
            "max_tilt_deg": [12.0] * n,
            "smoothness": [0.05] * n,
            "final_dist_to_B": [0.02] * n,
            "max_alt_loss_after_fault": [0.1] * n,
            "max_deviation": [0.2] * n,
            "mean_deviation": [0.05] * n,
        }
    )


def test_crash_rate_counts_survivable_faults_only():
    # 4 flights: one crash on a survivable fault, one on an unsurvivable one
    df = _summary([True, True, False, False], [True, False, True, True])
    m = metrics_of(df, "validation")
    assert m["survivable_faults"] == 3 and m["survivable_crashes"] == 1
    assert math.isclose(m["crash_rate"], 1 / 3)
    assert m["no_arrival_rate"] == 0.0, "every flight that did not crash reached B"
    lost = df.assign(time_to_arrive=[10.0, 10.0, float("nan"), 10.0])
    assert math.isclose(metrics_of(lost, "validation")["no_arrival_rate"], 1 / 3)
    healthy = metrics_of(_summary([False, True], [True, True]), "healthy")
    assert healthy["crashes"] == 1 and healthy["crash_rate"] == 0.5
    text = table({"D0": m, "D3 run": m})
    assert "33.3%" in text and "crash rate" in text and text.count("\n") == 2


def test_stored_flights_belong_to_one_policy():
    # flights are reused by folder name: a different policy file under the same name
    # must be noticed, and so must flights with no record at all
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        first, second = tmp / "a.pt", tmp / "b.pt"
        first.write_bytes(b"one policy")
        second.write_bytes(b"another policy")
        assert not same_policy(tmp, first), "no record: nothing says who flew"
        record = {"policy_sha256": fingerprint(first)}
        (tmp / "metrics.json").write_text(json.dumps(record))
        assert same_policy(tmp, first) and not same_policy(tmp, second)


@contextlib.contextmanager
def _sandbox():
    """A scratch data/d3 for evaluate_d3 and select_d3, with fly() replaced and a
    stand-in for the shipped D1. Yields (folder, flown): flown lists the folders the
    stand-in fly() filled."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        flown = []

        def fake_fly(out, seeds, drones, jobs, extra):
            n = len(seeds)
            one = _summary([False] * n, [True] * n).assign(seed=list(seeds))
            df = pd.concat([one.assign(drone=d) for d in drones])
            out.mkdir(parents=True, exist_ok=True)
            df.to_csv(out / "summary.csv", index=False)
            flown.append(out)
            return df

        d1 = tmp / "d1_policy.pt"
        d1.write_bytes(b"the shipped D1")
        stored = []  # stand-ins for the D0 and D1 test flights under data/
        for drone in ("d0", "d1"):
            stored.append(tmp / f"{drone}_test.csv")
            one = _summary([False] * 100, [True] * 100)
            one.assign(seed=seeds_of("test"), drone=drone).to_csv(
                stored[-1], index=False
            )
        patches = [
            (evaluate_d3, "BASELINE_TEST", stored),
            (evaluate_d3, "fly", fake_fly),
            (evaluate_d3, "EVAL", tmp / "eval"),
            (evaluate_d3, "D1_SHIPPED", d1),
            (select_d3, "EVAL", tmp / "eval"),
            (select_d3, "D3_DIR", tmp),
            (select_d3, "SHIPPED", tmp / "shipped"),
        ]
        saved = [(m, k, getattr(m, k)) for m, k, _ in patches]
        for m, k, v in patches:
            setattr(m, k, v)
        try:
            yield tmp, flown
        finally:
            for m, k, v in saved:
                setattr(m, k, v)


def _run(module, *argv):
    """module.main() with these command-line arguments, quietly. Returns (the
    SystemExit code or message, or None if it ran through; what it printed)."""
    outputs = {
        evaluate_d3: [evaluate_d3.EVAL],
        select_d3: [select_d3.EVAL, select_d3.D3_DIR, select_d3.SHIPPED],
    }[module]
    for path in outputs:  # never the real data/
        assert not path.resolve().is_relative_to(DRONE_DIR), path
    assert evaluate_d3.fly.__name__ == "fake_fly", "nothing may fly here"
    old, sys.argv = sys.argv, [f"{module.__name__}.py", *map(str, argv)]
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            module.main()
    except SystemExit as stop:
        return str(stop.code), printed.getvalue()
    finally:
        sys.argv = old
    return None, printed.getvalue()


def _policy(folder: pathlib.Path, run: str, content: bytes) -> pathlib.Path:
    """A stand-in run folder data/d3/<run> with a policy.pt, config.json, checkpoint."""
    (folder / run).mkdir(parents=True, exist_ok=True)
    (folder / run / "policy.pt").write_bytes(content)
    (folder / run / "config.json").write_text(json.dumps({"args": {"seed": 0}}))
    (folder / run / "model_10.pt").write_bytes(b"checkpoint")
    return folder / run / "policy.pt"


def test_metrics_json_keeps_the_seed_list():
    with _sandbox() as (tmp, flown):
        policy = _policy(tmp, "r1", b"one policy")
        assert _run(evaluate_d3, policy)[0] is None
        assert flown == [tmp / "eval/validation/d0_d1", tmp / "eval/validation/r1"]
        stored = json.loads((tmp / "eval/validation/r1/metrics.json").read_text())
        assert stored["seed_list"] == seeds_of("validation")
        assert stored["seed_count"] == 100 and "seeds" not in stored
        assert stored["seed_set"] == "validation" and stored["verified"] is True
        assert stored["policy"] == str(policy.resolve())
        assert stored["policy_sha256"] == fingerprint(policy)
        assert stored["crash_rate"] == 0.0
        # flown again: the verified flights are reused, nothing flies
        assert _run(evaluate_d3, policy)[0] is None and len(flown) == 2


def test_reuse_needs_a_record():
    # flights with no record of their policy (a folder made without one, or a run
    # stopped before metrics.json) are refused, or reused with --reuse_unverified and
    # marked so
    with _sandbox() as (tmp, flown):
        policy = _policy(tmp, "r1", b"one policy")
        _run(evaluate_d3, policy)
        record = tmp / "eval/validation/r1/metrics.json"
        old = json.loads(record.read_text())
        for stored in (None, {**old, "policy_sha256": None}):
            if stored is None:
                record.unlink()
            else:
                record.write_text(json.dumps(stored))
            code, _ = _run(evaluate_d3, policy)
            assert "no record" in code and "--reuse_unverified" in code, code
            assert _run(evaluate_d3, policy, "--reuse_unverified")[0] is None
            stored = json.loads(record.read_text())
            assert stored["verified"] is False, "reused, but not vouched for"
            assert stored["policy_sha256"] == fingerprint(policy)
            # still unverified on the next run: the flag is needed again
            assert "--reuse_unverified" in _run(evaluate_d3, policy)[0]
        assert len(flown) == 2, "nothing flew again"
        # the same for D0 and D1: their folder needs baseline.json
        (tmp / "eval/validation/r1").rename(tmp / "kept")
        (tmp / "eval/validation/d0_d1/baseline.json").unlink()
        assert "--reuse_unverified" in _run(evaluate_d3, policy)[0]
        assert len(flown) == 2, "refused before anything flies"
        assert _run(evaluate_d3, policy, "--reuse_unverified")[0] is None
        base = tmp / "eval/validation/d0_d1/baseline.json"
        assert json.loads(base.read_text())["verified"] is False
        assert flown[2:] == [tmp / "eval/validation/r1"]


def test_reuse_refuses_another_policy():
    with _sandbox() as (tmp, flown):
        policy = _policy(tmp, "r1", b"one policy")
        _run(evaluate_d3, policy)
        policy.write_bytes(b"trained again under the same name")
        for extra in ([], ["--reuse_unverified"]):
            code, _ = _run(evaluate_d3, policy, *extra)
            assert "another policy file" in code and "--name" in code, code
        # an unverified record of another policy is refused as well
        record = tmp / "eval/validation/r1/metrics.json"
        stored = {**json.loads(record.read_text()), "verified": False}
        record.write_text(json.dumps(stored))
        assert "another policy file" in _run(evaluate_d3, policy)[0]
        # a new shipped D1: the stored D0 and D1 flights are refused
        policy.write_bytes(b"one policy")
        evaluate_d3.D1_SHIPPED.write_bytes(b"a newer D1")
        for extra in ([], ["--reuse_unverified"]):
            code, _ = _run(evaluate_d3, policy, *extra)
            assert "another policy file" in code and "d0_d1" in code, code
        assert len(flown) == 2


def test_reuse_needs_exactly_the_seeds():
    with _sandbox() as (tmp, flown):
        policy = _policy(tmp, "r1", b"one policy")
        _run(evaluate_d3, policy)
        summary = tmp / "eval/validation/r1/summary.csv"
        df = pd.read_csv(summary)
        changed = {
            "missing": df.iloc[1:],
            "twice": pd.concat([df, df.iloc[:1]]),
            "extra": pd.concat([df, df.iloc[:1].assign(seed=999)]),
            "another": df.assign(seed=df["seed"].replace(1, 999)),
            "another drone": df.assign(drone="d1"),
        }
        for why, wrong in changed.items():
            wrong.to_csv(summary, index=False)
            assert policy_state(summary.parent, policy, seeds_of("validation")) == (
                "other seeds"
            ), why
            for extra in ([], ["--reuse_unverified"]):
                code, _ = _run(evaluate_d3, policy, *extra)
                assert "expected seeds" in code, (why, code)
        df.to_csv(summary, index=False)
        assert _run(evaluate_d3, policy)[0] is None
        # D0 and D1 are checked once per drone
        both = tmp / "eval/validation/d0_d1/summary.csv"
        df = pd.read_csv(both)
        df[~((df["drone"] == "d1") & (df["seed"] == 1))].to_csv(both, index=False)
        assert "expected seeds" in _run(evaluate_d3, policy)[0]
        assert len(flown) == 2


def test_baseline_record():
    with _sandbox() as (tmp, flown):
        policy = _policy(tmp, "r1", b"one policy")
        for seed_set in ("validation", "healthy"):
            assert _run(evaluate_d3, policy, "--set", seed_set)[0] is None
            base = tmp / "eval" / seed_set / "d0_d1"
            stored = json.loads((base / "baseline.json").read_text())
            assert stored == {
                "d1_policy": str(evaluate_d3.D1_SHIPPED),
                "d1_policy_sha256": fingerprint(evaluate_d3.D1_SHIPPED),
                "fault_none": seed_set == "healthy",
                "seed_set": seed_set,
                "seed_list": seeds_of(seed_set),
                "verified": True,
            }
            seeds = seeds_of(seed_set)
            assert baseline_state(base, seed_set, seeds) == "verified"
            # flights made with the other fault setting are not these
            other = "healthy" if seed_set == "validation" else "validation"
            assert baseline_state(base, other, seeds) == "other"
        assert len(flown) == 4
        # --limit flies its own D0 and D1 folder, with its own record
        assert _run(evaluate_d3, policy, "--limit", "3")[0] is None
        base = tmp / "eval/validation/d0_d1_first3"
        assert (
            json.loads((base / "baseline.json").read_text())["seed_list"]
            == (seeds_of("validation")[:3])
        )


def test_test_seeds_fly_once():
    # nothing flies here either: the test seeds go to the stand-in fly()
    with _sandbox() as (tmp, flown):
        policy = _policy(tmp, "r1", b"one policy")
        root = tmp / "eval/test"
        assert _run(evaluate_d3, policy, "--set", "test")[0] == "2", "needs --test"
        test = ["--set", "test", "--test"]
        assert _run(evaluate_d3, policy, *test, "--limit", "5")[0] == "2"
        assert _run(evaluate_d3, policy, "--retry_failed_test")[0] == "2"
        assert not root.exists() and not flown
        # D0 and D1 test flights that hold other seeds are refused before any flight
        stored = evaluate_d3.BASELINE_TEST[1]
        both = pd.read_csv(stored)
        both.iloc[1:].to_csv(stored, index=False)
        code, _ = _run(evaluate_d3, policy, *test)
        assert "do not hold exactly" in code and not root.exists() and not flown
        both.to_csv(stored, index=False)
        # a failed attempt: a test folder without COMPLETED.json
        (root / "r1" / "logs").mkdir(parents=True)
        for extra in ([], ["--name", "other"], ["--reuse_unverified"]):
            code, _ = _run(evaluate_d3, policy, *test, *extra)
            assert "--retry_failed_test" in code and "no test result" in code, code
        assert (root / "r1" / "logs").is_dir() and not flown
        assert _run(evaluate_d3, policy, *test, "--retry_failed_test")[0] is None
        assert not (root / "r1" / "logs").exists(), "the failed attempt is gone"
        assert flown == [root / "r1"], "D0 and D1 are read, not flown"
        assert not (root / "d0_d1").exists()
        done = json.loads((root / "COMPLETED.json").read_text())
        assert done["seed_list"] == seeds_of("test") and done["date"]
        assert done["policies"] == [
            {
                "name": "r1",
                "policy": str(policy.resolve()),
                "policy_sha256": fingerprint(policy),
            }
        ]
        assert done["d1_policy_sha256"] == fingerprint(evaluate_d3.D1_SHIPPED)
        # flown: refused afterwards, whatever the options
        for extra in ([], ["--name", "again"], ["--retry_failed_test"]):
            code, _ = _run(evaluate_d3, policy, *test, *extra)
            assert "already flown" in code, code
        assert _run(evaluate_d3, policy, *test, "--limit", "5")[0] == "2"
        assert len(flown) == 1 and (root / "COMPLETED.json").is_file()


def test_select_needs_matching_flights():
    with _sandbox() as (tmp, flown):
        policies = [_policy(tmp, run, run.encode()) for run in ("r1", "r2")]
        _run(evaluate_d3, *policies)
        (tmp / "shipped").mkdir()
        code, text = _run(select_d3, "--runs", "r1", "r2", "--install")
        assert code is None, text
        config = json.loads((tmp / "shipped/policy_config.json").read_text())
        chosen = tmp / config["validation"]["run"] / "policy.pt"
        assert config["policy_sha256"] == fingerprint(chosen)
        assert fingerprint(tmp / "shipped/policy.pt") == fingerprint(chosen)
        assert not (tmp / "shipped/policy.pt.new").exists()
        selection = json.loads((tmp / "selection.json").read_text())
        assert selection["policy_sha256"] == {
            p.parent.name: fingerprint(p) for p in policies
        }
        # r2 trained again under the same name: the flights stored under it are not its
        # own
        policies[1].write_bytes(b"retrained")
        code, _ = _run(select_d3, "--runs", "r1", "r2", "--install")
        assert "r2" in code and "another policy file" in code, code
        policies[1].write_bytes(b"r2")
        (tmp / "eval/validation/r2/metrics.json").unlink()
        assert "nothing shows" in _run(select_d3, "--runs", "r1", "r2")[0]
        _policy(tmp, "r3", b"r3")
        assert "has not flown" in _run(select_d3, "--runs", "r1", "r3")[0]
        # D0 and D1 flown with another D1 than the shipped one
        evaluate_d3.D1_SHIPPED.write_bytes(b"a newer D1")
        assert "d0_d1" in _run(select_d3, "--runs", "r1")[0]
        assert config == json.loads((tmp / "shipped/policy_config.json").read_text())
        assert len(flown) == 3


def test_receipt_records_the_policy_files():
    # 03_fly_batch.py turns --d1 and --d3 into pathlib.Path objects; a file outside the
    # drone folder is recorded by its name
    with tempfile.TemporaryDirectory() as tmp:
        d1, d3 = pathlib.Path(tmp) / "d1.pt", pathlib.Path(tmp) / "d3.pt"
        d1.write_bytes(b"d1 policy")
        d3.write_bytes(b"d3 policy")
        args = argparse.Namespace(
            sim="mujoco", controller="pid", max_thrust=6.0, seeds=[0, 1], d1=d1, d3=d3
        )
        receipt = flight_setup.make_receipt(args)
        assert receipt["policies"] == {
            name: {"path": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for name, p in (("d1", d1), ("d3", d3))
        }
        assert receipt["settings"]["seeds"] == [0, 1]
        assert "d1" not in receipt["settings"], "a Path is still not a setting"
        args.d3 = None  # no D3 policy: d3 does not fly
        assert list(flight_setup.make_receipt(args)["policies"]) == ["d1"]


def test_train_d3_takes_rsl_rl_settings_one_at_a_time():
    from training.d3_ppo_no_controller import train_d3
    from training.shared import ppo

    def settings(update=False, named=None):
        args = argparse.Namespace(
            entropy_coef=None,
            init_std=None,
            save_at=[],
            rsl_rl_update=update,
            rsl_rl_setting=named,
        )
        return train_d3.ppo_settings(args)

    default = settings()
    assert default == {**ppo.SETTINGS, "save_at": []}
    everything = settings(update=True)
    assert everything == {**default, **{k: ppo.RSL_RL[k] for k in ppo.CHOICES}}
    for name in ppo.CHOICES:
        one = settings(named=[name])
        assert [k for k in one if one[k] != default[k]] == [name], name
        assert one[name] == ppo.RSL_RL[name]
    assert settings(named=list(ppo.CHOICES)) == everything
    for s in (everything, settings(named=["std_type"])):  # D3's additions stay
        assert s["last_layer_scale"] == 0.01 and s["max_kl"] == 0.05

    # the command line: refused combinations stop before anything is made; an accepted
    # one gets as far as building the simulator, here a stand-in that stops it
    class Stopped(Exception):
        pass

    def no_simulator(*args, **kwargs):
        raise Stopped

    with tempfile.TemporaryDirectory() as tmp:
        saved = train_d3.DRONE_DIR, train_d3.BatchedDroneSim, sys.argv
        train_d3.DRONE_DIR, train_d3.BatchedDroneSim = pathlib.Path(tmp), no_simulator
        # a checkpoint of a run trained with rsl_rl's gradient clipping only: resuming
        # it with another update setting is refused
        source = pathlib.Path(tmp) / "source"
        source.mkdir()
        config = {"ppo": {"grad_clip": "separate"}, "args": {}}
        (source / "config.json").write_text(json.dumps(config))
        checkpoint = source / "model_10.pt"
        torch.save({"iteration": 10, "model": {"log_std": torch.zeros(4)}}, checkpoint)
        resume = ["--resume", str(checkpoint)]
        assert train_d3.trained_choices(checkpoint, 10) == {
            **{k: v[0] for k, v in ppo.CHOICES.items()},
            "grad_clip": "separate",
        }
        # a later part, resumed at iteration 5 with ppo.py's clipping, reached 10
        config["resumes"] = [{"from_iteration": 5, "ppo": {"grad_clip": "joint"}}]
        (source / "config.json").write_text(json.dumps(config))
        assert train_d3.trained_choices(checkpoint, 10)["grad_clip"] == "joint"
        assert train_d3.trained_choices(checkpoint, 5)["grad_clip"] == "separate"
        del config["resumes"]
        (source / "config.json").write_text(json.dumps(config))
        try:
            for extra, accepted in [
                (["--rsl_rl_update", "--rsl_rl_setting", "shuffle"], False),
                (["--rsl_rl_setting", "shuffle", "--rsl_rl_setting", "shuffle"], False),
                (["--rsl_rl_setting", "max_kl"], False),
                (["--rsl_rl_setting", "shuffle", "--rsl_rl_setting", "std_type"], True),
                (resume, False),
                ([*resume, "--rsl_rl_setting", "shuffle"], False),
                ([*resume, "--rsl_rl_setting", "grad_clip"], True),
            ]:
                sys.argv = ["train_d3.py", "--name", "t", "--overwrite", *extra]
                out = io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                    try:
                        train_d3.main()
                    except SystemExit as stop:
                        assert not accepted and stop.code == 2, (extra, out.getvalue())
                    except Stopped:
                        assert accepted, extra
                    else:
                        raise AssertionError(f"train_d3.py ran through with {extra}")
        finally:
            train_d3.DRONE_DIR, train_d3.BatchedDroneSim, sys.argv = saved


def test_selection_rule():
    def row(run, crash_rate, no_arrival_rate, score):
        return {
            "run": run,
            "crash_rate": crash_rate,
            "no_arrival_rate": no_arrival_rate,
            "S": score,
        }

    rows = [
        row("a", 0.05, 0.00, 0.5),  # best score, but above the crash gate
        row("b", 0.00, 0.05, 0.6),  # next best, but too many flights never reach B
        row("c", 0.02, 0.02, 0.9),
        row("d", 0.00, 0.00, 0.9),  # tie on S: the lower crash rate
        row("e", 0.01, 0.00, 1.1),
    ]
    assert choose(rows)["run"] == "d"
    assert choose(rows[:2]) is None, "nothing within both gates"
    assert no_nan({"a": float("nan"), "b": 1.0, "c": "x"}) == {
        "a": None,
        "b": 1.0,
        "c": "x",
    }


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"[OK] {fn.__name__}")
    print(f"[OK] {len(tests)} tests passed")
