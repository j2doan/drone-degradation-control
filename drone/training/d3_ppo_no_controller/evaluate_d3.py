"""Fly trained D3 policies on a fixed set of seeds in MuJoCo and print their metrics.

Each policy flies every seed with 03_fly_batch.py (several chunks in parallel), like
tune_d1.py does for D1, and is scored with the same metrics
(training/d1_residual_ppo/results_table.py). D0 (the PID) and the shipped D1 fly the
validation and healthy seeds once and are reused afterwards; on the test seeds their
flights are read from data/d0/selection_test and data/d1/selection_test (BASELINE_TEST),
so every table compares the drones on identical flights.

Seed sets (the D1 selection's, training/d1_residual_ppo/tune_d1.py):
    validation: seeds 1-50 plus the 50 severe seeds (40-49% thrust loss) from 51 up.
        For choosing between D3 trainings.
    test: the selection test seeds (50 plain plus 50 severe). Flown ONCE, at the end,
        with the D3 that was chosen on the validation seeds. Needs --test. When the
        flights are done, data/d3/eval/test/COMPLETED.json records them, and the test
        seeds are refused from then on. A test folder without COMPLETED.json is a
        failed or stopped attempt: --retry_failed_test deletes it and flies again.
    healthy: the validation seeds with no fault (--fault none), plus seed 0.

Output in data/d3/eval/<set>/<name>/: summary.csv (one row per seed and drone) and
metrics.json (the policy file and its sha256, the seeds, the metrics). <name> is the
policy's run folder unless --name is given. On the validation and healthy seeds D0 and
D1 fly into <set>/d0_d1/, with baseline.json (the D1 file and its sha256, the seeds,
whether --fault none was used).

Stored flights are reused only if their record names the same policy file (same
sha256) and their summary.csv holds exactly the expected seeds, once per drone.
Flights with no record (a folder made without one, or a run stopped before its
record was written) are refused unless --reuse_unverified is given; they are then
reused and marked "verified": false. Flights recorded for another policy file are
always refused.

Usage (from the drone folder; .venv-mujoco/Scripts/python on Windows):
    .venv-mujoco/bin/python training/d3_ppo_no_controller/evaluate_d3.py \\
        data/d3/my_run/policy.pt data/d3/my_run2/policy.pt
    .venv-mujoco/bin/python training/d3_ppo_no_controller/evaluate_d3.py \\
        data/d3/my_run/policy.pt --set healthy
"""

import argparse
import datetime
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/

import numpy as np
import pandas as pd

from training.d1_residual_ppo.hard_seeds import severe_seeds
from training.d1_residual_ppo.results_table import policy_metrics

DRONE_DIR = pathlib.Path(__file__).resolve().parents[2]
EVAL = DRONE_DIR / "data" / "d3" / "eval"
SETS = ("validation", "test", "healthy")
BASELINES = "d0_d1"  # folder of the D0 and D1 flights of a seed set
BASELINE_RECORD = "baseline.json"  # in that folder: which D1 file and seeds flew
COMPLETED = "COMPLETED.json"  # in eval/test: written once the test seeds are flown
# what 03_fly_batch.py flies as d1 when no --d1 is given
D1_SHIPPED = DRONE_DIR / "training" / "d1_residual_ppo" / "policy.pt"
# D0 and D1 on the test seeds, flown once by 03_fly_batch.py; the shipped D1 is the
# policy.pt of model022_rep1 (same sha256 as D1_SHIPPED)
BASELINE_TEST = [
    DRONE_DIR / "data" / "d0" / "selection_test" / "summary.csv",
    DRONE_DIR / "data" / "d1" / "selection_test" / "model022_rep1" / "summary.csv",
]
COLUMNS = {  # metrics.json key: table heading
    "crash_rate": "crash rate",
    "no_arrival_rate": "never reaches B",
    "duration_s": "time to B [s]",
    "recovery_s": "recovery [s]",
    "alt_loss_m": "altitude lost [m]",
    "max_tilt_deg": "largest tilt [deg]",
    "smoothness": "motor jitter",
    "final_dist_m": "final distance [m]",
}


def seeds_of(name: str) -> list:
    if name == "test":
        return list(range(301, 351)) + severe_seeds(351)
    validation = list(range(1, 51)) + severe_seeds(51)
    return [0, *validation] if name == "healthy" else validation


def fly(out: pathlib.Path, seeds, drones, jobs: int, extra) -> pd.DataFrame:
    """Fly `drones` on `seeds` in `jobs` parallel chunks; returns the merged summary."""
    chunks = [c.tolist() for c in np.array_split(seeds, min(jobs, len(seeds)))]
    procs = []
    for j, chunk in enumerate(chunks):
        name = (out / f"part{j}").relative_to(DRONE_DIR / "data").as_posix()
        cmd = [sys.executable, "03_fly_batch.py", "--sim", "mujoco", "--headless"]
        cmd += ["--name", name, "--overwrite", "--summary_only"]
        cmd += ["--seeds", *map(str, chunk), "--drones", *drones, *extra]
        (out / "logs").mkdir(parents=True, exist_ok=True)
        log = open(out / "logs" / f"part{j}.log", "w")  # noqa: SIM115
        procs.append(
            (subprocess.Popen(cmd, cwd=DRONE_DIR, stdout=log, stderr=log), log)
        )
    codes = []
    for proc, log in procs:
        codes.append(proc.wait())
        log.close()
    parts = [out / f"part{j}" / "summary.csv" for j in range(len(chunks))]
    if any(codes) or not all(f.is_file() for f in parts):
        raise RuntimeError(f"flights failed: see {out / 'logs'}")
    df = pd.concat([pd.read_csv(f) for f in parts]).sort_values(["drone", "seed"])
    df.to_csv(out / "summary.csv", index=False)
    return df


def fingerprint(policy: pathlib.Path) -> str:
    return hashlib.sha256(policy.read_bytes()).hexdigest()


def flown_exactly(df: pd.DataFrame, seeds, drones) -> bool:
    """Does a summary hold exactly these seeds, once each, for each of these drones,
    and no other drone?"""
    if sorted(set(df["drone"])) != sorted(drones):
        return False
    want = sorted(int(s) for s in seeds)
    return all(
        sorted(df.loc[df["drone"] == d, "seed"].astype(int).tolist()) == want
        for d in drones
    )


def read_record(path: pathlib.Path) -> dict:
    """A stored JSON record, or {} if there is none or it cannot be read."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def baseline_test_flights(seeds) -> pd.DataFrame:
    """The D0 and D1 test flights in BASELINE_TEST. Refuses any that are missing or do
    not hold exactly `seeds` once per drone. D1's flights are read from
    data/d1/selection_test/model022_rep1, the same policy as
    training/d1_residual_ppo/policy.pt (the shipped D1); D0's from
    data/d0/selection_test."""
    missing = [str(f) for f in BASELINE_TEST if not f.is_file()]
    if missing:
        raise SystemExit(f"[ERROR] no D0 and D1 test flights: {', '.join(missing)}")
    df = pd.concat([pd.read_csv(f) for f in BASELINE_TEST])
    if not flown_exactly(df, seeds, ["d0", "d1"]):
        raise SystemExit(
            f"[ERROR] {BASELINE_TEST} do not hold exactly the {len(seeds)} test seeds "
            "once per drone."
        )
    return df


def stored_state(out: pathlib.Path, record: str, expect: dict, seeds, drones) -> str:
    """What the folder `out` holds, checked before its flights are reused.

    "none": no summary.csv, so nothing to reuse.
    "other": its record (the file `record`) differs from `expect`: another policy file
        or other settings.
    "other seeds": summary.csv does not hold exactly `seeds` once per drone.
    "unverified": nothing says which policy flew them: no record, a key of `expect`
        missing, or a record marked "verified": false.
    "verified": the record matches `expect` and summary.csv holds exactly `seeds`.
    """
    if not (out / "summary.csv").is_file():
        return "none"
    stored = read_record(out / record)
    if any(stored.get(k) is not None and stored[k] != v for k, v in expect.items()):
        return "other"
    if not flown_exactly(pd.read_csv(out / "summary.csv"), seeds, drones):
        return "other seeds"
    if any(stored.get(k) is None for k in expect) or stored.get("verified") is False:
        return "unverified"
    return "verified"


def same_policy(out: pathlib.Path, policy: pathlib.Path) -> bool:
    """Does the metrics.json in `out` say this policy file (same sha256) flew there?
    False when there is no such record. Flights are reused by folder name, so a
    policy trained again under the same name must not inherit another policy's results.
    """
    stored = read_record(out / "metrics.json").get("policy_sha256")
    return stored is not None and stored == fingerprint(policy)


def policy_state(out: pathlib.Path, policy: pathlib.Path, seeds) -> str:
    """stored_state of a D3 folder: flown by this policy file, as drone d3."""
    expect = {"policy_sha256": fingerprint(policy)}
    return stored_state(out, "metrics.json", expect, seeds, ["d3"])


def baseline_expect(seed_set: str) -> dict:
    """What baseline.json must say for the D0 and D1 flights of a seed set to be
    reused: the D1 file that 03_fly_batch.py flies, and the same fault setting."""
    return {
        "d1_policy_sha256": fingerprint(D1_SHIPPED),
        "fault_none": seed_set == "healthy",
    }


def baseline_state(base: pathlib.Path, seed_set: str, seeds) -> str:
    """stored_state of the D0 and D1 folder of a seed set."""
    expect = baseline_expect(seed_set)
    return stored_state(base, BASELINE_RECORD, expect, seeds, ["d0", "d1"])


def policy_record(policy: pathlib.Path, seed_set: str, seeds, verified: bool) -> dict:
    """What metrics.json says about a D3 folder's flights besides their metrics."""
    return {
        "policy": str(policy),
        "policy_sha256": fingerprint(policy),
        "seed_set": seed_set,
        "seed_list": [int(s) for s in seeds],
        "verified": verified,
    }


def baseline_record(seed_set: str, seeds, verified: bool) -> dict:
    """baseline.json: which D1 file, seeds and fault setting D0 and D1 flew with."""
    return {
        "d1_policy": str(D1_SHIPPED),
        **baseline_expect(seed_set),
        "seed_set": seed_set,
        "seed_list": [int(s) for s in seeds],
        "verified": verified,
    }


def metrics_record(record: dict, metrics: dict) -> dict:
    """metrics.json: the record, then the metrics. The record's keys win; the metrics'
    seed count is kept as seed_count, since seed_list holds the seeds themselves."""
    renamed = {("seed_count" if k == "seeds" else k): v for k, v in metrics.items()}
    return {**record, **{k: v for k, v in renamed.items() if k not in record}}


def may_reuse(state: str, out: pathlib.Path, seeds, reuse_unverified: bool, hint: str):
    """Act on a stored_state: None = nothing stored, fly; True = reuse; False = reuse
    flights nobody can vouch for (only with --reuse_unverified). Refuses the rest.
    `hint` says how to fly them again."""
    if state == "none":
        return None
    if state == "verified":
        return True
    if state == "other":
        raise SystemExit(
            f"[ERROR] {out} holds flights made with another policy file or other "
            f"settings than this run would use. {hint}"
        )
    if state == "other seeds":
        raise SystemExit(
            f"[ERROR] {out / 'summary.csv'} does not hold exactly the {len(seeds)} "
            f"expected seeds once per drone. {hint}"
        )
    if not reuse_unverified:
        raise SystemExit(
            f"[ERROR] {out} holds flights with no record of the policy file that flew "
            "them (a folder made without records, or a run stopped before its record "
            "was written). "
            f"{hint} Or add --reuse_unverified to use them anyway, marked unverified."
        )
    print(f"[WARN] reusing {out}: no record shows which policy flew it (unverified)")
    return False


def check_test_folder(root: pathlib.Path, retry_failed: bool) -> None:
    """The test seeds are flown once. Refuse if COMPLETED.json says they were. A test
    folder without it is a failed or stopped attempt with no result: refuse it too,
    unless retry_failed, which deletes that folder so the test seeds fly again."""
    if (root / COMPLETED).is_file():
        raise SystemExit(
            f"[ERROR] {root / COMPLETED} exists: the test seeds were already flown. "
            "They are used once."
        )
    if root.exists():
        if not retry_failed:
            raise SystemExit(
                f"[ERROR] {root} exists without {COMPLETED}: a test flight "
                "failed or was stopped, so no test result exists. Look at it, then "
                "add --retry_failed_test to delete it and fly the test seeds again."
            )
        assert root.name == "test", root
        print(f"[WARN] deleting the incomplete test flights in {root}")
        shutil.rmtree(root)


def metrics_of(df: pd.DataFrame, seed_set: str) -> dict:
    """The selection metrics of one drone's summary rows as plain floats.

    The healthy set has no faulted flights to score: its metrics are over all flights.
    """
    if seed_set != "healthy":
        return {k: float(v) for k, v in policy_metrics(df).items()}
    ok = df[~df["crashed"].astype(bool)]
    return {
        "seeds": len(df),
        "crashes": int(df["crashed"].sum()),
        "crash_rate": float(df["crashed"].mean()),
        "arrived": int(ok["time_to_arrive"].notna().sum()),
        "duration_s": float(ok["time_to_arrive"].fillna(ok["duration_s"]).median()),
        "max_tilt_deg": float(ok["max_tilt_deg"].median()),
        "smoothness": float(ok["smoothness"].median()),
        "final_dist_m": float(ok["final_dist_to_B"].median()),
        "mean_dev_m": float(ok["mean_deviation"].median()),
        "max_dev_m": float(ok["max_deviation"].median()),
    }


def table(rows: dict) -> str:
    """rows = {label: metrics}; a text table of the COLUMNS every row has."""
    keys = [k for k in COLUMNS if all(k in m for m in rows.values())]
    width = max(len(label) for label in rows)
    lines = ["  ".join([" " * width] + [f"{COLUMNS[k]:>18}" for k in keys])]
    for label, m in rows.items():
        cells = [
            f"{m[k]:>17.1%} " if k.endswith("_rate") else f"{m[k]:>18.3f}" for k in keys
        ]
        lines.append("  ".join([f"{label:<{width}}"] + cells))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("policies", nargs="+", help="D3 policy.pt files to fly.")
    parser.add_argument("--set", default="validation", choices=SETS, dest="seed_set")
    parser.add_argument("--name", help="Output folder name (one policy only).")
    parser.add_argument("--jobs", type=int, default=6, help="Parallel flight chunks.")
    parser.add_argument(
        "--limit", type=int, help="Fly only the first K seeds (a quick look)."
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Required with --set test: the test seeds are flown once.",
    )
    parser.add_argument(
        "--retry_failed_test",
        action="store_true",
        help="With --set test: delete a test folder that has no COMPLETED.json (a "
        "failed or stopped attempt) and fly the test seeds again.",
    )
    parser.add_argument(
        "--reuse_unverified",
        action="store_true",
        help="Reuse stored flights that have no record of the policy that flew them; "
        'their record then says "verified": false.',
    )
    args = parser.parse_args()
    policies = [pathlib.Path(p).resolve() for p in args.policies]
    for p in policies:
        if not p.is_file():
            parser.error(f"no file {p}")
    if args.name and len(policies) > 1:
        parser.error("--name names one policy's output; give one policy")
    if len({p.parent.name for p in policies}) < len(policies):
        parser.error("two policies would fly into the same folder: fly them apart")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.retry_failed_test and args.seed_set != "test":
        parser.error("--retry_failed_test is only for --set test")
    root = EVAL / args.seed_set
    if args.seed_set == "test":
        if not args.test:
            parser.error("--set test flies the test seeds, once: add --test to confirm")
        if args.limit is not None:
            parser.error("--limit cannot be used on the test seeds")
        check_test_folder(root, args.retry_failed_test)
    seeds = seeds_of(args.seed_set)[: args.limit]
    extra = ["--fault", "none"] if args.seed_set == "healthy" else []
    suffix = f"_first{args.limit}" if args.limit else ""

    # check every stored folder before flying anything, so a refusal comes first
    base = root / (BASELINES + suffix)
    base_record = baseline_record(args.seed_set, seeds, True)
    stored = args.seed_set == "test"  # D0 and D1 are read from BASELINE_TEST
    base_known = (
        True
        if stored
        else may_reuse(
            baseline_state(base, args.seed_set, seeds),
            base,
            seeds,
            args.reuse_unverified,
            "Delete that folder to fly D0 and D1 again.",
        )
    )
    jobs = []
    for p in policies:
        name = (args.name or p.parent.name) + suffix
        out = root / name
        known = may_reuse(
            policy_state(out, p, seeds),
            out,
            seeds,
            args.reuse_unverified,
            "Delete that folder, or give this policy another --name.",
        )
        record = policy_record(p, args.seed_set, seeds, True)
        jobs.append((p, name, out, record, known))

    rows = {}
    if stored:
        df = baseline_test_flights(seeds)
    elif base_known is None:
        print(f"[EVAL] D0 and D1 on {len(seeds)} {args.seed_set} seeds", flush=True)
        df = fly(base, seeds, ["d0", "d1"], args.jobs, extra)
    else:
        df = pd.read_csv(base / "summary.csv")
    if not stored:
        base_record["verified"] = base_known is not False
        (base / BASELINE_RECORD).write_text(json.dumps(base_record, indent=1))
    for drone, label in (("d0", "D0 (PID)"), ("d1", "D1 (shipped)")):
        rows[label] = metrics_of(df[df["drone"] == drone], args.seed_set)
    for p, name, out, record, known in jobs:
        if known is None:
            print(f"[EVAL] {name} on {len(seeds)} {args.seed_set} seeds", flush=True)
            df = fly(out, seeds, ["d3"], args.jobs, [*extra, "--d3", str(p)])
        else:
            df = pd.read_csv(out / "summary.csv")
        record["verified"] = known is not False
        rows[f"D3 {name}"] = metrics_of(df, args.seed_set)
        (out / "metrics.json").write_text(
            json.dumps(metrics_record(record, rows[f"D3 {name}"]), indent=1)
        )
    print(f"[RESULT] {args.seed_set} seeds ({len(seeds)} flights per drone), MuJoCo")
    print(table(rows))
    if args.seed_set == "test":
        done = {
            "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "policies": [
                {"name": name, **{k: r[k] for k in ("policy", "policy_sha256")}}
                for _, name, _, r, _ in jobs
            ],
            "d1_policy": base_record["d1_policy"],
            "d1_policy_sha256": base_record["d1_policy_sha256"],
            "seed_list": [int(s) for s in seeds],
        }
        (root / COMPLETED).write_text(json.dumps(done, indent=1))
        print(f"[RESULT] the test seeds are flown: {root / COMPLETED}")


if __name__ == "__main__":
    main()
