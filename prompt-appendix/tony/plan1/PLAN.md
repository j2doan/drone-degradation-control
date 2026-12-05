# D2: build, train and evaluate

## Summary
D2 is the PID, plus a bounded PPO correction (like D1), plus a memory of the last k observations. I moved my memory-wrapper prototype into the repo, adapted it to the current layout, trained D2 exactly like D1, and evaluated it exactly like D1, so that history is the only difference between D1 and D2. I built the training script, the flight wrapper, the `--d2` / `--d2_k` flags, a plumbing check, and a selection script; trained 5 reps for each of k = 2, 4 and 8 on a shared GPU cluster; chose k on the validation seeds; flew the test seeds once; and shipped one policy.

## Where we were
- D0 is the PID baseline. D1 (PID + residual PPO) is trained and selected. Its policy ships as `training/d1_residual_ppo/policy.pt` with `policy_config.json`, and `03_fly_batch.py` flies it as `d1` by default.
- D1's reward weights came from a formal procedure (multi-objective search, confirmation over 5 reps, a fixed selection rule, one flight of the test set). `training/d1_residual_ppo/rewards.py` holds them. D2 uses them unchanged.
- D1 results to compare against (the earlier development test set: 100 flights, 50 seeds plus 50 severe seeds, MuJoCo; D1 is the mean over 5 reps):

  | | Crash rate | Time to B | Recovery | Altitude lost | Largest tilt | Motor jitter |
  |---|---|---|---|---|---|---|
  | D0 | 26% | 14.6 s | 7.5 s | 0.89 m | 7.6° | 0.010 |
  | D1 | 8.4% ± 1.4% | 11.2 s | 2.8 s | 0.27 m | 9.6° | 0.041 |

- A rep is the same settings trained again with another PPO seed (`--seed`). Training flights use flight seeds >= 1,000,000, so they never overlap the evaluation seeds. Reps differ a lot in crash rate, so several reps are always trained and reported.
- The policies see 23 values (`OBS_NAMES` in `core/drone_registry.py`), never the fault: target relative position and velocity, linear velocity, quaternion, noisy accelerometer, noisy gyro, and the previous four motor commands. With k = 4 the stacked input is 4 x 23 = 92 values.
- My prototype (`HistoryPolicy`, its tests, the plumbing check) is the memory part. Its old sizes (26 and 104) were out of date, and it used old module names (`drones.py` is now `core/drone_registry.py`, `common.py` is now `core/flight_setup.py`, `sim_mujoco.py` is now `simulators/mujoco_backend.py`).
- D1's training settings, which D2 must match: 1000 iterations, 4096 drones, `--healthy_frac 0.2`, the default `--entropy_coef` and `--init_std`, 5 reps with `--seed 0` to `--seed 4`. PPO is `rsl_rl` 5.5.1.

## Prompts and decisions (in order)

### 1. Move the memory wrapper and fix its imports (tasks 1 and 2)
Task 1: I move `history_policy.py`, `test_history_policy.py` and `plumbing_check.py` into `training/d2_residual_ppo_memory/`.

Task 2: I fix the imports. I use `from core.drone_registry import OBS_NAMES, ...` and replace the old path hack with the repo's usual lines at the top of each file that is run directly:
```python
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # drone/
```
In `plumbing_check.py` I use `from core import flight_setup as common`, and I check that the names it calls (`build_parser`, `parse_args`, `session`, `make_world`, `prepare_flight`, `fly`, `STATE_COLUMNS`) still exist.

Decision: no path reaches outside `drone/`. Everything is resolved from the file location.

### 2. Observation size (task 3)
Task 3: `OBS_DIM = len(OBS_NAMES)` is 23 by itself. I fix every test or message that assumes 26 or 104 (`stacked_dim` for k = 4 is now 92) and run the tests until they pass.

Decision: the observation size comes from `OBS_NAMES`, so it follows the repo and cannot drift.

### 3. Plumbing check (task 7)
Task 7: a zero-output D2 must fly exactly like D0 in MuJoCo, seeds 0-2. Every logged value differs by exactly 0, `act()` is called once per step and `reset()` once per flight, and the first history is the first observation repeated.

Decision: I did this before writing the training script, so the flight side was proven before anything was trained. The check passes with a difference of exactly 0.

### 4. Write `train_d2.py` (task 4)
Task 4: I write `train_d2.py` next to the wrapper, mirroring `training/d1_residual_ppo/train_d1.py`.
- Same as D1: the same `BatchedDroneSim`, the same `TRAIN_CFG` (imported from `train_d1`), the same reward (`from training.d1_residual_ppo import rewards`), the same flags and training settings.
- Only difference: the actor and critic see the last k observations stacked, shape `(N, k*23)`.
- Stacking is done in the rsl_rl adapter (the `SimForRslRl` pattern): a `(N, k, 23)` buffer is rolled every step (oldest dropped, newest appended), oldest first and newest last as in `HistoryPolicy`. When a drone's flight ends (crash or time-out) its whole history is refilled with its new first observation (repeat-fill).
- I add a `--k` flag (default 4) and save `k` in `config.json`. The exported `policy.pt` takes `(N, k*23)` inputs with input normalisation inside, as in D1. Output goes to `data/d2/<name>/`.

Decision: `BatchedDroneSim.step` restarts finished drones before it returns, so the observation it returns for a drone that crashed or timed out is already the first observation of the next flight. The adapter refills that drone's history with it. This matches what `HistoryPolicy` does in flight.

Decision (addition to the plan): I wrote `test_train_d2.py`, which checks that training and flight build identical inputs at every step, because that match is the one thing that fails silently.
- Problem: its first version failed, because the test itself changed the drones' clocks after the adapter had captured their history.
- Fix: set the clocks first. The code was right; the test setup was wrong.

Smoke run: 10 iterations, 512 drones, on the local CPU, about 22 s. The saved `policy.pt` takes 92 inputs and refuses 23.

### 5. Evaluation wrapper and `03_fly_batch.py` flags (tasks 5 and 6)
Task 5: I fly D2 as `HistoryPolicy(TorchScriptPolicy(path), k)`. The network is `TorchScriptPolicy` (`training/shared/load_policy.py`, torch only, returns the mean output clipped to [-1, 1]). The fill rule, k and the order are identical to training.

Task 6: I add `--d2 <policy.pt>` and `--d2_k` to `03_fly_batch.py`, next to `--d1`.
- `--d2` defaults to `None`; `--d2_k` defaults to 4.
- If `--d2` is given, a relative path is resolved against the drone folder, and `parser.error(...)` is called if the file does not exist.
- The existing check still refuses `--drones d2` when no `--d2` is given, and keeps refusing d3.
- In `main()`: `if args.d2: register_policy("d2", HistoryPolicy(TorchScriptPolicy(args.d2), args.d2_k))`.

Decision: this is the only shared file I touch. Anything else outside `training/d2_residual_ppo_memory/` is left to the main pipeline. I also added checks for k < 1.

### 6. Train D2 (task 8)
Task 8: train 5 reps (`--seed 0` to `--seed 4`) with D1's settings, k = 4.

Decision: I trained on a shared GPU cluster instead of the main machine, because it was available right away. The first GPU pod waited about 35 minutes in the queue.

Problem: the cluster image's torch was 2.2.1, and the code needs 2.9 or newer. Fix: I built a separate environment there with torch 2.14.1+cu126. The D2 tests and the plumbing check passed in it. A 20-iteration run took 0.41 s per iteration, so a full run takes about 8 minutes.

Result: k = 4, 5 reps took about 40 minutes in all. Every run finished all 1000 iterations, with final rewards of 1246-1344.

Decision: I also trained k = 2 and k = 8 (5 reps each), so that the choice of k is a real comparison. The plan allows comparing k on the validation seeds.

Problems during that training:
- The SSH session dropped. Training continued because it runs with `nohup`.
- The first pod was stopped a little after its 6-hour limit, after the k = 2 runs had finished and before any k = 8 run had.
- The k = 8 runs finished in a new pod. The training loop skips runs that already have a `policy.pt`, so nothing was retrained.

### 7. Evaluate exactly like D1 (task 9)
Task 9: seed sets are fixed and reproducible from the code: validation is seeds 1-50 + `severe_seeds(51)`, the earlier development test set is 50 further seeds + 50 severe seeds (`training/d1_residual_ppo/hard_seeds.py`). Metrics come from `results_table.policy_metrics(summary_df)`. MuJoCo batches are flown with `03_fly_batch.py --sim mujoco --drones d2 --d2 ... --seeds <list>`. If several k are compared, k is chosen on the validation seeds only. The chosen k's 5 reps are then flown once on the test seeds, reporting mean ± std in the same columns as the D1 table. Outputs go to `data/d2/selection_val/` and `data/d2/selection_test/`, one `model<k>_rep<r>/` per policy. The Isaac check of the final D2 was done on the main pipeline side.

Decision: I wrote `select_d2.py` and its tests. It chooses k on the validation seeds with D1's rule and flies the test seeds once. It refuses a second `--test`, and refuses a policy whose `config.json` records a different k. A dry run on untrained policies worked end to end.

Problem: the first validation of k = 4 took about an hour. Cause: each of the 8 parallel flight processes started many torch threads, and they fought over the CPUs. Fix: `OMP_NUM_THREADS=1`. With it, 1000 flights took about 10 minutes.

Decision: k = 4. All three k pass the crash gate, and k = 4 has the lowest S (D1's selection score, relative to k = 4).

Decision: the shipped policy is chosen with D1's rule for its shipped policy, on validation only: rep 1 of k = 4. I copied it to `training/d2_residual_ppo_memory/policy.pt` with `policy_config.json`.

Problem found later: a loop variable in the report overwrote the shipped rep, so the report named rep 4 with rep 1's score. The selection rule itself was correct. Fix: I corrected the report code and rebuilt the reports from the saved flights, with nothing flown again. k = 4 and rep 1 are unchanged.

I also re-flew D0 on the test seeds. It reproduces the main pipeline's D0 numbers exactly, which shows the setups match.

## Tools
An AI coding assistant.

## How it was tested
- Unit tests, each run with `python <file>` and printing a pass line: `core/test_drone_registry.py`, `training/shared/test_batched_sim.py`, `training/shared/test_load_policy.py`, `training/d1_residual_ppo/test_selection.py`, `training/d2_residual_ppo_memory/test_history_policy.py` (success line: ALL HISTORY POLICY TESTS PASSED), and the new `test_train_d2.py` and tests for `select_d2.py`.
- Plumbing check: `training/d2_residual_ppo_memory/plumbing_check.py --seeds 0 1 2` (success line: PLUMBING CHECK PASSED). A zero-output D2 flies exactly like D0 on seeds 0-2, with a difference of exactly 0.
- `test_train_d2.py` checks that training and flight build identical stacked inputs at every step.
- Smoke run: 10 iterations on the local CPU, then the saved `policy.pt` was checked to accept 92 inputs and refuse 23.
- The same tests and the plumbing check were re-run in the separate cluster environment (torch 2.14.1).
- Seed sets: validation seeds chose k and the shipped rep; the test seeds were flown once and never used to choose or retrain anything.
- A check of every run's settings against D1's `policy_config.json`: the PPO settings are identical, and the rewards match D1's to within 0.04%, because `rewards.py` stores them rounded.

Command to fly D2 from inside the drone folder:
```bash
./run.sh 03_fly_batch.py --sim mujoco --name d2_10 --runs 10 --headless --drones d2 --d2 training/d2_residual_ppo_memory/policy.pt --d2_k 4
```

## Outcome (for reference)
- Validation (100 seeds per policy, mean over 5 reps; S relative to k = 4):

  | k | S | Crash rate | Time to B | Recovery | Altitude lost | Largest tilt | Motor jitter |
  |---|---|---|---|---|---|---|---|
  | 2 | 1.005 | 0.8% | 11.0 s | 2.06 s | 0.21 m | 10.1° | 0.056 |
  | **4** | **1.000** | 1.6% | 11.1 s | 1.93 s | 0.17 m | 10.7° | 0.055 |
  | 8 | 1.112 | 1.8% | 10.9 s | 1.81 s | 0.13 m | 10.7° | 0.084 |

  D1 on the same seeds crashed 1.8%. Longer memory gives faster recovery and less altitude lost, but busier motors at k = 8.
- Chosen k = 4 (92 inputs). Shipped policy: rep 1, at `training/d2_residual_ppo_memory/policy.pt`.
- On the earlier development test set, D2 (k = 4) crashed 7.2% ± 0.4% of flights, against 8.4% ± 1.4% for D1.
- Training: 5 reps for each of k = 2, 4 and 8 (15 runs), about 8 minutes each, all finished 1000 iterations.
- The Isaac check of the shipped D2 was done on the main pipeline side (see plan3).
