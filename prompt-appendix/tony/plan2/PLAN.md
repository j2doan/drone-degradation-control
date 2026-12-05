# D2: the second selection gate and the shipped policy

## Summary
The main pipeline added a second way for a drone to fail: staying in the air but never coming within 0.10 m of B.
I brought my copy of the pipeline up to date, applied both gates (crash rate at most 2% and no-arrival rate at most
2%) in my D2 selection script, picked and recorded the shipped policy, and rebuilt the D2 reports from the flights I
had already saved, with nothing flown again. Nothing was retrained. The chosen k (4) and the shipped rep (rep 1) did
not change.

## Where we were
- D2 is D1 (residual PPO on top of a PID controller) plus a memory of the last k observations. History is the only
  difference from D1: same reward, same training settings, same 5 reps.
- I had trained 5 reps for each of k = 2, 4 and 8, chosen k on the validation seeds, and flown the test seeds once
  for k = 4 (7.2% +- 0.4% crashes, against 8.4% +- 1.4% for D1).
- The main pipeline then changed its selection rule. D1 itself did not change: the same policy ships, the
  rewards have the same weights, and the training settings are the same.

## Prompts and decisions (in order)

### 1. What changed in the main pipeline
I read the changes before touching anything:
- A flight that stays in the air but never comes within 0.10 m of B now counts against a drone. It is reported as the
  no-arrival rate: the share of survivable faults flown without a crash but with no arrival. The crash rate is
  unchanged and still comes first.
- A drone must have a crash rate of at most 2% and a no-arrival rate of at most 2% (`CRASH_GATE` and `ARRIVAL_GATE`
  in `training/d1_residual_ppo/selection_weights.py`). Among the drones that pass both, the lowest score S wins.
- `results_table.policy_metrics(summary_df)` now also returns `no_arrival_rate`, and `select_d1.py` applies both
  gates.
- The flight window did not change: a flight lasts the longer of "travel time + 3 s hold" and "fault time + 10 s".
- `sample_run/` was regenerated with the current code, and the README has the new numbers and a reorganised Fly
  section.

### 2. Update my copy of the pipeline
I synced the files that changed:
- `training/d1_residual_ppo/results_table.py`, `selection_weights.py`, `select_d1.py`, `test_selection.py`;
- `README.md`;
- everything under `sample_run/`.

Decision: my own files in `training/d2_residual_ppo_memory/` and my `--d2` change in `03_fly_batch.py` were not
affected. After the sync, `03_fly_batch.py` differs from the main pipeline's only by the `--d2` flag.

### 3. Nothing changes in how D2 is trained
Same reward (D1's `rewards.py`), same `TRAIN_CFG`, same settings, same 5 reps.

Decision: no retraining.

### 4. Apply both gates in `select_d2.py`
I updated `select_d2.py` so that it:
- applies both gates and adds a "Never reaches B" column;
- chooses and records the shipped rep;
- rebuilds the test report from saved flights instead of flying again.

Decision: choose k on the validation seeds only, and require both gates. A value of k whose 5-rep mean fails either
gate is not a candidate. The test seeds stay used once, for the final D2 only. This is why the script rebuilds
reports from saved flights: the report format changed after the test seeds had been flown.

Bug found and fixed: a loop variable overwrote the shipped rep in the report, so it named rep 4 with rep 1's score.
The selection rule itself was correct; only the report was wrong. I fixed the variable and rebuilt the reports.

### 5. Rebuild the reports and report the no-arrival rate
I rebuilt the validation and test reports from the saved flights, with nothing flown again, and reported the
no-arrival rate for D2 next to the crash rate on validation and on the test set.

Result: k = 4 and rep 1 are unchanged. D2's no-arrival rate is 0.6% on validation and 1.4% +- 1.4% on the test set.
D1's is 0.8% on validation and 1.0% +- 1.1% on the test set.

### 6. The shipped policy
Decision: ship rep 1 of k = 4, the rep with the lowest per-rep S among the reps within both gates, judged on
validation only. It is saved at `training/d2_residual_ppo_memory/policy.pt`, with `policy_config.json`.

### 7. Reproduce D0 on the earlier development set
I re-flew D0 on the earlier development set (50 seeds plus 50 severe seeds). It matches the main pipeline's D0
row in every column, which shows the two setups are the same.

## Tools
An AI coding assistant.

## How it was tested
- `training/d1_residual_ppo/test_selection.py` passes (`[PASS] test_selection`) in the local CPU environment.
- The batched-simulator check (`training/shared/check_batched_sim.py` on `sample_run/mujoco`) passes: 10/10 seeds.
- The rebuilt reports keep k = 4 and rep 1, and the report names the shipped rep with its own score.

## Outcome (for reference)
Reference numbers on the earlier development set (50 seeds plus 50 severe seeds, 100 flights, MuJoCo). D1 is
the mean over 5 reps.

| | Crash rate | Never reaches B | Time to B | Recovery | Altitude lost | Largest tilt | Motor jitter |
|---|---|---|---|---|---|---|---|
| D0 | 26% | 31% | 14.6 s | 7.5 s | 0.89 m | 7.6° | 0.010 |
| D1 | 8.4% ± 1.4% | 1.0% ± 1.1% | 11.2 s | 2.8 s | 0.27 m | 9.6° | 0.041 |

Validation, D1 (5 reps): crash rate 1.8%, no-arrival rate 0.8%.

- The shipped D2 is rep 1 of k = 4. Both gates are passed; nothing was retrained and the test seeds were not flown
  again.
- D2 (k = 4), validation: crash rate 1.6% +- 1.4%, no-arrival rate 0.6%.
- D2 (k = 4), earlier development set: crash rate 7.2% +- 0.4%, no-arrival rate 1.4% +- 1.4%.
