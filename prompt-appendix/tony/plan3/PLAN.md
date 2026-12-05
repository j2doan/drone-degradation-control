# D2: status and handoff

## Summary
D2 (a PID controller plus a residual PPO policy that sees the last k observations) was built, trained, selected on
validation seeds, and flown once on the test seeds. The shipped policy is rep 1 of k = 4. On the earlier development
test set it crashed 7.2% of flights, against 8.4% for D1 and 26% for D0, with about 30% faster recovery and 30% less
altitude lost than D1. The six items that remained open were closed: D2 is merged into the main pipeline as
opt-in flags, and the checks and an Isaac flight of the shipped policy pass there.

## Where we were
- Plan 1 covered building, training and evaluating D2. Plan 2 covered the second selection gate and syncing to the
  main pipeline's D1 selection snapshot.
- D0 (PID baseline) and D1 (residual PPO) existed in the main pipeline; D2 added memory of the last k observations
  on top of D1's setup.
- Six items were open: re-run the five checks, check that the shipped policy loads with a newer torch, an Isaac check
  of the shipped D2, a merge into the main pipeline, a D1 row in D2's report, and D2 in the sample run.

## Prompts and decisions (in order)

### 1. Plan 1: build, train and evaluate D2
1. **Moved the memory wrapper** (`history_policy.py`, `test_history_policy.py`, `plumbing_check.py`) into
   `drone/training/d2_residual_ppo_memory/` and fixed the imports. *Check:* `test_history_policy.py` passes, and no
   path reaches outside `drone/`.
2. **Observation size from `OBS_NAMES`:** 23, so 92 with k = 4.
3. **`train_d2.py`,** mirroring `train_d1.py`, with `HistorySimForRslRl`. A finished drone's history is refilled
   with the observation `BatchedDroneSim` returns for it, which is already the first observation of its next flight.
   *Check:* `test_train_d2.py`: training and flight build identical inputs for k = 1, 2 and 4.
4. **The evaluation wrapper and `03_fly_batch.py --d2 <policy.pt> --d2_k <k>`.** A missing file, k < 1, and d2
   without `--d2` are refused.
5. **Plumbing check:** a zero-output D2 flies exactly like D0, with a difference of 0 in all 35 logged values.
6. **Trained** 5 reps (seeds 0-4) for each of k = 2, 4 and 8, with D1's settings: 1000 iterations, 4096 drones,
   healthy fraction 0.2, D1's `rewards.py` and `TRAIN_CFG`. That was 15 runs, each about 8 minutes on a GTX 1080 Ti.
   *Evidence:* every run's `config.json`, its log, and the training-curves figure.
7. **Chose k on the validation seeds,** with D1's rule. *Evidence:* the validation selection report
   in `drone/data/d2/selection_val/`.
8. **Flew the test seeds once,** for the chosen k's 5 reps. *Evidence:*
   `drone/data/d2/selection_test/results.md`.

### 2. Plan 2: the second gate
9. **Synced the main pipeline's second-gate update:** the four D1 selection files, `README.md` and `sample_run/`.
   *Check:* a recursive directory diff (excluding data, the environment and caches) showed only `03_fly_batch.py` and
   the D2 folder as different.
10. **Applied both gates** (crash rate <= 2% and no-arrival rate <= 2%), and reported "Never reaches B".
    `select_d2.py` now also picks the shipped rep with D1's rule and rebuilds reports from saved flights. The reports
    were rebuilt with nothing flown again. *Result:* k = 4 and rep 1 are unchanged.

### 3. Extra
11. **Shipped policy:** rep 1 of k = 4, the lowest per-rep S among the reps within both gates, on validation
    only. It is at `drone/training/d2_residual_ppo_memory/policy.pt`, with `policy_config.json`.
12. **Reproduced D0 on the test seeds:** it matches the main pipeline's D0 row in every column, so the setups
    are the same.
13. **Documents and data:** I wrote the methodology, a work log, a handoff note and a cluster-training note, made the
    figures and tables, and packaged the training data for the main pipeline.

### 4. Results

**Validation** (100 seeds per policy, mean over 5 reps; S is relative to k = 4):

| k | S | Crash rate | Never reaches B | Time to B | Recovery | Altitude lost | Largest tilt | Motor jitter |
|---|---|---|---|---|---|---|---|---|
| 2 | 1.005 | 0.8% | 0.8% | 11.0 s | 2.06 s | 0.21 m | 10.1° | 0.056 |
| **4** | **1.000** | 1.6% | 0.6% | 11.1 s | 1.93 s | 0.17 m | 10.7° | 0.055 |
| 8 | 1.112 | 1.8% | 0.6% | 10.9 s | 1.81 s | 0.13 m | 10.7° | 0.084 |

- **The choice:** all three k pass both gates, and k = 4 has the lowest S.
- **The trend:** longer memory gives faster recovery and less altitude lost, but busier motors at k = 8.
- **Crash counts** (4, 8 and 9 out of 495) don't separate the three.
- **D1 on the same seeds:** 1.8% crashes, 0.8% no-arrival.

**Test, earlier development test set (50 seeds plus 50 severe seeds)** (100 seeds, flown once):

| | Crash rate | Never reaches B | Time to B | Recovery | Altitude lost | Largest tilt | Motor jitter |
|---|---|---|---|---|---|---|---|
| D0 (re-flown) | 26% | 31% | 14.6 s | 7.5 s | 0.89 m | 7.6° | 0.010 |
| D1 (main pipeline's table) | 8.4% ± 1.4% | 1.0% ± 1.1% | 11.2 s | 2.8 s | 0.27 m | 9.6° | 0.041 |
| **D2 (k = 4)** | **7.2% ± 0.4%** | 1.4% ± 1.4% | 10.9 s | 1.9 s | 0.19 m | 11.0° | 0.056 |

How to read it:
- **Crashes:** 36 out of 500 against about 42 for D1. Slightly fewer, but within noise. D2 is much more consistent
  across reps.
- **Recovery and altitude:** about 30% faster recovery and 30% less altitude lost.
- **The cost:** more tilt and busier motors.

### 5. Open items and how they were closed
1. **Re-run the five checks:** closed on the main pipeline side: D2 was merged into the main pipeline as opt-in flags
   `--d2` and `--d2_k`; the five checks pass in the merged folder.
2. **Check that the shipped policy loads with a newer torch (it was saved with torch 2.14.1, D1 with 2.11):** closed
   on the main pipeline side: the shipped policy loads in both the Isaac environment (torch 2.11) and the CPU
   environment (torch 2.15) with the same output.
3. **Isaac check of the shipped D2:** closed on the main pipeline side: a one-draw Isaac flight of the shipped D2 on
   the 100 final-test seeds gave 3.0% crashes, against 3.0% in MuJoCo.
4. **Merge D2 into the main pipeline:** done. It was merged as opt-in flags `--d2` and `--d2_k`.
5. **A D1 row in D2's report:** done through the main pipeline's own D1 results.
6. **D2 in `sample_run/`:** done; the sample batches include D0-D3.

## Tools
An AI coding assistant.

## How it was tested
All five checks print their pass line.
- **History-policy tests** (`test_history_policy.py`): pass.
- **Training/flight equivalence test** (`test_train_d2.py`): training and flight build identical inputs for k = 1, 2
  and 4.
- **Selection tests:** pass.
- **Plumbing check:** a zero-output D2 flies exactly like D0, with a difference of 0 in all 35 logged values.
- **D1 selection test:** pass.

## Outcome (for reference)
- D2 uses k = 4 with rep 1 as the shipped policy, chosen on validation seeds only.
- Test crash rate is 7.2% ± 0.4% (D1 8.4%, D0 26%); recovery is about 30% faster and altitude lost about 30% lower
  than D1, at the cost of more tilt and busier motors.
- D2 is in the main pipeline behind `--d2` and `--d2_k`, and in the sample batches.

Rules held:
- The test seeds were spent once; `select_d2.py --test` and `--force` were not run again.
- D2 was never retrained, and k, the rep, the rewards and the selection rule were never changed because of test
  results.
- Other builders' work was never edited.
- Data, archives and caches were never committed.
