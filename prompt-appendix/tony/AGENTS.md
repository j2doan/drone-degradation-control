# Instructions for coding assistants: D2 and the experiment folders

This is the instruction file my assistant sessions start from. It covers two kinds of work: the small self-contained
experiments from the first checkpoint (`plan0`), and D2, the PID + residual PPO + memory drone (`plan1` to `plan3`).

## The project

A simulated quadrotor flies a random curved path from A to B while one motor suddenly loses 10-50% of its thrust. A
crash is an automatic fail. The controllers are never told about the fault.

| Drone | Controller | Learned part |
|---|---|---|
| D0 | PID | none |
| D1 | PID | residual PPO: a correction of up to +-1 N per motor, from the **current** observation (23 values) |
| **D2 (mine)** | PID | D1 plus memory: the network sees the **last k observations stacked**, oldest first (k x 23 values) |
| D3 | none | PPO from scratch |

The fault is never in the observation, so the network must infer it from how the drone responds; with memory it can see
that response over time. Everything else is D1's: the PID, the +-1 N cap, the simulators, the rewards, the PPO settings,
the seeds and the selection rule. **History is the only difference.**

**Final D2:** k = 4 (92 inputs), 5 trainings per k, shipped policy rep 1 of k = 4. On the validation seeds its crash rate
is 1.6%, against D1's 1.8%.

## How I work with the assistant

- **Ask clarifying questions first** on a new experiment (scope, conditions, dates) and discuss the design before any
  code is written; the options and the answers are what the design rests on.
- **Ask before** installing packages, starting long training or evaluation runs, or pushing anything.
- **Report only what was observed.** Every number in a notebook, README or plan comes from an executed output or a saved
  file. Re-check the text after re-running, and say so when a result is weaker than hoped or can't be recreated.
- **Explain simply.** Concepts (what "true state" means, how the drone reads a camera, what a parameter count is) get a
  short walkthrough, and often a section in the notebook.
- The assistant may propose; I decide, and I can explain every choice.

## Environment

- A local CPU environment inside the working folder (MuJoCo, torch, rsl-rl 5.5.1, tensordict); no GPU is needed except
  for training. Training the 15 D2 runs used a shared GPU cluster (torch 2.14.1 + CUDA 12.6); D1 used torch 2.11.
  Policies are saved as TorchScript, so flying them needs only torch.
- The first-checkpoint experiments ran on Python 3.13 on a laptop CPU with MuJoCo, numpy, pandas, matplotlib, Jupyter, and
  (for the 1D PPO) Gymnasium and Stable-Baselines3. Each experiment bundles the drone model it needs.

## What lives where (D2)

| Path | What it is |
|---|---|
| `training/d2_residual_ppo_memory/history_policy.py` | `HistoryPolicy(inner, k)`: the memory used in flight. An (N, k, 23) buffer, rolled every step and filled with the first observation on `reset()` |
| `training/d2_residual_ppo_memory/train_d2.py` | the trainer: D1's trainer plus an adapter that stacks the same way during training |
| `training/d2_residual_ppo_memory/select_d2.py` | evaluation: chooses k on the validation seeds with D1's two-gate rule, picks the shipped training, flies the test seeds once, rebuilds reports from saved flights |
| `training/d2_residual_ppo_memory/plumbing_check.py` | a zero-output D2 must fly exactly like D0 (difference 0 in all 35 logged values) |
| `training/d2_residual_ppo_memory/policy.pt`, `policy_config.json` | the shipped policy and its settings |
| `test_history_policy.py`, `test_train_d2.py`, `test_select_d2.py` | the tests; `test_train_d2.py` checks that training and flight build identical inputs at every step |
| `03_fly_batch.py` | the only shared file D2 changes: the `--d2 <policy.pt>` and `--d2_k <k>` flags |

## Checks

Each file prints a pass line. Run them from the drone folder with the local CPU environment's Python:

| Command | Pass line |
|---|---|
| `python training/d2_residual_ppo_memory/test_history_policy.py` | `ALL HISTORY POLICY TESTS PASSED` |
| `python training/d2_residual_ppo_memory/test_train_d2.py` | `ALL TRAIN D2 TESTS PASSED` |
| `python training/d2_residual_ppo_memory/test_select_d2.py` | `ALL SELECT D2 TESTS PASSED` |
| `python training/d2_residual_ppo_memory/plumbing_check.py --seeds 0 1 2` | `PLUMBING CHECK PASSED: zero-output D2 flies identically to D0` |
| `python training/d1_residual_ppo/test_selection.py` | `[PASS] test_selection` |

To fly the shipped D2 next to D0 and D1 in MuJoCo:

```bash
python 03_fly_batch.py --sim mujoco --name d2_demo --seeds 1 2 3 --headless --drones d0 d1 d2 --d2 training/d2_residual_ppo_memory/policy.pt --d2_k 4
```

`--d2_k` must equal the k the policy was trained with (4); the policy refuses any other input width.

## Working rules

- **Never put the fault, or anything derived from it, in the observation.** Only an explicit oracle baseline may be told
  the fault. D2 sees only the 23 values from `make_observation`, stacked.
- **k and the fill rule must be identical in training and in flight:** the same k, oldest first, and a history filled
  with the first observation after every reset. A mismatch breaks the policy without any error.
- **The test seeds are used once.** Never run the test mode again, and never use test results to change k, the rep, the
  rewards or the rule.
- **A fair comparison with D1:** the same rewards, training settings, seeds and selection rule. Change one thing at a
  time. Fly every condition on the same routes, faults and noise draws, so differences come from the thing being tested.
- **Self-contained folders.** Code imports only from its own folder and finds it with `Path(__file__).resolve().parent`
  (or `parents[2]` for the drone folder); never a hard-coded path. Check by copying the folder elsewhere, running it from
  scratch and comparing the data.
- **Resumable runs.** A finished flight or training is skipped, a half-written one is redone, and every run records its
  settings, code fingerprint and library versions in a manifest.
- **Data stays out of git** (the data folder is git-ignored); notebooks keep their executed outputs.
- **Where to change things:** D2's own code lives in `training/d2_residual_ppo_memory/`. Other builders' folders are
  read-only.
- **Code style:** comments describe the code as it is, with no history, people or to-dos; ruff, 88 columns; every test
  file runs with `python <file>` and prints a pass line.
- **Commits:** don't commit data, archives or `__pycache__`; add no AI co-author or "Generated with" lines to commit
  messages or pull requests.

## AI use

I used an AI coding assistant for most of the coding, under the rules above. I can explain what each file does, how the
drone folder is organized, how an experiment runs and why it was designed that way, and I reviewed and approved every
method before it ran.
