# D3 on the shared pipeline

## Summary
D3 is a drone flown by a PPO policy with no PID underneath. Before this work it lived in my own folder, with its own copy of the simulator, a different observation and a one-drone trainer, so it could not be compared fairly with D0, D1 and D2. I rebuilt it on the main pipeline: I ported it instead of patching my old code, trained it in the main pipeline's batched simulator at D1's scale, and chose the shipped policy by the same two-gate rule D1 uses, on validation seeds only. I used an AI coding assistant for the reading, the code and the checks, and reviewed what it produced.

## Where we were
- The main pipeline already had a D3 slot: an empty training folder, a registry entry for "PPO (no controller)" in replace mode, and an output folder. Nothing was trained.
- My earlier D3 used a 26-number observation, a one-environment trainer with a small network, a hover-only task with faults off, and its own copies of the shared code. Its best flights lasted about a second.
- The main pipeline's observation has 23 numbers. The main pipeline's batch flying script refused D2 and D3, and its training simulator was written for D1: it always added a bounded correction to a PID and clamped the policy output.
- The main pipeline had gained a second selection gate (a flight that stays up but never reaches B counts against a drone). I used it from the start.

## Prompts and decisions (in order)

### 1. Port, don't patch
Plan: move D3 onto the main pipeline so D0, D1, D2 and D3 are compared on the same simulator, seeds, route and faults. I kept my old D3 untouched as the "before" record and copied the main pipeline into a new folder by hand. I treated the copy as the reference and changed as little of it as possible. Rules I set myself before writing code:
- The fault is never in the observation.
- Every drone flies the same seeds.
- Training seeds start at 1,000,000, so they never meet a validation or test seed. Validation seeds are 1 to 50 plus 50 severe-fault seeds. The earlier development test seeds (50 plus 50 severe) were flown once, for the final model only, never to choose anything.
- The folder runs on its own: nothing imports from, or points to, another folder.

Decision: a new self-contained folder with the main pipeline copied in, and D3's code in the slot that was already reserved. My old copies of the simulator and drone code were dropped.

### 2. Read the main pipeline before touching it
I mapped what the shared code already did and listed where it was shaped for D1: the policy loader clamped output to -1..1, which would have limited D3 to 1 N; the training simulator hard-coded the residual mode and a reward term on correction size; the batch flying script rejected D3; the D1 tuning and selection scripts were D1-specific.

Decision: change the shared code only where D3 could not run without it, keep the default behaviour byte for byte, and list every changed file.

### 3. The observation and the action
Plan: use the main pipeline's own observation builder: 23 numbers (target position and velocity relative to the drone, linear velocity, orientation, accelerometer, gyro, last thrust). My old 26 included body angular velocity, which the main pipeline had dropped. The fault never appears in it.

Decision: policy output -1..1 maps to 0..6 N per motor, so 0 gives 3 N, about a hover. The PID still runs in the flight loop but its output is ignored in replace mode.

### 4. PPO in plain PyTorch, plus two additions
Plan: D1's trainer needs rsl_rl and a GPU, which my laptop lacks. I wrote PPO in plain PyTorch with D1's settings (network, learning rate rule, steps per environment, discount) so training needs neither. Two things I added for D3 only:
- A small last layer, so an untrained policy starts near a hover instead of crashing at once.
- A KL guard (`max_kl`): after each update step the policy change is measured again on the same batch, and if it is too large the step is undone and the learning rate halved.

Problem found: the learning rate follows the policy change but reacts one step late, and as training goes on the action noise shrinks, so one step taken at a high learning rate can replace a flying policy with a crashing one. In two early trainings this happened: crashes in one spiked for about 25 iterations, and the other lost its flying policy for about 140. With a PID underneath (D1) a bad update costs little; D3 has nothing underneath.

Decision: keep the guard. With it, no training collapsed.

### 5. Reward and training episodes
Plan: D3 gets its own reward file. It keeps five of D1's searched weights. Tilting costs more. A cost on changing the motor commands between steps replaces D1's correction-size term, since D3 has no correction. A training flight also ends when the drone is 3 m from its target point.

Decision: first reward setting with D1's tilting weight and a hand-set command-change cost; a second setting with heavier tilt and command-change costs was tried afterward. Both were set by hand, not searched, and I recorded that.

### 6. Wiring it into the main pipeline
Changes to the main pipeline, kept small: a replace mode in the batched simulator and a D3 policy slot in the loader (with tests that replace mode runs the same physics one step at a time); a `--d3` flag in `03_fly_batch.py`; and the run manifest now records each policy file's hash, so a batch states which file flew. D3 flies in the main script beside D0 and D1 with the same columns.

### 7. Five trainings and selection
Plan: five trainings per setting (PPO seeds 0 to 4), 4,096 drones, 1,000 iterations, a fault on 80% of training flights. The shipped D3 comes from D1's rule on the validation seeds only: keep trainings with a crash rate of at most 2% and a never-reaches-B rate of at most 2%, then take the lowest score S.

Decision: the second reward setting was adopted because its mean crash rate over five trainings was not higher and its mean S was lower. That rule was not written down before the results, and the two settings' crash rates cannot be told apart statistically. I recorded this in the write-up. Three of the five passed both gates; seed 2 had the lowest S and is the shipped D3. Over the five trainings, the validation crash rate was 1.8% (+- 1.7).

## Tools
An AI coding assistant.

## How it was tested
- The D3 tests, and the main pipeline's own tests, all pass.
- Flights repeat bit for bit; trainings with the same seed and settings repeat bit for bit.
- D0 and D1 fly byte-identically to the main pipeline in MuJoCo, and the training simulator in its original mode gives identical arrays.
- The training simulator matches MuJoCo's physics step by step.
- Nothing tells a policy about the fault: with and without it, observations and outputs are identical up to the step the fault starts.
- The shipped policy file is checked to be the trained network.

## Outcome (for reference)
- D3 flies in the main pipeline's batch script beside D0 and D1 with identical seeds and columns.
- Five trainings of the second reward setting; shipped D3 is seed 2, chosen on validation seeds only.
- Validation crash rate 1.8% (+- 1.7 over five trainings).
- The development test seeds were left untouched in this step.
