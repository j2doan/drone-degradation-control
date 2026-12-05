# The first D3: hover studies

## Summary
I built a first, standalone version of D3: a drone flown by PPO alone, with no PID
underneath, whose network outputs the four motor thrusts directly. It used Stable-Baselines3, a 26-value observation,
and one MuJoCo environment. I ran a series of small, controlled studies, each changing one thing, to get a healthy
hover. None did, and I rebuilt D3 on the main pipeline.

## Where we were
- D0 (PID baseline) and D1 already ran on the main pipeline. D3 replaced the PID with the
  policy itself: normalized actions mapped once to 0 to 6 N per motor, then the same chain of command cap, motor lag,
  output-side fault and physics.
- I wanted healthy hover first, with faults left out until the drone could hold a point without them.
- Rules I set for myself: no PID help, no demonstrations, fault truth kept out of the observation, paired training
  seeds, and every failed flight and checkpoint kept.
- Success meant surviving all 10 seconds and tracking the target within 0.25 m RMSE after the first second.

## Prompts and decisions (in order)

### 1. Lower initial exploration
I first suspected the policy saturated the motors (74.5% of commands near a limit). I trained six fresh policies, three
paired seeds with initial log standard deviation 0 versus -2, each for about 100k steps, and flew 20 development
flights per policy. Full 10-second survival was 1/60 versus 0/60, and hover 0/60 for both. Lower noise cut near-limit
commands from 74.5% to 13.3% but did not give hover. Nearly all flights crashed by tilting past 60 degrees.
Decision: keep log standard deviation -2 and test an attitude term in the reward.

### 2. Tilt penalty in the reward
I added a bounded penalty on leaning, weight 4 chosen before seeing results, against weight 0. Both arms survived 0/60
and hovered 0/60 (tilt-related crashes 53/60 versus 55/60). Decision: stop adding reward terms, and audit the
training setup and measure a learning curve instead.

### 3. Training audit and a ten-times-longer budget
The audit found no thrust-scaling, motor-sign, termination, or training/replay mismatch. As physical controls, a PID
(never used for training) hovered 3/3, while constant gravity-balancing thrust crashed 3/3 after 1.07 to 1.38 s: the
motors start uneven and below gravity balance, so the policy must actively balance. I then trained three policies to
about 1 million steps, evaluating saved snapshots offline. Hover stayed 0/60 at 100k, 300k and 1m steps; mean flight
time was 0.83, 1.44 and 1.14 s. More training alone did not help.

### 4. Update behavior and clipping
I audited the optimizer on 18 paired cases (2,304 collected steps, no new training) and ran a pilot with a KL guard.
I then ran a pilot with a tanh-bounded mean. Clipping of sampled actions fell by about 75%, yet hover was 0/60 in both
arms. Lower clipping was not sufficient.

### 5. Feedback and trim audits of the saved policies
Without training or flying, I queried the six saved policies at fixed states. Feedback signs were inconsistent on
some axes. At exact balanced hover, none of the six had a fixed point: five over-commanded total thrust by 3.37 to
7.91 N (gravity needs 12.1644 N) and all six commanded a constant body torque of 0.11 to 0.53 N.m. Marginal
statistics did not show whether this was caused by short rollouts. Decision: test rollout length.

### 6. Longer rollouts
I compared 128 versus 2,048 steps per rollout, six fresh policies, matched budgets of 24,576, 49,152 and 98,304
steps. Mean flight time rose from 0.928 to 2.352 s in all three pairs, but hover stayed 0/60 per arm. The same trim
audit on these policies cut the thrust bias from 5.72 to 2.27 N, but one policy still reinforced roll. I did not call
this reliable flight. Re-testing the tilt weight (0 versus 4) with long rollouts again gave 0/60 per arm (mean
durations 2.607 and 2.545 s), so I did not keep weight 4.

### 7. A longer curve with long rollouts
Three policies to 983,040 steps. Mean flight time was 2.837, 1.939 and 4.798 s at 98k, 295k and 983k steps. At 983k,
one policy survived 20/20 flights upright (peak tilt 2.2 degrees) yet held a 0.748 m offset, so hover was 0/20; the
other two crashed. Hover was 0/60 at every budget.

### 8. Diagnostics on the three long-trained policies
I froze the policies and measured their response to target steps of 0.25 m. The survivor followed incremental changes
but kept about 0.9 m absolute error (hover 0/140); the other two failed all 140. I then centered the action mapping
(a fixed shift from a clean canonical input, never fitted to flights): error fell from 0.94 to 0.60 m but did not meet
my criterion, and hover stayed 0/20. Balanced startup with a clean sensor gave a late error of about 2.6e-6 m, while
the native noisy startup gave 0.598 m. Small tilt-recovery tests passed for the survivor (80/80) and failed for the
others (0/80). Separating sensor noise showed accelerometer white noise drove the offset, and an offline path audit
traced a noise-induced bias partly to the lagged motors (79.9% lower with symmetric lag). I recorded these as
conditional effects, not a fix. Decision: healthy hover was still unsolved, and faults stayed out.

## Tools
An AI coding assistant.

## How it was tested
- Each study was predeclared: seeds, budgets, and pass criterion written down before running.
- Policies were paired by training seed, and the arms were checked for equal initial weights, settings, source and
  contracts, so only the studied factor differed. Budgets were matched to whole rollouts.
- Evaluation used the same 20 development flights per policy, deterministic actions, and frozen observation
  statistics, so the 60 flights in an arm are nested, not 60 independent trainings. Crashes stayed in the denominator.
- Snapshots were saved after optimizer updates and evaluated offline; a reproduction check matched an earlier
  baseline exactly.
- Source snapshots, hashes and manifests were stored; a full test runner (hundreds of tests, with one optional skip)
  ran after code changes. Development seeds were treated as inspected, never as final test seeds.

## Outcome (for reference)
Healthy hover was not reached: 0 of 60 flights in every training setup, apart from one policy that stayed upright but
off target. The studies narrowed many causes (exploration, reward, budget, clipping, rollout length, trim, sensor
noise, motor lag) without a fix. Training used 64 steps from one flight per update, 983,040 steps at most. I then rebuilt D3 on the main pipeline with a batched simulator, much larger updates (24,576 steps per update
from thousands of simultaneous flights), D1's algorithm settings, and training on full curved routes with faults. The
rebuild made fewer updates (about 16,000 versus 28,499). It differs from this version in several ways at once, so it
does not prove why this one failed.
