# Drone Degradation Control Adaptation through Proximal Policy Optimization

When one motor of a quadrotor suddenly loses part of its thrust in flight, can a learned
controller keep it flying safely from A to B? This folder simulates the ARL Robot 1
quadrotor (Isaac Sim, or MuJoCo on any CPU), flies it along random curved paths, knocks
out part of one motor's thrust mid-flight, and logs, scores and plots every flight. A
crash is an automatic fail.

## The drones

| Drone | Controller | Learned part | Status |
|---|---|---|---|
| **D0** (baseline) | PID | none | done |
| **D1** | PID | residual PPO: adds a bounded correction to the PID's motor commands | **trained and selected** (`training/d1_residual_ppo/policy.pt`) |
| **D2** | PID | residual PPO with a memory of the last 4 observations | **trained and selected** (`training/d2_residual_ppo_memory/policy.pt`) |
| **D3** | none | PPO from scratch: outputs the 4 motor thrusts | **trained and selected** (`training/d3_ppo_no_controller/policy.pt`) |

All four drones are done. D2 and D3 fly only when given their policy (`--d2`, `--d3`);
one command flies all four, see [Fly](#demo).

| What the drone reads | D0 (PID) | D1 (PID + residual PPO) | D2 (PID + residual PPO + memory) | D3 (PPO, no controller) |
|---|---|---|---|---|
| Target position and velocity relative to the drone | yes | yes | yes | yes |
| Orientation | yes | yes | yes | yes |
| Spin rate | noisy gyro | noisy gyro | noisy gyro | noisy gyro |
| Velocity | no | yes | yes | yes |
| Acceleration | no | noisy accelerometer | noisy accelerometer | noisy accelerometer |
| Previous motor commands | no | yes | yes | yes |
| Last 4 observations stacked (92 inputs instead of 23) | no | no | yes | no |
| The fault itself | never | never | never | never |

D1 and D2 output a correction in [-1, 1] per motor, scaled and added to the PID's
thrusts; D2 reads the stacked observations instead of only the current one. D3 has no
PID: it reads the same 23 inputs as D1, and its output in [-1, 1] is mapped directly to
the four motor thrusts (0-6 N).

Every **seed** defines one flight: a random curved path, a random fault (seed 0 is
always healthy) and the sensor noise. All drones fly identical flights for the same
seed.

## Results

**Validation set** (100 flights, MuJoCo, not the final test set: seeds 1-50 plus 50
severe seeds with 40-49% thrust loss, the first of them seed 55). D1 (selected model),
D2 (k = 4) and D3 are the mean of 5 trainings; D0 is one run.

| | Crash rate (survivable faults) | Never reaches B |
|---|---|---|
| D0 (PID) | 27.3% | 33.3% |
| D1 | 1.8% | 0.8% |
| D2 (k = 4) | 1.6% | 0.6% |
| D3 | 1.8% | 0.0% |

**Final test** (seeds 1000-1049 plus 50 severe seeds with 40-49% thrust loss, 100
flights, MuJoCo, flown once after every policy was frozen; the seeds were used for no
training, validation or selection). D1 (selected model, 5 trainings), D2 (k = 4, 5
trainings) and D3 (5 trainings of one setting) are means over their trainings (± one
standard deviation); D0 is one run.

| | Crash rate (survivable faults) | Never reaches B | Time to reach B | Recovery time | Altitude lost | Largest tilt | Motor jitter |
|---|---|---|---|---|---|---|---|
| D0 (PID) | 31.0% | 28.0% | 14.2 s | 7.2 s | 0.78 m | 7.5° | 0.010 |
| **D1** | **5.6% ± 1.0%** | **0.8% ± 0.7%** | **11.4 s** | **2.5 s** | **0.25 m** | 9.6° | 0.040 |
| D2 (k = 4) | 5.2% ± 1.6% | 1.0% ± 0.6% | 11.2 s | 1.8 s | 0.16 m | 10.7° | 0.057 |
| D3 | 3.6% ± 1.2% | 0.0% | 10.9 s | 0.9 s | 0.13 m | 15.1° | 0.040 |

- D1 crashes about a fifth as often as D0, reaches B sooner and recovers in a third of
  the time, at the cost of a little more tilt and busier motor commands.
- D1 and D2 are indistinguishable on crash rate (5.6% against 5.2%); D2 recovers faster
  and loses less height.
- D3, with no PID underneath, has the lowest crash rate (3.6%: about 2 points below D1,
  roughly twice the spread across trainings, and about 1.5 points below D2, within the
  spread), never misses B, and recovers fastest, but it tilts the most.
- These gaps rest on one set of 100 seeds shared by all drones; it is suggestive, not a
  significance test.

"Never reaches B" counts the survivable faults where the drone flies on without crashing
but never comes within 0.10 m of B. Times are medians over the faulted flights that did
not crash; altitude lost is the mean deepest drop below the target height after the
fault.

The validation seeds were used for every choice (D1's reward, D2's k, which D3 training
ships), so the final test is the set to compare on.

**Isaac cross-check.** The same 100 seeds were also flown once in Isaac Sim, one
training per drone (the shipped model; D0 is one run). Isaac is not bit-reproducible, so
each row is one draw, and with one training there is no spread to report. Each
cell reads MuJoCo / Isaac for the same shipped run.

| Drone | Shipped model | Crash rate | Never reaches B | Recovery time |
|---|---|---|---|---|
| D0 (PID) | - | 31.0% / 31.0% | 28.0% / 28.0% | 7.2 s / 5.1 s |
| D1 | model 022, rep 1 | 4.0% / 3.0% | 0.0% / 1.0% | 2.2 s / 2.2 s |
| D2 (k = 4) | k = 4, rep 1 | 3.0% / 3.0% | 1.0% / 1.0% | 1.5 s / 1.6 s |
| D3 | seed 2 | 3.0% / 3.0% | 0.0% / 0.0% | 0.7 s / 0.5 s |

The two simulators differ by at most 1 flight in 100 on crash rate and on never
reaches B, and by at most 2.1 s on recovery time (D0: 7.2 s in MuJoCo, 5.1 s in Isaac).

Every column is defined as in the MuJoCo table; all the metrics, next to the same
shipped run in MuJoCo, are in `data/final_test_isaac_results.md`.

**Sample run** (`sample_run/`, seeds 1-10, all four drones, both simulators):

| Seed | Fault | Survivable | D0, Isaac | D1, Isaac | D2, Isaac | D3, Isaac | D0, MuJoCo | D1, MuJoCo | D2, MuJoCo | D3, MuJoCo |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | motor 1 loses 48% at 4.2 s | yes | **crash** at 6.01 s | survives, ends 0.86 m short of B | survives, ends 0.49 m short of B | recovers in 6.0 s, ends 0.26 m short of B | **crash** at 5.96 s | survives, ends 0.46 m short of B | survives, ends 0.72 m short of B | recovers in 7.0 s, ends 0.68 m short of B |
| 2 | motor 3 loses 22% at 7.7 s | yes | recovers in 4.1 s, 0.017 m off | no drop, 0.008 m off | no drop, 0.020 m off | no drop, 0.014 m off | recovers in 4.2 s, 0.021 m off | no drop, 0.008 m off | no drop, 0.022 m off | no drop, 0.015 m off |
| 3 | motor 3 loses 19% at 12.0 s | yes | recovers in 4.3 s, 0.020 m off | recovers in 4.3 s, 0.015 m off | no drop, 0.034 m off | no drop, 0.014 m off | recovers in 4.3 s, 0.021 m off | recovers in 4.3 s, 0.024 m off | no drop, 0.034 m off | no drop, 0.014 m off |
| 4 | motor 2 loses 30% at 11.2 s | yes | drops 0.74 m, recovers in 6.8 s, 0.009 m off | no drop, 0.014 m off | no drop, 0.025 m off | no drop, 0.017 m off | drops 0.76 m, recovers in 6.8 s, 0.010 m off | no drop, 0.021 m off | no drop, 0.022 m off | recovers in 2.4 s, 0.032 m off |
| 5 | motor 2 loses 42% at 4.7 s | yes | **crash** at 6.24 s | recovers in 1.8 s, 0.010 m off | recovers in 1.6 s, 0.019 m off | recovers in 0.9 s, 0.027 m off | **crash** at 6.28 s | recovers in 1.9 s, 0.009 m off | recovers in 1.6 s, 0.019 m off | recovers in 0.6 s, 0.026 m off |
| 6 | motor 1 loses 24% at 6.8 s | yes | recovers in 4.6 s, 0.056 m off | recovers in 2.9 s, 0.021 m off | no drop, 0.012 m off | no drop, 0.022 m off | recovers in 4.6 s, 0.057 m off | recovers in 2.6 s, 0.017 m off | no drop, 0.014 m off | no drop, 0.022 m off |
| 7 | motor 3 loses 46% at 7.2 s | yes | **crash** at 8.29 s | recovers in 3.6 s, 0.020 m off | recovers in 3.4 s, 0.022 m off | recovers in 1.5 s, 0.034 m off | **crash** at 8.32 s | recovers in 3.6 s, 0.019 m off | recovers in 3.6 s, 0.021 m off | recovers in 1.4 s, 0.034 m off |
| 8 | motor 2 loses 49% at 5.7 s | **no** | **crash** at 7.57 s | **crash** at 9.80 s | **crash** at 8.82 s | **crash** at 8.63 s | **crash** at 7.59 s | **crash** at 8.96 s | **crash** at 8.25 s | **crash** at 8.40 s |
| 9 | motor 1 loses 21% at 6.9 s | yes | recovers in 4.2 s, 0.012 m off | no drop, 0.011 m off | no drop, 0.017 m off | no drop, 0.013 m off | recovers in 4.2 s, 0.012 m off | no drop, 0.013 m off | no drop, 0.018 m off | no drop, 0.013 m off |
| 10 | motor 3 loses 18% at 8.3 s | yes | recovers in 4.2 s, 0.016 m off | recovers in 0.2 s, 0.009 m off | no drop, 0.027 m off | no drop, 0.012 m off | recovers in 4.2 s, 0.015 m off | recovers in 0.2 s, 0.008 m off | no drop, 0.025 m off | no drop, 0.012 m off |

"Recovers in" is the time from the fault until the height is back near the target ("no
drop": it never left it); "off" is the final distance to B. D0 crashes on 3 of the 9
survivable faults (seeds 1, 5, 7) in both simulators; D1, D2 and D3 crash only on seed
8, which is beyond what a drone can physically survive. Seed 1 (48% loss) is the hardest
survivable case: every learned drone stays in the air, but how close it ends to B
differs between the simulators and between drones. In MuJoCo D1 ends 0.46 m, D2 0.72 m
and D3 0.68 m from B (D1 and D2 never come within 0.10 m of it); in Isaac D1 ends 0.86
m, D2 0.49 m and D3 0.26 m from B.

The Isaac numbers are one launch of a GPU simulator that is not bit-reproducible
(`manifest.json` records `"deterministic": false`). Across launches the ordinary seeds
repeat to within about 3 mm of final distance, 0.5 s of timing and 0.3 m of path length
(peak tilt can vary by a few degrees); the borderline seed 1 and the unsurvivable seed 8
can differ more. MuJoCo repeats exactly.

`sample_run/` is regenerated with the command below, run with `--name sample_isaac` and
again with `--sim mujoco --name sample_mujoco`; then copy the output folders
`data/sample_isaac` and `data/sample_mujoco` into `sample_run/isaac` and
`sample_run/mujoco`:
```bash
./run.sh 03_fly_batch.py --name sample_isaac --seeds 1 2 3 4 5 6 7 8 9 10 --headless --drones d0 d1 d2 d3 \
    --d2 training/d2_residual_ppo_memory/policy.pt --d2_k 4 --d3 training/d3_ppo_no_controller/policy.pt
```
The MuJoCo batch is the same command with `--sim mujoco`.

## Quick start

**Requirements:** Isaac Lab (`develop` branch, verified at commit `49139e1`, Windows 11,
NVIDIA GPU; WSL does not work for Isaac Sim), which already brings numpy, pandas,
matplotlib, torch and rsl_rl. **No NVIDIA GPU?** Every flight script also runs in MuJoCo
on the CPU:
```bash
python -m venv .venv-mujoco
.venv-mujoco/Scripts/python -m pip install -r requirements-mujoco.txt   # Linux/macOS: .venv-mujoco/bin/python
```

**Setup:** open `run.sh` (Git Bash / Linux) or `run.ps1` (PowerShell) and set the Isaac
Lab folder at the top (marked `EDIT THIS`), or set an `ISAACLAB_DIR` environment
variable. Nothing else is machine-specific.

## Demo

**Fly** (from this folder; `.\run.ps1` in PowerShell or `./run.sh` in Bash):

A batch without a window, for development and data collection:
```bash
# D0 and D1 on seed 0 (healthy) + seeds 1-5 (random faults), saved to data/batch/seed<k>/
./run.sh 03_fly_batch.py --name batch --runs 5 --headless

# the same in MuJoCo, no GPU needed (~30 s)
./run.sh 03_fly_batch.py --sim mujoco --name batch_mj --runs 5 --headless
```

Example flight commands in the viewer, for a demonstration:
```bash
# D1 on seed 5 (motor 2 loses 42% at 4.7 s), saved to data/demo/seed5/d1/
./run.sh 03_fly_batch.py --name demo --seeds 5 --drones d1

# watch one flight in the viewer (default D0), nothing saved
./run.sh 02_fly_one.py --seed 5

# D0 vs D1 on seed 7 (motor 3 loses 46% at 7.2 s), saved to data/demo_7/seed7/
./run.sh 03_fly_batch.py --name demo_7 --seeds 7 --drones d0 d1
```

**D0 vs D1 vs D2 vs D3 in one command.** A plain batch flies D0 and D1; add `--d2` /
`--d3` (with the policy file) to fly D2 / D3 as well. With both, the same batch flies
all four drones on every seed (the shipped policies, MuJoCo, 10 faulted seeds plus the
healthy seed 0; drop `--sim mujoco` for Isaac):
```bash
./run.sh 03_fly_batch.py --name demo_10 --sim mujoco --runs 10 --headless \
    --d2 training/d2_residual_ppo_memory/policy.pt --d2_k 4 --d3 training/d3_ppo_no_controller/policy.pt
```
The flights are saved to `data/demo_10/seed<k>/d0/` ... `d3/` (one folder per seed and
drone); open the four `flight.png` of one seed to compare the drones, or `summary.csv`
for every seed at once.

Each flight that `03_fly_batch.py` runs saves `flight.csv`, `flight.png` and
`flight.json`; the run folder also gets `summary.csv` and `manifest.json`
(`--summary_only` skips the per-flight files). A run name that already exists is refused
unless `--overwrite` is given. The manifest's `policies` block names each policy file
that was given (path relative to this folder, and its sha256).

| Step | Command (after `./run.sh`) | What it does |
|---|---|---|
| 1 | `01_inspect_drone.py --headless` | Prints the drone: thrusters, mass, inertia, motor model |
| 2 | `02_fly_one.py --seed N` | Flies one seed with D0 and prints its progress; saves nothing |
| 3 | `03_fly_batch.py --name run1 --runs N` | Flies a batch (D0 and D1; add D2 and D3 with `--d2` / `--d3`, together or alone) and saves it to `data/run1/` |
| 4 | `training/d1_residual_ppo/train_d1.py --name <name>` | Trains a D1 (see [How D1 was made](#how-d1-was-made)) |
| 5 | `training/d2_residual_ppo_memory/train_d2.py --name <name> --k 4` | Trains a D2 (see [How D2 was made](#how-d2-was-made)) |
| 6 | `training/d3_ppo_no_controller/train_d3.py --name <name>` | Trains a D3 (see [How D3 was made](#how-d3-was-made)); the MuJoCo venv is enough |

<details><summary>All flight options (<code>--help</code> on any script lists them too)</summary>

| Flag | Meaning | Default |
|---|---|---|
| **03 only** | | |
| `--name run1` | Run name; output goes to `data/<name>/` | required |
| `--runs N` | Faulted seeds 1..N besides the healthy seed 0 | 5 |
| `--seeds 3 7` | Fly exactly these seeds instead | - |
| `--drones d0 d1` | Fly only these drones (`d0`..`d3`; naming d2 or d3 needs its policy) | d0, d1 and any given d2, d3 |
| `--d1 policy.pt` | Fly another trained D1 instead of the shipped one | `training/d1_residual_ppo/policy.pt` |
| `--d2 policy.pt` | Also fly D2 with this policy (flies only when given) | - |
| `--d2_k 4` | Observations the D2 policy was trained to see (its `--k`) | 4 |
| `--d3 policy.pt` | Also fly D3 with this policy (flies only when given) | - |
| `--summary_only` | Write only `summary.csv` and `manifest.json`, no per-flight files | off |
| `--overwrite` | Replace an existing `data/<name>/` | off |
| **02 only** | | |
| `--seed N` | The seed to fly | 0 |
| **Both** | | |
| `--sim isaac\|mujoco` | Simulator | `isaac` |
| `--fault random\|fixed\|none` | `random`: motor, loss and start time drawn from the seed; `fixed`: set by the next three flags; `none`: all flights healthy | `random` |
| `--fault_motor 0-3` | Which motor fails (`fixed` only) | 0 |
| `--fault_loss 0.4` | Fraction of thrust lost (`fixed` only) | 0.25 |
| `--fault_onset 5` | Fault start time in seconds (`fixed` only) | 4.0 |
| `--controller pid\|lee` | Our PID, or Isaac Lab's Lee controller (Isaac only) | `pid` |
| `--max_thrust 6` | Per-motor command cap, newtons | 6 |
| `--speed 0.5` | Speed of the target point along the path, m/s | 0.5 |
| `--hold 3` | Seconds to hover at B after arriving | 3 |
| `--max_steps N` | Stop after N physics steps of 0.01 s (`-1` = no limit) | -1 |
| `--headless` | No viewer window (faster) | window opens |
</details>

**The flights:**
- **Paths** (`paths/curve.py`): A, B and 1-3 waypoints in a 6 x 6 m area at heights
  1.0-2.5 m, joined by a smooth curve 3-8 m long. A target point moves along it at
  `--speed` and stops at B, where the drone hovers.
- **Faults** (`faults/thrust_loss.py`): one motor loses 10-50% of its thrust, starting
  at a random time between 3 s after the flight starts (once the drone has settled) and
  1 s before the target reaches B. Every faulted flight lasts at least 10 s after the
  fault. The flight also records whether the damaged drone could still hover at all
  (**survivable**); with the 6 N cap that holds up to about 49% loss. A crash on an
  unsurvivable fault is physics, not the controller.

## Reading the results

Output of `03_fly_batch.py --name run1`:
```
data/run1/
  manifest.json      how the batch was made: simulator, versions, GPU, PID gains, settings, command, code hashes
  summary.csv        one row per seed x drone: route, fault, survivable or not, every metric
  seed1/d0/          one folder per seed and drone
    flight.png       the flight over time (see below)
    flight.csv       one row per 0.01 s step: true state, setpoint, motor thrust asked and delivered, fault, noisy IMU
    flight.json      path, fault, survivability check, metrics
  seed1/d1/ ...
```
Start with `summary.csv`, then look at the `flight.png` of any seed that interests you.

**Metrics** (`analysis/metrics.py`):

| Column | Meaning |
|---|---|
| `crashed`, `crash_t` | Height below 0.30 m after the first 0.5 s, or tilt above 60° |
| `fault_feasible` | The fault was survivable: the damaged drone could still hover level |
| `final_dist_to_B` | Where the drone ended up (blank for a crash) |
| `time_to_arrive` | First time within 0.10 m of B |
| `recovery_time` | From the fault until the height is back within 0.05 m of the target for 0.5 s |
| `max_alt_loss_after_fault` | Deepest drop below the target height after the fault |
| `max_deviation`, `mean_deviation`, `max_sideways_drift`, `path_length` | How closely the drone followed the path |
| `max_tilt_deg` | Largest tilt of the flight |
| `smoothness` | Mean step-to-step change of the motor commands (lower = smoother) |
| `duration_s` | Length of the flight |

**The figure** (`flight.png`):
- **Distance to B**: did the drone get there, and when? The light band is "arrived"
  (within 0.10 m).
- **Altitude** against the target altitude (gray dashed). The shaded band at the bottom
  is the crash zone.
- **Motor thrust**: the faulty motor in orange, *asked by the controller* (dashed)
  against *actually delivered* (solid); the other motors in gray. The gap between the
  two orange lines is the fault.
- Red dashed vertical line: the fault starts. Red solid vertical line: crash; every line
  stops there.

**Example: the same fault, D0 against D1** (seed 5, Isaac: motor 2 loses 42% at 4.7 s).
Both controllers immediately ask the damaged motor for far more thrust (orange dashed),
but it can deliver only about 3 N (orange solid). D0 keeps sinking and hits the crash
zone at 6.2 s. With its learned correction on all four motors, D1 loses only 0.11 m of
height, reaches B at 7.2 s and settles 0.01 m from it.

| D0 (PID): crash | D1 (PID + residual PPO): recovery |
|---|---|
| ![Seed 5, D0](drone/sample_run/isaac/seed5/d0/flight.png) | ![Seed 5, D1](drone/sample_run/isaac/seed5/d1/flight.png) |

**Example: a milder fault** (seed 4, Isaac: motor 2 loses 30% at 11.2 s, just before B).
Both survive, but D0 sinks 0.74 m and needs 6.8 s to climb back, while D1 barely leaves
the target height.

| D0 (PID) | D1 (PID + residual PPO) |
|---|---|
| ![Seed 4, D0](drone/sample_run/isaac/seed4/d0/flight.png) | ![Seed 4, D1](drone/sample_run/isaac/seed4/d1/flight.png) |

## How D1 was made

D1 adds a small learned correction to the PID's four motor commands. It was trained with
PPO (rsl_rl) in `training/shared/batched_sim.py`, which flies 4096 drones at once in
plain PyTorch with the same PID, paths, faults, motor model and noise (about 5 minutes
per training on one laptop GPU). Training flights use seeds from 1,000,000 up, so they
never overlap the flights above.

The reward (`training/d1_residual_ppo/rewards.py`) gives points per 0.01 s step for
staying in the air and takes points for distance from the target, tilt, spin, correction
size, being late to B, and crashing. Its 7 weights were chosen by a fixed procedure
rather than by hand:

| Step | What happens | Tool |
|---|---|---|
| 1. Seed sets | Validation: seeds 1-50 plus 50 severe seeds (40-49% loss, `severe_seeds(51)`). Held-out: a separate set used only during selection. Final test: seeds 1000-1049 plus 50 severe seeds (`severe_seeds(1050)`). Training: random seeds from 1,000,000 up to 2,147,483,646 (`TRAIN_SEED_BASE`, always above the evaluation seeds). | `hard_seeds.py` |
| 2. Search | 32 candidate weight sets, chosen by Optuna's multi-objective TPE on a log scale. Each is trained twice (two PPO random seeds, "reps") and flown on the 100 validation flights. Two objectives: crash rate, and a score S averaging time to reach B, recovery time, largest tilt and motor jitter relative to the starting reward (S = 1) | `tune_d1.py` |
| 3. Confirmation | The 4 candidates on the Pareto front are trained 3 more times (5 reps each) | `tune_d1.py --confirm` |
| 4. Selection | Two gates: crash rate ≤ 2%, and never reaching B ≤ 2%. Then take the lowest S. Doubling any one part of S did not change the pick | `select_d1.py`, `selection_weights.py` |
| 5. Test | The chosen weights' 5 reps and D0 fly the final test once (the table at the top) | `03_fly_batch.py` |

| Candidate | Validation crash rate | Validation never reaches B | S |
|---|---|---|---|
| Starting reward | 4.0% | 0.5% | 1.00 |
| **Selected (trial 22)** | **1.8%** | **0.8%** | **0.94** |

The pick is the same with and without the gate on reaching B.

The shipped `policy.pt` is the selected weights' best rep; `policy_config.json` records
its reward and settings.

```bash
# train a D1 with the weights in rewards.py (outputs data/d1/<name>/policy.pt)
./run.sh training/d1_residual_ppo/train_d1.py --name my_run --iterations 1000
# fly it instead of the shipped one
./run.sh 03_fly_batch.py --name my_eval --runs 10 --headless --d1 data/d1/my_run/policy.pt
# the selection procedure (MuJoCo venv for the search; training runs through run.sh)
.venv-mujoco/Scripts/python training/d1_residual_ppo/tune_d1.py --stop_at 07:00
.venv-mujoco/Scripts/python training/d1_residual_ppo/tune_d1.py --confirm
.venv-mujoco/Scripts/python training/d1_residual_ppo/select_d1.py --test   # extra flights on the held-out seeds used during selection
```

The **final test** flies each policy once, summary only, on the 100 final seeds (run
from this folder; the list is seeds 1000-1049 plus `severe_seeds(1050)`):
```bash
SEEDS=$(.venv-mujoco/Scripts/python -c "from training.d1_residual_ppo.hard_seeds import severe_seeds; print(*range(1000, 1050), *severe_seeds(1050))")
# D0, then D1 model022_rep0 (same form for reps 1-4, D2 and D3); output data/<drone>/final_test/<run>/summary.csv
.venv-mujoco/Scripts/python 03_fly_batch.py --sim mujoco --headless --summary_only --drones d0 \
    --name d0/final_test/d0 --seeds $SEEDS
.venv-mujoco/Scripts/python 03_fly_batch.py --sim mujoco --headless --summary_only --drones d1 \
    --d1 data/d1/selection_train/model022_rep0/policy.pt --name d1/final_test/model022_rep0 --seeds $SEEDS
# the Isaac cross-check: the shipped model, without --sim mujoco, through ./run.sh;
# output data/<drone>/final_test_isaac/<run>/summary.csv
./run.sh 03_fly_batch.py --headless --summary_only --drones d1 \
    --d1 data/d1/selection_train/model022_rep1/policy.pt \
    --name d1/final_test_isaac/model022_rep1 --seeds $SEEDS
```

<details><summary>train_d1.py options</summary>

| Flag | Meaning | Default |
|---|---|---|
| `--name` | Output goes to `data/d1/<name>/` | required |
| `--iterations` | PPO iterations | 500 |
| `--num_envs` | Drones flying at once | 4096 |
| `--seed` | PPO random seed | 0 |
| `--reward NAME=VALUE` | Override one weight of `rewards.py` for this run (repeatable) | - |
| `--healthy_frac` | Share of training flights with no fault | 0.2 |
| `--entropy_coef`, `--init_std` | PPO exploration settings | 0.001, 0.5 |
| `--device` | Where to train | `cuda` if available |
| `--overwrite` | Replace an existing run | off |
</details>

## How D2 was made

D2 is D1 plus a memory: the policy reads the last k observations stacked, oldest first
(k = 4: 92 inputs instead of 23), and `HistoryPolicy`
(`training/d2_residual_ppo_memory/history_policy.py`) does the stacking in the flight
scripts. At the start of every flight the history is refilled with that flight's first
observation. The reward, training settings, seeds and selection rule are D1's
(`training/d2_residual_ppo_memory/train_d2.py` reuses D1's reward and PPO settings; the
only change is the observation).

Fifteen trainings (k in {2, 4, 8}, 5 reps each; 4096 drones, 1000 iterations) were flown
on the validation seeds. k is chosen with D1's two gates (crash rate ≤ 2%, never
reaching B ≤ 2%), then the lowest score S (`select_d2.py`):

| k | Validation crash rate | Never reaches B | Recovery time | Motor jitter |
|---|---|---|---|---|
| 2 | 0.8% | 0.8% | 2.06 s | 0.056 |
| **4 (selected)** | **1.6%** | **0.6%** | **1.93 s** | **0.055** |
| 8 | 1.8% | 0.6% | 1.81 s | 0.084 |

All three pass both gates; k = 4 has the lowest S (k = 2 is within 0.5% of it, k = 8 is
11% worse).

The shipped `policy.pt` is k = 4, rep 1 (`policy_config.json` records its reward,
settings and torch version); the 5 k = 4 reps are flown once on the final test (the
table at the top). `train_d2.py` and its test need rsl_rl, so they run with Isaac Lab's
Python; D2 was trained on torch 2.14.1.

```bash
# train one D2 (outputs data/d2/<name>/policy.pt); Isaac Lab's Python, through run.sh
./run.sh training/d2_residual_ppo_memory/train_d2.py --name d2_k4_rep0 --k 4 --seed 0 --iterations 1000
# choose k on the validation seeds (flies the 15 policies in MuJoCo), then the held-out flights
.venv-mujoco/Scripts/python training/d2_residual_ppo_memory/select_d2.py --ks 2 4 8
.venv-mujoco/Scripts/python training/d2_residual_ppo_memory/select_d2.py --test
# final test of one rep (SEEDS as in the D1 section; reps d2_k4_rep0..4)
.venv-mujoco/Scripts/python 03_fly_batch.py --sim mujoco --headless --summary_only --drones d2 \
    --d2 data/d2/d2_k4_rep0/policy.pt --d2_k 4 --name d2/final_test/d2_k4_rep0 --seeds $SEEDS
# D2 with a zero correction must fly exactly like D0 (the history plumbing, no files written)
.venv-mujoco/Scripts/python training/d2_residual_ppo_memory/plumbing_check.py
```

## How D3 was made

D3 has no controller: the policy outputs the four motor thrusts directly (its output in
-1..1 is mapped to 0-6 N, `action_to_thrust` in `training/shared/load_policy.py`). It
reads D1's observation and is trained like D1, with two differences:

- **Its own PPO** (`training/shared/ppo.py`, plain PyTorch, not rsl_rl). It is D1's
  algorithm and settings with two additions: a KL safeguard (`max_kl` = 0.05) that
  undoes an update that moves the policy too far in one step and halves the learning
  rate, and a small start for the last layer (`last_layer_scale` = 0.01, so an untrained
  network starts near a hover).

  Five settings are options in today's `ppo.py`: the small last layer
  (`last_layer_scale` 0.01), the standard deviation stored as a log (`std_type` "log"),
  actor and critic gradients clipped together (`grad_clip` "joint"), the observation
  normaliser updated at every step (`norm_update` "every_step") and the minibatches
  reshuffled every epoch (`shuffle` "every_epoch").

  They were fixed in the code when the five trainings ran, at today's defaults, so each
  run's `config.json` does not list them; the KL limit (`max_kl` 0.05) is recorded
  there.

  Retraining the five runs from scratch with the code in this folder, with each run's
  recorded command, reproduced the stored progress files and checkpoints exactly on the
  original hardware and library versions (checked by the code's author; other hardware
  or library versions may give slightly different numbers).
- **Its reward** (`training/d3_ppo_no_controller/rewards.py`): D1's weights except tilt
  (-3.0 instead of -0.5852) and a command-change term (-0.2 per squared change of the
  motor commands) in place of the correction-size term. During training a flight also
  ends as a crash when the drone is more than 3 m from its target point. Without a
  controller nothing else stops a drone from flying away (the crash rule of the
  evaluation alone would let it wander far before crashing), so this rule applies in
  training only.

The training flights come from `training/shared/batched_sim.py` in its "replace" mode
(no PID, the action is the thrust; the motor model, fault and physics are unchanged).
Five PPO seeds of one setting were trained (4096 drones, 1000 iterations, about 98
million steps each) and flown on the validation seeds. They are chosen between with D1's
rule: 3 of 5 passed both gates, and the shipped one is seed 2 (0 crashes in 99
survivable validation flights, recovery 0.89 s). The five were flown once on the final
test (the table at the top).

```bash
# train one D3 (outputs data/d3/<name>/policy.pt); the MuJoCo venv is enough, no Isaac or rsl_rl
.venv-mujoco/Scripts/python training/d3_ppo_no_controller/train_d3.py --name my_run --seed 0
# fly trainings on the validation seeds, then pick one and install it (replaces the shipped file)
.venv-mujoco/Scripts/python training/d3_ppo_no_controller/evaluate_d3.py data/d3/my_run/policy.pt
.venv-mujoco/Scripts/python training/d3_ppo_no_controller/select_d3.py --runs my_run --install
# held-out flights, once (D0 and D1 rows come from data/d0/selection_test and data/d1/selection_test/model022_rep1)
.venv-mujoco/Scripts/python training/d3_ppo_no_controller/evaluate_d3.py \
    data/d3/my_run/policy.pt --set test --test
# the final test of one training (SEEDS as in the D1 section; trainings tune_tilt3_cc20_s0..4)
.venv-mujoco/Scripts/python 03_fly_batch.py --sim mujoco --headless --summary_only --drones d3 \
    --d3 data/d3/tune_tilt3_cc20_s0/policy.pt --name d3/final_test/tune_tilt3_cc20_s0 --seeds $SEEDS
```

Limits of D3 that the numbers above do not show:
- D3 tilts more than D1 (15.1° against 9.6° on the final test).
- D3 keeps D1's reward weights except two, which were set by hand and not searched. The
  correction-size term has no meaning without a PID, so it is replaced by a cost on
  changing the motor commands (-0.05 first, raised to -0.2), and the tilt weight was
  raised from D1's -0.5852 to -3.0. Only these two settings were tried. The second was
  kept because it lowered the motor-command jitter (from 0.061 to 0.040) and the
  selection score S at a crash rate that is not distinguishable from the first setting's
  (validation, 5 trainings each: 2.2% and 1.8%). A follow-up with the two changes
  applied one at a time found that the command-change cost alone lowered the
  motor-command jitter, while the tilt weight was not shown to change it. The values
  -3.0 and -0.2 and the 3 m end of a training flight are not otherwise justified. The
  near-limit difference between D3 and D1 (more tilt) also appears with the first reward
  setting.

## Where the controllers stop working (L50)

The final test draws faults of random size, so it mixes how large a fault is with how
well a controller handles it. A separate sweep fixes the size instead. 100 routes that no
drone had flown, each keeping its faulty motor, onset, sensor noise and motor parameters,
were flown at 22 fault sizes from 30% to 60% thrust loss in the faulty motor, for 11
controllers (D0; the shipped D1 and three D1 trainings; the shipped D2; five D3
trainings), 24,200 flights in MuJoCo. L50 is the fault size at which half of the flights
crash, read on a straight line between the two sizes that surround 50%.

| | L50 |
|---|---|
| D0 (PID) | 46.20% |
| D1 (mean of 4 trainings) | 48.33% ± 0.17 |
| D2 (k = 4, one training) | 48.51% |
| D3 (mean of 5 trainings) | 48.39% ± 0.18 |
| Level-hover limit | 49.315% |

All three learned controllers fly almost perfectly up to about 47% and then fail within
about one point. The limit is where a level hover stops being possible: with each motor
capped at 6 N, a motor that loses more than 49.315% of its thrust cannot supply the 3.04 N
that a level, non-spinning hover needs. With a yaw torque allowed (the drone spinning) a
hover exists up to about 98%, but none of these controllers is trained to fly that way.
One test was fixed in advance, D3's five L50 values against D1's four (exact
two-sided permutation test over 126 splits), and it did not pass (p = 0.603), so the sweep
does not separate D3 from D1. The report, figure, protocol, notes and flights are in
`data/d3/survival_cliff/`; those records are the stored output of the original runs.

To repeat the sweep, train the policies and fly them (the numbers above come from the
original policies, which are not in this repository because `data/` is ignored by git;
retraining gives new policies, so L50 values come out close to these but not equal):
```
bash training/d3_ppo_no_controller/train_near_limit_policies.sh
.venv-mujoco/Scripts/python training/d3_ppo_no_controller/crash_curves.py --jobs 8 \
    --d1 data/d1/rsl_rl_s0 data/d1/rsl_rl_s1 data/d1/rsl_rl_s2 \
    --d3 data/d3/tune_tilt3_cc20_s0 data/d3/tune_tilt3_cc20_s1 data/d3/tune_tilt3_cc20_s2 \
         data/d3/tune_tilt3_cc20_s3 data/d3/tune_tilt3_cc20_s4
```
The shipped D0, D1 and D2 are flown too. The flights are 22 sizes x 100 routes per
controller; the report, figure and flights go to `data/d3/crash_curves/`
(`--seeds 5` flies only five routes, for a quick look).

## D1 against D3 near the limit

The final test counts "never reaches B" over flights that did not crash, so it says
little at fault sizes where many flights crash. A separate record compares D1 and D3
there. Five new trainings of each flew 100 routes that no drone had flown, at 48%, 48.25%
and 48.5% thrust loss in the faulty motor (10 trainings x 100 routes x 3 sizes = 3,000
flights, MuJoCo; the earlier trainings and D2 flew the same routes as a check, another
3,000 flights). Two questions were
written down before the trainings and flights, and each was tested with an exact
one-sided permutation test over the 252 ways to split the ten trainings, with Holm's
correction for the two:

| | D1 | D3 | p |
|---|---|---|---|
| Median time from the fault to a crash [s] | 2.34 | 4.02 | 0.004 |
| Surviving flights that come within 0.10 m of B | 62.8% | 97.2% | 0.004 |

Each value is the mean over the five trainings' own values. What this shows and does not:
- It shows how the two drones fail near the limit, not that D3 crashes less there: the
  crash counts of the two groups overlap, and a later crash is not a safer one.
- Each training's value comes from its own flights, which are different flights.
- The two drones differ in more than the missing PID: their rewards, their training
  episodes (D3's end at 3 m from the target) and their training code. The D1s here are
  retrained and are not the shipped D1.
- It covers MuJoCo, three fault sizes, one faulty motor and one route speed. D2, one
  training, was flown beside them and is described, not tested.
- L50 does not separate the two (a test over five D3 and four D1 trainings gave
  p = 0.603).

The protocol written before the flights, the notes, status logs, report, figure and
flights are in `data/d3/failure_mode/`, and the earlier sweep over 22 fixed fault sizes
(which gave the L50 values) is in `data/d3/survival_cliff/`. Both folders hold the stored
output of the original runs.

The numbers above come from those original policies, which are not in this repository
(`data/` is ignored by git). To repeat the comparison, train the policies (the script
above trains D3 runs `s0`-`s9` and D1 runs `s0`-`s7`) and fly them; retraining gives new
policies, so the exact values differ slightly while the comparison can be repeated:
```
.venv-mujoco/Scripts/python training/d3_ppo_no_controller/near_limit.py --jobs 8 \
    --d1 data/d1/rsl_rl_s3 data/d1/rsl_rl_s4 data/d1/rsl_rl_s5 data/d1/rsl_rl_s6 \
         data/d1/rsl_rl_s7 \
    --d3 data/d3/tune_tilt3_cc20_s5 data/d3/tune_tilt3_cc20_s6 data/d3/tune_tilt3_cc20_s7 \
         data/d3/tune_tilt3_cc20_s8 data/d3/tune_tilt3_cc20_s9 \
    --earlier_d1 training/d1_residual_ppo data/d1/rsl_rl_s0 data/d1/rsl_rl_s1 \
         data/d1/rsl_rl_s2 \
    --earlier_d3 data/d3/tune_tilt3_cc20_s0 data/d3/tune_tilt3_cc20_s1 \
         data/d3/tune_tilt3_cc20_s2 data/d3/tune_tilt3_cc20_s3 data/d3/tune_tilt3_cc20_s4
```
The report and flights go to `data/d3/near_limit/`. The shipped D2 flies beside them.

## Checks against the other simulator

D1 (model 022, rep 1), D2 and D3 were flown with their selected policy on seeds 0-10 in
Isaac and in MuJoCo (`data/d1/sim_check/`, `data/d2/sim_check/`, `data/d3/sim_check/`):

| | D1 | D2 (k = 4) | D3 |
|---|---|---|---|
| Crash outcomes | identical; only seed 8 (not survivable) crashes | identical; only seed 8 crashes | identical; only seed 8 crashes |
| Final distance of the flights that did not crash | within 9 mm, except seed 1 | within 4 mm, except seed 1 | within 14.5 mm, except seed 1 |
| Seed 1 (48% loss, borderline) ends from B | 0.36 m (Isaac), 0.46 m (MuJoCo) | 0.27 m (Isaac), 0.72 m (MuJoCo) | 0.37 m (Isaac), 0.68 m (MuJoCo) |
| Crash time on seed 8 | differs by 0.55 s | differs by 1.2 s | differs by 0.4 s |

`sim_check` is a separate Isaac draw (Isaac is not bit-reproducible and seed 1 is the
borderline seed), so the seed-1 distances here differ from those of the sample run.

Learned policies agree less closely across the simulators than the PID does: they react
to every small difference between the two. Each `policy.pt` loads and gives the same
output in Isaac Lab's Python (torch 2.11) and in the MuJoCo venv (torch 2.15).

## Files

| Path | What it is |
|---|---|
| `run.sh`, `run.ps1` | Launchers (Isaac Lab's Python, or `.venv-mujoco` with `--sim mujoco`) |
| `requirements-mujoco.txt` | Packages for the MuJoCo venv |
| `01_inspect_drone.py`, `02_fly_one.py`, `03_fly_batch.py` | The three flight scripts |
| `sample_run/` | The sample batches in the Results section: `isaac/` and `mujoco/`, seeds 1-10, all four drones, each with `manifest.json`, `summary.csv` and one folder per seed and drone |
| `core/` | Flight options and CSV columns (`flight_setup.py`); the drone registry and what a policy sees (`drone_registry.py`) |
| `simulators/` | The Isaac Sim and MuJoCo backends; the MuJoCo model of the drone |
| `controllers/pid.py` | The cascaded PID: position -> tilt and thrust -> torques -> 4 motor thrusts |
| `faults/thrust_loss.py` | Fault sampling, application and the survivability check |
| `paths/curve.py` | Random curved paths and the moving target point |
| `motors/thruster.py` | Isaac Lab's motor model (spin-up lag, 0.1-10 N), for MuJoCo |
| `sensors/noise.py` | IMU noise and bias |
| `analysis/` | Metrics, plots, route geometry; run them on any `flight.csv` |
| `training/shared/` | The batched training simulator (`batched_sim.py`), its check against real flights, policy loading (`load_policy.py`), D3's PPO (`ppo.py`); `crash_stats.py` (seed sets, L50, exact permutation tests, Holm; no simulator) and `fixed_size_flights.py` (flies controllers at a fixed fault size in MuJoCo) |
| `training/d1_residual_ppo/` | D1: shipped policy, reward, training, selection; `train_d1_torch.py` trains D1 with `ppo.py` (`--rsl_rl` for rsl_rl's settings) |
| `training/d2_residual_ppo_memory/` | D2: shipped policy (`policy.pt`, `policy_config.json`), `history_policy.py` (the stacked observations), `train_d2.py`, `select_d2.py`, `plumbing_check.py` |
| `training/d3_ppo_no_controller/` | D3: shipped policy (`policy.pt`, `model.pt`, `policy_config.json`), `rewards.py`, `train_d3.py`, `evaluate_d3.py`, `select_d3.py`; `crash_curves.py` (the L50 sweep), `near_limit.py` (D1 against D3 near the limit), `train_near_limit_policies.sh` (trains the runs those two fly) |

`data/` is not tracked in git (it is ignored by .gitignore); the layout below shows what a
full copy of the project holds:
```
data/
  final_test_results.md      headline and per-run tables of the final test
  final_test_isaac_results.md  the Isaac cross-check of the final test
  d0/
    final_test/d0/           final test: summary.csv
    final_test_isaac/d0/     Isaac cross-check: summary.csv, manifest.json
    selection_test/          held-out flights (selection only)
    sim_check/               Isaac vs MuJoCo flights
  d1/
    selection_train/         trainings, modelNNN_repK/
    selection_val/           validation flights
    selection_test/          held-out flights (selection only)
    selection/               search: seed lists, study, logs, selection.md
    final_test/              model022_rep{0-4}/
    final_test_isaac/        model022_rep1/
    sim_check/
  d2/
    d2_k{k}_rep{r}/          trainings: policy.pt, config.json, checkpoints
    selection_val/           validation flights (model{k}_rep{r}/), selection.md
    selection_test/          held-out flights (model4_rep{r}/), results.md
    final_test/              d2_k4_rep{0-4}/
    final_test_isaac/        d2_k4_rep1/
    logs/
    sim_check/
  d3/
    tune_tilt3_cc20_s{0-4}/  trainings
    eval/                    flights of every training: validation/, healthy/, test/, learning_curve_second_setting/
    final_test/              tune_tilt3_cc20_s{0-4}/
    final_test_isaac/        tune_tilt3_cc20_s2/
    survival_cliff/          L50 sweep: report, figure, flights, plan, notes, log
    failure_mode/            D1 against D3 near the limit: same set of records
    crash_curves/            output of crash_curves.py when re-run
    near_limit/              output of near_limit.py when re-run
    logs/
    sim_check/
    selection.md, selection.json
```

**Tests** (`python <file>`):

| Needs | Files |
|---|---|
| No simulator | `paths/test_curve.py`, `controllers/test_pid.py`, `faults/test_faults.py`, `sensors/test_noise.py`, `core/test_drone_registry.py`, `motors/test_thruster.py`, `training/shared/test_batched_sim.py`, `training/shared/test_crash_stats.py`, `training/shared/test_load_policy.py`, `training/shared/test_ppo.py`, `training/d1_residual_ppo/test_selection.py`, `training/d2_residual_ppo_memory/test_history_policy.py`, `training/d2_residual_ppo_memory/test_select_d2.py`, `training/d3_ppo_no_controller/test_d3.py` |
| MuJoCo venv | `simulators/test_mujoco_backend.py`, `training/shared/test_fixed_size_flights.py` |
| Isaac Lab's Python (rsl_rl) | `training/d2_residual_ppo_memory/test_train_d2.py` (`cd <Isaac Lab folder> && uv run --extra isaacsim python <path>`) |

## Notes

- **Why our own PID instead of Isaac Lab's Lee controller?** Lee has no integral term,
  so under a constant fault it settles offset or low, which would make a weak baseline.
  It also reads Isaac's data directly, while our PID is plain PyTorch and runs in MuJoCo
  and in the batched training simulator. Gains are at the top of `controllers/pid.py`.
- **Thrust chain:** controller -> 4 thrusts -> (D1, D2: + bounded PPO correction; D3: no
  controller, the policy's 4 thrusts) -> 6 N cap -> motor model -> the fault damages the
  faulty motor's output -> physics.
- **Start-up sag:** the motors spin up at the start, so the drone dips ~0.4 m in the
  first second. Faults start after 3 s for this reason.
- **Ground:** the logged height is the body's reference point, 0.25 m above the ground
  when landed; the crash rule uses 0.30 m.
- **MuJoCo vs Isaac:** the MuJoCo drone is built from Isaac Lab's numbers (mass,
  inertia, rotor layout, motor model). On the sample run both simulators give the same
  crash outcome for every drone and seed. MuJoCo repeats bit-exactly; Isaac can differ
  between launches (GPU physics).
- **Training simulator check:** `training/shared/check_batched_sim.py sample_run/mujoco`
  flies D0 in the batched simulator and compares it with a real batch (PASS or FAIL per
  seed). With `--drone d1|d3 --policy <policy.pt>` it checks a learned drone against
  that drone's flights; this comparison is lenient (it catches gross errors only, see
  the docstring).
- **Reproducibility:** `manifest.json` stores a hash of every `.py` file that existed
  when the batch was made. The scripts for the crash curves and the D1-against-D3 run
  (`crash_curves.py`, `near_limit.py`, `crash_stats.py`, `fixed_size_flights.py`,
  `train_d1_torch.py` and their tests) came later and are not in it. This prints
  `same code` or the listed files that differ:
  ```bash
  python -c "import hashlib,json,pathlib; m=json.load(open('sample_run/isaac/manifest.json'))['code_sha256']; print([f for f,h in m.items() if not pathlib.Path(f).exists() or hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()[:12]!=h] or 'same code')"
  ```
- Isaac prints harmless "Failed to find rigid body" warnings at shutdown and a few
  "[Error]" lines at startup.

## Contributions and AI use

See [AI_USE.md](AI_USE.md) for details of the AI tools, prompts and testing used in this project.
