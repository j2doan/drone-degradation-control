# Instructions for coding assistants: D3

This is the instruction file my assistant sessions start from. It covers D3, the no-controller PPO drone, and the studies I
ran around it.

## The project

A simulated quadrotor flies a random curved path from A to B while one motor suddenly loses 10-50% of its thrust. A crash is an
automatic fail. The controllers are never told about the fault.

| Drone | Controller | Learned part |
|---|---|---|
| D0 | PID | none |
| D1 | PID | residual PPO: a bounded correction added to the PID's four thrusts |
| D2 | PID | D1 plus memory of the last k observations |
| **D3 (mine)** | none | PPO that sets the four motor thrusts itself |

**D3.** A PPO policy reads the same 23-number observation as D1 and outputs four values in -1..1, which map to 0..6 N per motor
(0 is about a hover). There is no PID and no residual. The fault is never in the observation. The reward keeps five of D1's
searched weights, charges more for tilting, and charges for changing the motor commands between steps in place of D1's
correction-size term; a training flight also ends when the drone is 3 m from its target point. The training update is PPO in plain
PyTorch with D1's settings (`training/shared/ppo.py`), so training needs neither rsl_rl nor an NVIDIA GPU. It has two additions:
a small last layer, so an untrained policy starts near a hover, and a KL limit that stops a single oversized update.

## How I work with the assistant

- **Plan first, then run.** For every study I write the plan before any training or flight: the question, the seeds, the settings,
  what will be reported and which tests decide the outcome. The plan is saved, and nothing is changed after the results are read.
- **Independent review.** A second review checks each plan before its runs and each result before it is written up; the
  corrections are kept in the notes next to the plan.
- **Report only what was observed.** Every number comes from an executed output or a saved file. Where the evidence is modest
  (few trainings, a test that did not pass), the text says so.
- **Ask before** installing packages, starting long training runs, or pushing anything.
- The assistant may propose numbers and methods; I review and approve each one, and I can explain every choice.

## Rules that never change

- **Never put the fault, or anything derived from it, in the observation.** Only an explicitly labelled reference baseline may be
  told the fault.
- **Paired seeds.** Every drone flies the same routes, faults and noise draws. Training seeds start at 1,000,000. Validation
  seeds choose everything; the test seeds are flown once, and the evaluation script refuses to fly them again. A study that flew a
  set of seeds does not reuse them.
- **Same flights, same metrics.** Flights are scored with the main pipeline's metrics code; D0 and D1 must fly byte-identically
  to the main pipeline.
- **Preserve recorded data.** Results, manifests and source snapshots are not edited; new runs go in a fresh folder.
- **No claims beyond the evidence.** Passing source tests or MuJoCo runs is not Isaac validation; a short smoke run is not proof of
  stable flight.
- **Self-contained folders.** Code imports only from its own folder; paths come from the file's location, never a fixed path.
- **Avoid long training for a code check.** Use a smoke run.
- Work only in my own folder. Other builders' work is read-only.

## Checks

Each test file runs as a script from the drone folder with the local CPU environment's Python and prints a pass line, for
example `python training/d3_ppo_no_controller/test_d3.py` and `python training/shared/test_ppo.py`. The main pipeline's tests
(MuJoCo backend, drone registry, PID, faults, motor model, paths, noise) must also pass.

## AI use

I used an AI coding assistant for most of the coding. It brainstormed and proposed numbers and methods, and I reviewed and
manually approved each one before it ran.
