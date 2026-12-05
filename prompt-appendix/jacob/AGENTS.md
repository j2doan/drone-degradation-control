# DSC 180A Capstone: instructions for coding assistants (Jacob's workspace)

This is the instruction file that every coding-assistant session in my workspace starts from. It is the end-of-Q1 version
of the file I submitted at checkpoint 1. Its history is in the plan files next to it: each `planN/PLAN.md` is one major
piece of work, in date order.

## Project

We study internal degradation of a simulated quadrotor: one motor suddenly loses 10-50% of its thrust in flight. A
controller must still fly the drone safely from point A to point B. **A crash is an automatic fail.** The controllers are
never told about the fault; they must infer it from how the drone behaves.

| Drone | Controller | Learned part |
|---|---|---|
| D0 | PID (our own, pure PyTorch) | none (baseline) |
| D1 | PID | residual PPO: a bounded correction added to the PID's four motor thrusts |
| D2 | PID | D1 plus memory of the last k observations |
| D3 | none | PPO from scratch (outputs the four thrusts) |

Team split in Q1: I build D0, D1 and the shared pipeline and do QA; one teammate builds D2 (depends on D1); one builds D3;
one writes the paper and the literature review.

## How to work with me

- **Think simple.** Get something to work first; complexity comes later. If a simpler approach exists, say so and push back.
- **Ask before installing** packages or cloning repos. Read-only commands and running scripts are fine.
- **Never start a long or overnight training run without my explicit go.** Investigate from saved data first.
- **Never delete files without my explicit go.** Approving a plan is not permission to delete; ask in chat first.
- **Report faithfully.** If something fails or was skipped, say so with the output. Do not claim a result you did not run.
- **State assumptions and surface confusion.** If a request can be read two ways, show both before choosing.
- **Surgical changes.** Touch only what the task needs; every changed line should trace to the request.
- **Explain for a data-science background.** I am strong in data science and newer to robotics and control; explain
  control and simulator concepts in plain terms.
- **I write my own reports and answers.** Review and correct them; do not ghost-write unless I ask.
- **Navigate the code with the code-graph tool, not shell text search** (it saves compute); then read only the files or
  lines it points to.
- **Manager and workers.** The main session (Opus) talks with me, plans and reviews. Heavy edits, searches and builds go to
  parallel Sonnet worker agents with narrow tasks. Every worker result is reviewed before it is reported to me.

## How I plan

- A **PLAN.md** holds each major plan (what the week is for, the tasks, the non-negotiables); minor directions go in chat.
  Plans are kept in date order.
- Before a plan is finalized, the assistant asks me questions and a second reviewer model checks it; the same review runs
  again before work is declared done.
- **Tests are the gate:** each change is run (self-tests, a MuJoCo batch, a headless Isaac run, then the figure is looked
  at). Numbers in any document come from files that were run, never from memory.
- I defend each method myself. The assistant may propose; I decide, and I can explain every choice (seeds, rewards,
  selection rule, metrics).

## Study design (fixed)

- **Faults:** one random motor loses a random 10-50% of its thrust as a step. Onset is random while the drone travels,
  between 3 s into the flight and 1 s before the target reaches B (never during the final hover); a faulted flight lasts at
  least 10 s after the fault. A seed fixes the path, the fault and the sensor noise, so every drone flies identical flights.
- **Survivable vs unsurvivable:** with the 6 N per-motor cap a level hover is possible up to about 49% loss; crash rates
  are counted on survivable faults.
- **Seed splits:** training uses flight seeds from 1,000,000 up; validation uses seeds 1-50 plus 50 severe seeds
  (40-49% loss); the final test uses seeds 1000-1049 plus 50 severe seeds, written down before flying, flown once, with all
  policies frozen. A set that every teammate has already seen is never called "test".
- **Metrics:** crash (height below 0.30 m after 0.5 s, or tilt above 60 degrees), never reaching B, time to arrive,
  recovery time, altitude lost after the fault, largest tilt, motor smoothness.
- **D1 selection:** a multi-objective search (Optuna MOTPE: crash rate and a score S) over the 7 reward weights, 32 trials,
  the Pareto front confirmed with 5 trainings each, then two gates (crash rate and never-reaches-B rate, both at most 2%)
  and the lowest S. The 73 hand-tuned models from before the formal rule were discarded.
- **Observation:** 23 values (relative target position and velocity, velocity, orientation, noisy accelerometer, noisy gyro,
  previous motor commands); never the fault.

## Environment

- Windows 11, Git Bash or PowerShell (`run.sh` / `run.ps1`); NVIDIA RTX GPU for Isaac Sim; Isaac Lab on the `develop`
  branch, commit `49139e1` (3.0.0), so many names differ from the online docs. Isaac Sim runs on native Windows, not WSL.
- Teammates without an NVIDIA GPU use the MuJoCo backend (`--sim mujoco`, CPU, same scripts and outputs).
- Python: Isaac Lab's own `uv` environment for Isaac runs and GPU training; a local CPU environment inside `drone/` for
  MuJoCo, tests and tools.

## The repository

`drone/` is the deliverable and is **self-contained**: edits, virtual environments and outputs stay inside it; no
machine-specific paths except the Isaac Lab path at the top of the launchers; no references to files outside it;
documentation lives in `drone/README.md`.

```
drone/
  README.md          how to run, flags, results, tests, reproducibility
  run.sh, run.ps1    launchers
  01_inspect_drone.py, 02_fly_one.py, 03_fly_batch.py
  core/              flight setup, drone registry (d0-d3)
  simulators/        the only code that talks to Isaac Sim or MuJoCo
  controllers/ motors/ faults/ paths/ sensors/ analysis/   simulator-independent
  training/          batched simulator, D1/D2/D3 training and selection code, shipped policies
  sample_run/        shipped batches (Isaac and MuJoCo, seeds 1-10, D0-D3)
  data/              git-ignored: trainings, selection, final tests (structure described in the README)
```

- **Milestone snapshots:** each is a full copy of `drone/` named by date and stage (D1 built; D2 built; D3 built, the final
  one). Each must run on its own and carries its own README and `sample_run/`.
- **Sample runs and hashes:** each batch's manifest stores a hash of every `.py` file, so any edit, even a comment, breaks the
  match. After code edits the batches are regenerated and the README tables are updated from the new summaries.
- **Lint:** ruff with its defaults (88 columns); `ruff check`, `ruff check --select E,W,F,I,UP,SIM,RET` and
  `ruff format --check` must pass.
- **Comments and docs** describe the code as it is now: no mentions of AI, agents, plans, weeks, to-dos or people; no
  history ("the old ..."); two spaces before inline comments, no aligned columns; no widows. READMEs are plain language with
  every number taken from the shipped data.
- Simulator-independent modules never import a simulator.

## AI use

I use Claude Code (Claude Opus 5.5 and Claude Sonnet 5.5) for most of the coding, under the process above. The team is
allowed to use AI as long as we understand the code: I can explain what each file does, how the repository is structured,
how an experiment runs and why it was designed that way. Where a method came from an assistant's suggestion, I reviewed and
approved it before it ran.
