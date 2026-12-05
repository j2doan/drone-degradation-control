# Week 7 Goals

## Summary
After the first checkpoint, every teammate works on the same pipeline. Week 7 split the three drone builds across the team, reviewed a teammate's D2 wrapper, restructured the `drone` folder, built a fast batched simulator and a simple rewards file, reduced the observation, and, after a first round of 73 hand-tuned models, replaced hand tuning with a formal model selection.

## Where we were
- Our pipeline passed the first checkpoint, and the workspace was organized and cleaned up.
- Tasks were distributed: I build D1 and do QA, one teammate builds D2, another builds D3, and the fourth handles the paper and miscellaneous tasks.
- A teammate sent D2 work in the team's shared scratch repo. I had told him to write a policy wrapper that keeps the last k observations per drone, stacks them, and clears them in `reset(env_ids)` at the start of each flight. It is self-contained and easy to test without training anything.

## Prompts and decisions (in order)

### 1. Goal for the week
> "This week, I want to finish building all 3 drones and training them. If possible, I want to spend either this week or next week running flight batches to collect data. This will also lead up to starting Q2 goals of investigating adding an AI layer on top of the best PPO policies discovered here."

Q2 recap, in my words:
> "I want to investigate how we could add a higher-level AI layer that works alongside our trained PPO policies. The PPO policy would handle low-level control, keeping the drone stable even with a damaged motor, while the AI layer would handle higher-level decisions such as detecting which motor is failing, rerouting, or deciding when to land."

> "One open question is how the two should share control, since the PPO policy reacts many times per second while a larger AI model is much slower. We would compare this combined system against our Quarter 1 drones on recovery time, distance from the planned path, and crash rate."

> "We also hope to test our best policy on a physical drone in the lab. However, this depends on how well our policy performs in simulation, as well as the lab's budget and the hardware being developed by its PhD students. We see this as a long shot that might not even be feasible, rather than a planned milestone."

### 2. Review of the D2 wrapper and framework questions
1. "Investigate whether there are existing residual PPO implementations online that could be used, or if we should create one from scratch. If applicable, list the advantages and disadvantages of each."
2. "Look through a folder of existing scripts and see if we can use any of them as a framework for building and training D1."
3. "See if our framework is set up in a way where integrating [the D2 teammate]'s wrapper work will work fine."

> "Ask me more questions or clarify any unclear parts about this plan."

### 3. Restructure the `drone` folder
> "There are now too many files in the root directory that I am starting to lose track and get confused. The names of the files are also now starting to get confusing. I am okay with renaming the files to something longer that more accurately describes what they do."

> "For example, env.py is vague on its own. I wouldn't know that it flies 4096 runs at once to make training faster. I wouldn't know that it runs with Isaac Lab's Python environment only, to use its GPU and rsl_rl PPO."

> "So, I want to further clean up the current `drone` directory. Use more subfolders and rename vague files. You may also update the README.md with the new file names and structure. Show me the proposed structure that you would like to revamp it as. Doing this would also give my teammates clear spaces to work in, or if it gets too messy, I can integrate their work."

### 4. Build list (after I approve the structure)
1. "Create a PyTorch simulator that can run 4096 drones at once with Isaac Lab's environment."
2. "Create a script that checks whether our simulator behaves the same across Isaac Sim and MuJoCo. Use seed 0 (healthy) and fault seeds 1-10 as a test."
3. Reward choices: "I have a file that I can edit directly, which should only contain the reward parameters and weights as variables," for example `STILL_IN_AIR = 1`, `DISTANCE_OFF_TARGET = -1`, ..., `CRASHING = -50`.
   > "That's basically all the file should include, or anything else if necessary. This way, I can manually edit the rewards, set them, run a script to apply it, train a drone, see an output, and compare."
   > "Also, I would suggest adding another reward that penalizes the drone for taking too long to get to the target."
4. Use 26 sensory values from the drone to train the PPO: target position and velocity relative to the drone; velocity; orientation quaternion; body angular rate; noisy IMU acceleration and gyro; the previous step's motor commands.
   Do not include:
   - the camera ("I now realize that it requires a CNN, which would slow flights about 4x"),
   - the fault ("the drone should not know this"),
   - the perfect IMU.
5. Remove unnecessary sensor collection: "Collecting camera (64x64) images is good if there are obstacles. However, this just adds more clutter. I am thinking of removing the camera and perfect IMU."
6. "After, write a script like train_d1.py that trains and saves the policy result. Also, write a small loader script that makes our policy result flyable by our normal flight scripts."

### 5. After preliminary training: two problems
Preliminary training (73 models) revealed two problems:
- There is no obvious winner. For example, a drone that minimizes crashes has the drawback of less precision, so we need to determine a Pareto-optimal model.
- There was no formal model selection. We just chose parameters that felt like they could use more exploration (for example, a crash reward of -50 or -200, but why those numbers?).

### 6. The professor's answer on what to optimize
To address the first problem I asked my professor what the optimal drone should minimize: should it go all out on crash rate, at the cost of every other metric, or strike a balance between them, and if so, how much? He responded:

> "Great question. I think we want to achieve or optimize multiple objectives simultaneously. For example, no crash. Low mission duration, low recovery time, no risky maneuver (not super close to another object), smooth trajectory."

### 7. Ideas from that answer
1. **Single weighted objective.** "I am thinking of simplifying the multiple model evaluation metrics into a single metric, for simplicity and a more objective evaluation. For example, if we assume his words suggest that all terms are of equal weight, then we could make a single weighted objective equation for this. Of course, we would need to standardize the metrics."
2. **Safety gates plus weighted optimization.** "We could also try a combination of safety metrics and weighted optimization. Rather than treating all five objectives as equally negotiable, separate them into two categories."
   - Category A, mandatory safety requirements: no crashes, or a predefined maximum acceptable crash rate; minimum safe distance from obstacles; no unacceptable risky maneuvers.
   - Category B, performance objectives: minimize mission duration; minimize recovery time; minimize trajectory roughness.
   - "Our equation would have a combination of these."
3. **Multi-objective Bayesian optimization (MOBO).** The key idea is that instead of manually testing combinations of reward parameters, an optimization algorithm decides which combinations are worth testing. Notes I kept (from an earlier discussion with the AI):
   - It is the standard tool for tuning expensive hyperparameters that interact and give noisy results; Optuna is a common Python library for it.
   - Search space: each weight gets a continuous range on a log scale, around values we know work (for example DISTANCE_OFF_TARGET from -0.5 to -5, SPINNING from -0.0001 to -0.05).
   - How it picks trials: each trial picks a full combination of all 7 weights. The optimizer learns from earlier trials which regions look promising and samples there more. This handles interactions, unlike forward selection.
   - No need to settle the metric first: in multi-objective mode (NSGA-II, or Optuna's default sampler with two objectives) it optimizes, say, crashes and final distance together, and returns the Pareto front, i.e. every combination where you cannot improve one without worsening the other. The team and professor can pick a point on that front once we agree on what matters, without re-running anything.
   - Noise handling: each trial is trained with 2 training seeds and scored on both validation sets (99 survivable faults). Averaging keeps the optimizer from chasing lucky seeds.
   - Budget: an overnight run fits about 80 trainings, which is about 40 trials at 2 seeds each. That is enough for 7 continuous weights to beat our hand search, though not to fully converge.
   - Test set: keep it untouched until the end. Fly only the finalists from the front on it, once.
4. **The remaining gap.** "However, Bayesian optimization does NOT automatically tell you which drone is the best. It tells you which models are Pareto optimal. I still need a formal selection criterion. And this is where my previous point comes in. Could we somehow create a weighted objective equation to get the 'best model'?"

## Tools
Claude Code (Claude Opus 5.5 and Sonnet 5.5)

## How it was tested
- The batched simulator was checked against the Isaac Sim and MuJoCo simulators on seeds 0-10 (seed 0 healthy, seeds 1-10 faulted).
- The 73 preliminary models and the formal selection were evaluated on validation sets of survivable faults, with the test set kept untouched until the end.
- The D2 wrapper was meant to be testable without training anything.

## Outcome (for reference)
- The `drone` folder was restructured into subfolders, with the README updated.
- A batched PyTorch simulator (thousands of drones at once) was built and checked against the two simulators on seeds 0-10.
- A rewards file holds only the 7 weights.
- The observation is 23 values: the camera, the perfect IMU, the fault, and the exact body rate are excluded.
- The 73 hand-tuned models were discarded because there was no formal selection.
- Formal selection was built with Optuna MOTPE using two objectives (crash rate and a score S): 32 trials, then the Pareto front confirmed with 5 trainings each. Gate: crash rate at most 2%, then pick the lowest S.
- Model 22 was selected (validation crash rate 1.8%).
- On 2026-11-15 a second gate (never-reaches-B rate at most 2%) was added; the pick was unchanged.
