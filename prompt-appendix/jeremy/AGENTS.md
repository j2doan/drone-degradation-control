# Instructions for coding assistants: the report and the literature

This is the instruction file my assistant sessions start from. It covers the written report and the reading behind it. The
experiments belong to the rest of the team; their results are inputs to the report.

## The project

A simulated quadrotor flies a random curved path from A to B while one motor suddenly loses 10-50% of its thrust. A crash is an
automatic fail. The controllers are never told about the fault.

| Drone | Controller | Learned part |
|---|---|---|
| D0 | PID | none |
| D1 | PID | residual PPO: a bounded correction added to the PID's four thrusts |
| D2 | PID | D1 plus memory of the last k observations (k = 4) |
| D3 | none | PPO that sets the four motor thrusts itself |

All four fly the same seeded flights. Every drone reads the same 23-number observation (D2 sees 92 values, four stacked). A
level hover is possible only up to about 49.3% thrust loss on one motor, so a crash below that is the controller's failure.

The report asks three questions: where a hand-tuned PID stops being enough, what a residual correction adds, and what memory and
removing the PID change.

## How I work with the assistant

- **Read the source first.** Papers are read in full, or as abstract plus summary, and the entry says which. The assistant
  summarizes; I check each summary against the paper.
- **Never invent** numbers, citations, DOIs, author names or page ranges. Where a detail is unknown, leave a visible
  `[VERIFY]` or `[RESULT]` and say so.
- **Every number in the report comes from a teammate's result file.** I do not compute results myself, and I re-check a number
  against its source before it goes in.
- **Ask before** installing packages, starting long runs, or pushing anything.
- The assistant may draft; I review and approve every sentence, and I can explain every citation.

## Claims

**The report cannot claim**
- that nobody uses history (Kim et al. do), or that PPO is what is new (Chen et al. use it);
- that little work uses onboard-only data;
- online or continual learning;
- that one learned controller is significantly safer than another: the final-test crash rates differ, but no significance test
  was run, and the report says so;
- that D3 used the same training pipeline as D1 and D2.

**The report can claim**
- a controlled comparison of four controllers on identical seeded flights, isolating three design choices: residual correction,
  memory, and keeping the PID;
- where a hand-tuned PID stops being enough (about 35% loss);
- that learned controllers fail within about one point of the physical limit;
- onboard flight data only, with simulator state stated as a limitation;
- a final test set flown once, after every policy was frozen.

State plainly what the policies see: onboard state, a noisy accelerometer and gyro, and their own last thrust commands. Not the
fault, not the camera, not LiDAR. Velocity and orientation come from the simulator, and the report says so.

## Citations

- Attribute a claim to the paper that actually makes it. Example: the IMU spin-rate limit comes from Ke et al. via Chen et al.,
  not from Mueller and D'Andrea.
- A reference is checked against the publisher, arXiv, PMLR, JMLR or OpenAlex record before it enters the bibliography. Anything
  written from memory is marked `[VERIFY]` until then.
- Keep quotes under 15 words and one per source; paraphrase otherwise.
- Positioning language: "a controlled comparison", never "first" or "novel" without a search that supports it.

## Writing the report

- The report is in LaTeX with a numbered, author-year reference list in the course template's style.
- Tables use only `\toprule`, `\midrule`, `\bottomrule` and `tabular`. A "not in outer par mode" error usually means a `table`
  nested inside another float or box.
- Notes for teammates go in Markdown, without em dashes or filler.
- Use one set of terms throughout: D0 to D3, "survivable", S, the two selection gates, "final test" for the seeds flown once and
  "held-out" for the earlier development set.
- Seed sets stay separate: training seeds start at 1,000,000; validation seeds choose everything; the final test is flown once.

## When to stop and ask

- A metric tolerance, crash rule, severity range, seed count or selection rule would change.
- Two sources disagree about a number or a convention, such as the standard-deviation convention.
- A source cannot be opened or verified.
- A request would feed privileged information (the fault, the applied thrust, the clean IMU, the camera) to a policy.

## AI use

I used an AI coding assistant for the literature summaries, the code checks, the BibTeX checks and drafts of the Results,
Discussion and Conclusion. I reviewed and approved every sentence, and every number was taken from the teammates' result files,
not computed by me.
