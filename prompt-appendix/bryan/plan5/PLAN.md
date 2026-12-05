# D3's reward values and training code

## Summary
I audited how D3's reward values and training code came about. D3 is the PPO policy with no
PID. I went back through my notes, results and the training-session record to answer four things: how D3's reward
differs from D1's, why each value is what it is, which of the two settings I tried lowered the motor jitter, and which
code trained the shipped D3. My earlier statement that I had not touched the rewards was not accurate, and this plan
corrects it. AI use: an AI assistant brainstormed and proposed the numbers and methods; I
manually reviewed and approved each one.

## Where we were
- D3 was trained and shipped in a second reward setting, after a first setting was tried.
- The write-up of D3 said it used D1's selected weights plus one new hand-chosen weight, while the reward code in the
  same commit already held the heavier values. The two did not agree.
- It was not recorded why TILTING is -3, why COMMAND_CHANGE is -0.2, or why training flights end at 3 m.
- The second setting changed two weights at once, so it was unknown which of them made D3 smoother.
- The training code that trained the shipped D3 had never been committed in the form that trained.

## Prompts and decisions (in order)

### 1. How D3's reward differs from D1's
Prompt (summarized): compare D3's reward with D1's term by term and say what was searched and what was set by hand.

Findings:
- D3 keeps five of D1's searched weights.
- It replaces CORRECTION_SIZE with COMMAND_CHANGE. D1's correction cost means nothing without a PID, so D3 pays for
  changing its motor commands instead.
- Its TILTING weight is raised from -0.5852 (D1's) to -3.0, about 5x heavier.
- Training flights end as a crash once the drone is 3 m from its target.
- D3's weights were never searched. D1's came from a 32-trial search; D3's were set by hand.

Decision: state plainly that D3's weights were set by hand, and correct the earlier write-up to say so.

### 2. Why each value
Prompt (summarized): give the reason behind TILTING -3, COMMAND_CHANGE -0.05 then -0.2, and the 3 m cutoff.

Findings:
- TILTING -3: no recorded reason. The only coincidence is that 3 is the top of D1's search range for that weight. It
  also bought little: tilt went from 16.5 deg to 15.4 deg between the two settings, against D1's 8.9 deg.
- COMMAND_CHANGE: the term has a reason (above). The numbers do not. -0.05 was a first guess, and nothing explains -0.2
  beyond the result, which was less jitter at the same crash rate.
- The 3 m cutoff (training only): with no controller, nothing stops a drone from flying away, so a flight ends as a
  crash at 3 m. Nothing explains 3 m specifically and it was never varied. It is stricter than the evaluation crash
  rule: the shipped D1 got 3.19 m behind its target on one validation seed and still finished. An earlier review left it as it is.
- A full D3 weight search was considered but not run. I used the earlier development test flight instead.

Decision: record "no reason beyond it worked" for -3 and the command-change numbers, and keep the 3 m cutoff as is.

### 3. The values tried, and when
- The 3 m cutoff and the first setting (TILTING -0.5852, COMMAND_CHANGE -0.05) were set before any result.
- The second setting (-3, -0.2) was started after two trial trainings with the first setting had flown the validation
  seeds. They showed about 15 deg of tilt and 0.07 N of jitter, against D1's 8.9 deg and 0.039 N. It was started
  before the five reported first-setting trainings had flown.
- It was kept after all ten had flown, because its mean crash rate was not higher and its mean S was lower. That rule
  was first written down the next day; the first write-up wrongly said it was fixed before those trainings finished,
  and an earlier review corrected that. Nine crashes against eleven cannot be told apart, so in practice S
  decided it, and most of S's drop was jitter.

Validation results, five trainings per setting:

| Setting | TILTING | COMMAND_CHANGE | Crash rate | Tilt | Jitter | S |
|---|---|---|---|---|---|---|
| First | -0.5852 | -0.05 | 2.2% (11 of 495) | 16.5 deg | 0.061 N | 1.18 |
| Second (shipped) | -3 | -0.2 | 1.8% (9 of 495) | 15.4 deg | 0.040 N | 1.02 |

The first setting was never flown on the earlier development test seeds. The second, on them, crashed on 8.0% +/- 2.0%.

Decision: ship the second setting, and say openly that its two weights were picked by hand.

### 4. Which change lowered the jitter
Because both weights changed together, it was unknown which one lowered the jitter. I decided on a single-change
study: ten new trainings, five with only TILTING -3 (COMMAND_CHANGE -0.05) and five with only COMMAND_CHANGE -0.2
(TILTING -0.5852), trained like the second setting's five, with the same seeds and devices. This gave four groups of
five.
- The plan was written before training. It fixed two exact permutation tests, one per weight, each with the other
  weight held at each of its values (63,504 assignments, two-sided, Holm's correction for the two).
- Two independent reviewers checked the plan and the analysis code while the first group trained. They found that a
  training with no jitter value would have passed both tests. I amended the plan and froze the analysis code before
  any flight of the new trainings was read.
- A later review also found the group spread was larger than the plan's power table assumed, so a tilt-weight effect
  of up to about a third of the drop cannot be ruled out.

Results (validation flights, mean +/- sd of five trainings):

| Group | TILTING | COMMAND_CHANGE | Jitter | Crashes of 495 | Tilt | S |
|---|---|---|---|---|---|---|
| first | -0.5852 | -0.05 | 0.0606 +/- 0.0034 N | 11 | 16.5 deg | 1.18 |
| only TILTING | -3 | -0.05 | 0.0588 +/- 0.0086 N | 9 | 15.6 deg | 1.13 |
| only COMMAND_CHANGE | -0.5852 | -0.2 | 0.0409 +/- 0.0043 N | 14 | 17.7 deg | 1.08 |
| second | -3 | -0.2 | 0.0398 +/- 0.0042 N | 9 | 15.4 deg | 1.02 |

- The heavier COMMAND_CHANGE alone lowered the jitter by about 0.02 N at either tilt weight, roughly the whole
  0.021 N drop (exact permutation test, p = 0.00003, the smallest possible).
- The heavier TILTING is not shown to change jitter (p = 0.55). Its visible effect is about 1 to 2.5 deg less tilt,
  described but not formally tested.
- Split of the drop, described only: 93% from COMMAND_CHANGE and 7% from TILTING.

Decision: report that -0.2 is what made D3 smoother and -3 did not; -3 has no justification beyond "the pair worked".
Also report that D3's near-limit difference from D1 shows with the first setting too, so it does not depend on the
heavier costs.

### 5. Which code trained the shipped D3, and the retrain
Prompt (summarized): find out exactly which code trained the five shipped D3 trainings.

Findings:
- The training script is the version later committed. The update module and the reward file were never committed in
  the form that trained.
- Each flight record stores a short hash of every code file at flight time. The records written while these runs
  trained point to versions that were not in the repository.
- I recovered both texts from the AI assistant's local history: one from its own backup copy of the file, the other by
  replaying the recorded edits. Both full hashes begin with the digits the flight records stored. All 262 flight
  records written during the window agree.
- Compared with the first committed version, the update module had the last-layer scale (0.01) hard-coded instead of
  a setting. The reward file defaulted to the first setting's two weights, but the runs set both on the command
  line (-3 and -0.2), so they trained with the shipped weights.
- Five update settings were hard-coded then, so the run configs do not list them: last-layer scale 0.01, standard
  deviation stored as log-std, gradient clipping over actor and critic together, normaliser updated every step, and
  minibatches reshuffled every epoch. The rest (learning rate, max_kl 0.05, and so on) is in each run's config.
- Every later change to the update module and training script is docstring-only or behind a flag these runs do not
  use.

The retrain: I retrained all five from scratch with today's code, using each run's recorded command and device
(three on the laptop GPU, two on the CPU), and compared with the stored runs.
- Progress rows: all 1,000 identical, every column except wall-clock time.
- Checkpoints: all 20 per run identical, weights, normaliser and optimizer state, down to the file bytes.
- Final policy: same weights and same outputs on 100,002 inputs. The file bytes differ only because the saved model
  embeds source paths and line numbers.
- Caveat: bit-for-bit was shown on one laptop with Python 3.14.2 and torch 2.15.0 at the same thread counts. Other
  hardware or library versions may give slightly different numbers.

Decision: keep the two recovered texts alongside a note of how they were matched, and state that the shipped D3 can be
reproduced exactly from the current code with the commands in each run's config.

## Tools
An AI coding assistant.

## How it was tested
- Each reward value was traced to its recorded origin; where none exists, that is stated instead of a reason invented.
- The single-change study was planned before training, reviewed by two independent reviewers, and its analysis frozen
  before any flight was read. The report was independently recomputed from the 40 flight summaries with separate
  code, and every number matched. Setup checks confirmed each new training's settings, its 1,000 iterations in one run,
  and that every flight came from its own final policy.
- The code recovery was checked three ways: stored hash prefixes in all 262 flight records, the model's embedded
  source line number, and a search showing no stored version had either hash. Replaying the first 50 iterations and
  then all 1,000 gave identical rows and checkpoints.
- I manually reviewed and approved each number and method the assistant proposed.

## Outcome (for reference)
- D3 keeps five of D1's searched weights; its other weights were set by hand, not searched.
- TILTING -3 has no recorded reason. COMMAND_CHANGE -0.05 and -0.2 have no reason beyond the result. The 3 m cutoff
  was never varied.
- First setting: 2.2% crashes, tilt 16.5 deg, jitter 0.061 N, S 1.18. Second, shipped: 1.8%, 15.4 deg, 0.040 N, S 1.02.
- The heavier COMMAND_CHANGE alone lowered the jitter (p = 0.00003); the heavier TILTING is not shown to (p = 0.55).
- The shipped D3 is reproducible bit for bit from the current code.
