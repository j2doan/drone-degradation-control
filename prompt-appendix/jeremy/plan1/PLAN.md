# Literature review: model selection for D1

## Summary
I compiled the background reading for the part of the report that explains how D1's reward weights were chosen: reward design,
automatic tuning, multi-objective search, turning several objectives into one choice, and fair evaluation of RL policies. Each
entry says why it matters for our procedure and whether it was checked against the publisher, arXiv or DBLP record. I then wrote
a reading order for the one method I found hardest to explain, multi-objective Bayesian optimization, and turned the groups into
the team deck's Related Work slides.

## Where we were
- D1 (PID plus residual PPO) was trained with a reward of seven weighted terms. Its weights were found by a multi-objective search
  instead of by hand: each candidate scored on the crash rate over survivable faults and on a combined performance score, trained
  with 2 seeds, the Pareto front retrained with 5, and one pick made by a rule fixed in advance (a crash-rate gate, then the lowest
  score), then flown once on untouched test flights.
- The report had a Methods section describing this, but no literature behind it.
- Question: which papers justify each step of that procedure, and which of them can I verify well enough to cite?

## Prompts and decisions (in order)

### 1. Compile the literature, grouped by the question each group answers
Prompt (summarized): find the background reading for each step of the selection procedure, group it by the question it answers,
and say for every entry why it matters to us.

Groups and decisions:
- **Tuning (why and how).** Eimer et al. on tuning hyperparameters and keeping tuning seeds apart from test seeds; Parker-Holder et
  al. on automating RL design choices; Chiang et al. as the closest robotics precedent (reward weights searched, then judged on the
  task metric); Akiba et al. (the software we use); Bergstra et al. 2011 and 2012 (the Parzen-estimator method behind our sampler,
  and random search beating grid search).
- **Several objectives at once.** Ozaki et al. (the exact sampler we use), Deb et al. (the usual baseline), Daulton et al. (noisy
  objectives, as ours are), Zitzler and Thiele (hypervolume, if fronts are compared).
- **One choice from several objectives.** Hayes et al. and Roijers et al. (why a crash rate should stay its own objective), Marler
  and Arora and Das and Dennis (what weights mean, why a weighted sum can miss part of a front), Achiam et al. (safety as a
  constraint, the idea behind the crash-rate gate).
- **Reward design.** Ng et al.: shaping terms can change which policy is optimal, which is why the weights need selecting.
- **Fair evaluation.** Henderson et al., Colas et al., Agarwal et al., and Cawley and Talbot (choosing on validation makes its
  score optimistic, so the final numbers are reported once on a separate test).

Decision: mark each entry "verified" only after checking the publisher, arXiv or DBLP record; mark the rest "check before citing".
Faust et al., Snoek et al., Altman, and Zitzler and Thiele stayed in that second group.

### 2. A table from the professor's objectives to what we can measure
Prompt (summarized): map each objective we were given (no crash, low mission duration, low recovery time, no risky maneuvers,
smooth trajectory) to a per-flight metric.

Decisions:
- No crash is the crash flag, on survivable faults only, and it is the gate.
- Duration and recovery time count a flight that never arrives or never recovers as its full length.
- Risky maneuvers are proxied by the largest tilt, since the simulator has no obstacles; smoothness is the change of the motor
  commands per step. Both limits are stated in the table.

### 3. A reading order for multi-objective Bayesian optimization
Prompt (summarized): pick the papers that explain how the search works and put them in the order to read them.

Decision: what Bayesian optimization is, then how the tree-structured Parzen estimator does it, then the multi-objective version
and the Pareto front, then noise, then picking one point from the front.

### 4. Methods checked against the D1 code
I compared the Methods text with the D1 code line by line and made eight corrections where the text did not match what the code
does.

### 5. Related Work slides for the team deck
Prompt (summarized): turn the literature into a Related Work section.

Result: six slides covering tuning in RL, multi-objective optimization and constraints, rigorous evaluation of RL agents, a
"Literature still to review" slide, and two reference slides with 16 entries and their DOIs. The five content slides were written
with a place in the deck, the slide each follows, and a short speaker note.

Decision: list as "still to review" the papers I had only seen in search results or in others' reference lists (fault-tolerant
control, residual RL, memory policies, end-to-end PPO), so none is cited before it is read.

## Tools
An AI coding assistant.

## How it was tested
- Each entry was checked against the publisher, arXiv, DBLP, PMLR, JMLR or OpenAlex record; entries written from memory carry a
  visible "check before citing".
- Each paper was matched to the step of our procedure it supports, so nothing sits in the list without a use.
- The eight Methods corrections were made by reading the D1 code, not the summary of it.

## Outcome (for reference)
- The literature is grouped into five sets, each tied to a step of the selection procedure.
- Papers marked "verified" were checked against a record; the rest wait for a check before they are cited.
- The reading order and the slides give the team a way to explain the search without reading every paper.
