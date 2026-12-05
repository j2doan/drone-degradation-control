# Writing the report

## Summary
I wrote the report on how four drones (a PID, a PID with a residual PPO correction, the same with memory, and PPO alone) fly
through a sudden thrust loss in one motor. I drafted the introduction and related work first, then Methods, Results, Discussion
and Conclusion as the teammates' results arrived, built the bibliography, and corrected the whole report onto the team's final
pipeline. Every number in it was taken from a teammate's result file, not computed by me. The report is now with the team for
review.

## Where we were
- The experiments belong to the rest of the team; my part is the written report and the literature behind it.
- An early draft of the introduction, related work, abstract and observation table existed from the first checkpoint, written when
  the observation had 26 values and only the PID had flown.
- The drones, the selection procedure and the final test did not exist yet, so Methods, Results and the Discussion could not be
  written.
- Question: what can the report claim, and what must it leave out?

## Prompts and decisions (in order)

### 1. Introduction and related work
Prompt (summarized): read the five core papers and position the work against them.

Decisions:
- Read Chen et al., Kim et al., Sharma et al., Sun et al. and Mueller and D'Andrea, each in full or as abstract plus summary.
- The report cannot say that nobody uses history, that PPO is new, or that little work uses onboard-only data, because the papers
  above do each of these. It can claim a controlled comparison of four controllers on identical flights.
- Attribute the IMU spin-rate limit to Ke et al. through Chen et al., not to Mueller and D'Andrea, and say Chen's policy sits
  beneath a PID-based controller.

### 2. Methods checked against the D1 code
Prompt (summarized): check the Methods text against the D1 code.

Result: eight fixes where the text did not match what the code does.

### 3. Results from the teammates' write-ups
Prompt (summarized): draft Results from the three teammates' write-ups, using only numbers that are in their result files.

Decisions: report each drone from its own write-up, keep validation and test separate, and mark anything not yet run with a
visible placeholder.

### 4. Rebuild after an overwrite
The report file was accidentally overwritten. I rebuilt it from the backup and my notes, and kept a dated backup copy from then on.
The Results were rewritten for the final test set, and the Discussion was drafted with figure ideas left as comments.

### 5. The bibliography
Prompt (summarized): build the bibliography for every citation in the text.

Result: 21 entries added, each checked against OpenAlex, arXiv, PMLR or JMLR, with the 6 existing entries left untouched; 27
entries in all, with every cited key present. Page numbers that were not available for two NeurIPS papers were left out rather
than guessed.

### 6. Correcting the report onto the final pipeline
Prompt (summarized): bring every section in line with the team's final pipeline.

Decisions:
- 23 inputs for every drone (92 for D2), three seed sets, and the Methods fixes re-applied.
- Paragraphs for D2 and D3, the Isaac cross-check, and a disclosure that the selection used two gates, the second added after D1's
  held-out flights.
- The earlier held-out set is called "held-out"; the seeds flown once are the "final test".
- The reward is written as an inner product, r_t = **w**ᵀ**φ**_t.

### 7. Discussion and Conclusion
Prompt (summarized): draft the Discussion and the Conclusion.

Decisions:
- Seven Discussion subsections: a hand-tuned PID is enough for small faults; why every learned controller stops near 48% (level
  hover ends at 49.3%, and about 49.1% with motor spin-up); what memory buys; what removing the PID changes; evaluation and
  selection; limitations; future work.
- Crash rates rise from validation to the final test. Part of this is selection and part is harder faults: D0, which was never
  selected, also rose.
- The Conclusion recaps, answers the three questions, restates the 49.3% limit, and ends with one short pointer to the follow-up
  question.

### 8. What was left open for review
I listed what I could not settle alone, so the team could decide it in review:
- wording to correct ("well-tuned" against "hand-tuned" PID, and the claim that damaged drones in related studies can still hover);
- an abstract results sentence and the Table 1 row for the angular velocity;
- one standard-deviation convention, since two were in use;
- whether anyone will run input-removal ablations;
- a survival-cliff figure and a final-test bar chart;
- the missing disclosure file the report links to.

## Tools
An AI coding assistant.

## How it was tested
- A script checked that every cited key is in the bibliography and every cross-reference has a label.
- Each bibliography entry was checked against its publisher, arXiv, PMLR, JMLR or OpenAlex record.
- Methods was checked line by line against the D1 code, and the report against the final pipeline's documentation.
- Each number was matched to a teammate's result file; where two sources used different conventions, I listed it instead of
  choosing one.

## Outcome (for reference)
- Every section has a full draft on the final pipeline, with 27 bibliography entries and no missing keys or labels.
- Final test crash rates in the report: D0 31.0%, D1 5.6%, D2 5.2% and D3 3.6%, with no significance test between the learned
  drones.
- The report's claims are limited to a controlled comparison, the 35% loss where a hand-tuned PID stops being enough, and learned
  controllers failing within about one point of the 49.3% limit.
- The report is with the team for review; the open items in step 8 remain to be settled there.
