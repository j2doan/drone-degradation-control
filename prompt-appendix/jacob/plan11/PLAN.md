# Rebuilding the Quarter 2 proposal after advisor feedback

## Summary
Our first Quarter 2 proposal was a study of letting the drone spin to survive large motor failures. After we showed it to
the professor and a robotics PhD student, we were told it was a good start but "boring", and that we should aim higher:
more drone models, more kinds of degradation, a learned model of the drone's own dynamics, and a path toward real
hardware. This stretch rebuilt the proposal around that feedback. It ended with a 19-page LaTeX proposal that uses the
official course template, a precise question, three phases, three plain success criteria, and a feasibility section.

## Where we were
- Quarter 1 was finished: four controllers (D0 the PID, D1 PID plus residual PPO, D2 D1 with a short memory, D3 PPO
  only) on one simulated drone model (ARL Robot 1), one fault type (a sudden loss of 10-50% of one motor's thrust),
  final test D3 3.6% crashes against D1 5.6%, D2 5.2% and the PID 31.0%.
- The first Quarter 2 proposal was about controllers that spin, which was mostly one teammate's work.
- The deadline was a few days away. The schedule and the division of work are a separate deliverable, so the
  proposal itself has neither.

## Prompts and decisions (in order)

### 1. The feedback and the reset
> "We need to stop with the current project proposal. Our team finally got feedback on our proposal, and it was a good
> start, but we were encouraged to be more ambitious, leading us in a completely different direction. Most of our
> teammate's work is basically a side thought now, which is concerning. Please read and help me understand, formulate
> and analyze."

My notes from the two meetings said: keep the controlled setup but make the experimental variable the drone model; the
goal is to move beyond simulation toward real hardware; make the algorithms more advanced, not another reward tweak;
try a dynamics model that predicts what happens next, with an "imagination" step. I also wrote down a plan to check:
run D0 and D3 on several drone models, add overheating, motor winding and stiffness as fault types, retrain D3,
then train a dynamics-model controller (D4) and an imagination variant (D5), and compare.

Decisions: the scope is a world-model layer in simulation, with hardware only as a stretch. One advisor remark I
could not decode, that the 2014 spinning result was "disproved" on real hardware, I treated as an open question for the
advisors. The idea of a language-model controller was dropped; the "agentic layer" means the dynamics model.

### 2. Understand before proposing
> "Compile everything into a summary that we can understand. Don't make a proposal yet."

My team's questions (condensed): why "all the reward is enforced, that is not how machines work" is a criticism, since
RL is based on rewards; which paper "disproves" the 2014 work; and, most important, whether we need to scrap most of
our teammate's work.

Decisions: the spin study stays in the repository only, not in the proposal body or appendix. I did not cite anything I
could not verify, so the paper claim waits for the advisors to name it.

### 3. First rebuild
> "For this new draft: 1. archive spin in this new proposal, 2. check, 3. no time, this was all they gave us."

> "[A teammate] did another experiment ... and said that D3 is just outright better than D1. ... If we are comparing
> multiple airframes, we can't test each one on 3 policies. ... Just keep D3 only, move forward, and test the airframes on
> that only." (condensed)

Decisions: D3 is the baseline; D1 and D2 become context. The proposal has four sections (context, problem
statement, primary output, feasibility), written for a reader with no drone background, and no schedule.

### 4. Making it one goal
> "It is not limited to 'up to 3 motors', I listed a bunch there. The thing I am concerned about with the approach is
> that it is all over the place. ... We need a CLEAR GOAL." (condensed)

> "Ok, I have a plan, because I feel like there are too many variables at once." (followed by my two-phase plan)

Decisions: Phase 0 flies the Quarter 1 controllers on the other drone models, without any training, to show why more
work is needed. Phase 1 is the one controlled experiment: D3, D4 and D5 on the default drone model, all fault types,
same reward and budget, five training runs each, only the controller changes. Phase 2 builds the winner for several
drone models. D5 is a separate arm that is dropped if it is not working by mid-quarter. I kept D2 only as a side branch.
The winner is chosen by validation crash rate, then the other Quarter 1 measures.

### 5. Fact checks I asked for
> "Our PhD student said the physical limit is, I guarantee, because of the ARL airsim that you used. Please double check
> this. Also, get rid of 'spinning'. Fact check 1.3, make sure it aligns with the new plan. For the eval metric, I do want
> to pick the lowest validation, but why crash rate only, not other metrics like Q1? I never saw any mention of revising
> the pipeline to include many different types of degradation. This is huge because we might need to retrain D3 too."
> (condensed)

Decisions: the 49.3% limit comes from the drone's weight and our own 6 N motor cap (the simulated motor allows 10 N), so
it belongs to this drone model and this cap. L50, the fault size where half the flights crash, joined the selection
rule. The proposal now states that the pipeline must be extended to every fault type first, which also means retraining D3.

### 6. Simple, measurable success criteria
> "For the success criteria, keep the lists simple. This looks like too much. Also, as an evaluation metric, should we
> add L50 in there as well?"

> "Redo success criteria. It should be CRITERIA. ... This got worse. There are also random, or poorly justified, almost
> arbitrary numbers now, like a 6% crash rate. How about these: 1. drones successfully trained on new faults, 2. either
> D4 or D5 beats D3, which means it beats the baseline, 3. policies are successfully made on the best drone, or
> something along those lines. This is a rough idea." (condensed)

Decision: three plain criteria with no invented thresholds: the new faults work and the controllers train on them; D4
or D5 has a lower mean crash rate than D3 (one pre-stated exact permutation test); one policy flies several drone
models. I also reordered the authors.

### 7. The D1 versus D3 experiment and the Quarter 1 story
> "The justification for starting this experiment was that in the test results, D3 showed 0% on 'never at B'. This was
> suspicious, as we then realized that it only counted flights that did not crash."

My teammate had not run D2 in the test. We decided to keep D2 for the deadline because it shows proof of work, and to
treat it as a side branch afterwards. The story I asked the proposal to tell: the Quarter 1 test table, the
suspicious number, the experiment (D1 against D3), D3 selected, the L50 chart and the 49.3% limit, the limit coming from
using only one drone model, and the goal of leaving simulation for hardware, which leads into Quarter 2.

Decisions: I had the assistant read the experiment and recompute every number from its flight file (D3 4.02 s against
D1 2.34 s to a crash; 97.2% against 62.8% of surviving flights reaching the target; both tests p = 0.004 with correction).
Because the crash counts of the two groups overlap, the proposal says the result is about how the controllers fail,
not that D3 crashes less near the limit. I kept the names D0 to D3 so they match the Quarter 1 report, kept the PID row
in the results table, and added every metric to that table so the 0.0% is visible. I also corrected my own belief that
D2 was not flown: it was flown as one policy and described, not tested. The experiment and the L50 sweep were added to
the drone repository as records and a README section.

### 8. Rounds of editing
I gave the assistant a numbered list at a time. The ones that changed the content:
- Put the L50 figure right after its paragraph so it does not float to the next page, and mention ARL Robot 1 in the
  explanation of the 49.3% limit.
- Write "we chose these sizes near D3's L50", and show the multiplication behind the 6,000 flights.
- Make the crash rate the evaluation metric explicitly, and fix the Phase 0 output wording.
- Draw one diagram for D3, D4 and D5, not only D4, and put the Phase 0 line first in the compute list.
- Ask whether the limit L* is valid for overheating, winding wear and stiffness as well.

> "My notes said 'stiffness coefficient that you can control in Isaac Sim'. Can you look into this and define it?"

Decisions: the diagram shows all three controllers; D5 follows the advisor's description (one model that predicts
states and motor commands and also acts as the policy). The limit L* holds for the three mechanisms that lower the
maximum thrust. The simulator's literal stiffness setting is a joint spring gain that does not enter the thrust of our
drone models, so I defined stiffness as a motor that resists changes in speed (same maximum thrust, slower response, time
constant tau0 divided by 1 minus L). It is marked as our own definition, to be confirmed with the advisors. There are four
fault types, with the headline crash rate averaged over the three thrust-loss ones.

### 9. Review rounds
I asked for separate reviewer agents to check the proposal: one for critical errors and unclear wording, then a
second pass for critical errors and a format pass (LaTeX errors, page layout, ordering).

Decisions on what they found: fix the claims that went further than the evidence (for example, D2 is "indistinguishable" only
on crash rate, and the 49.3% limit is for a level hover without spinning, which I accepted even though I had asked to drop
spinning); make the Phase 2 check compare against the Phase 0 baselines and against the Phase 1 winner trained alone,
within one standard deviation; use a finer L50 grid, half-point steps from L* minus 3 to L*, which costs no extra flights;
no new data. The format fixes were applied: glossary and risk tables that break across pages, figure placement, and page
references.

### 10. Wording, naming and template rules
- I asked for a global rename for consistency.
- "In definitions, the full name doesn't go in the parenthesis, it should be like 'proximal policy optimization (PPO)',
  and then you can use PPO whenever."
- "Colons are good for introducing a list of items, or a very important statement, but stop using colons so casually."
- "Subsection titles should be formal wording."
- "Make sure the original template rules are still kept. Non-negotiable."
- I asked for placeholder emails in the author block, which I will fill in myself.

Decisions: "drone" means the vehicle, "controller" means D0 to D5, a trained copy is a "training run", and "airframe"
means a drone model. The definitions table moved to the appendix with brief definitions inline where each term first
appears. I checked the rubric page: it prescribes no subsection titles, only the order of context, problem statement and
primary output plus data and compute feasibility, so our titles are our own and formal. The style files are
byte-identical to the template's, and the author block follows the template with placeholder emails.

### 11. The title
> "From Simulation Toward Hardware: Hardening Learned Controllers Against Motor Degradation. Can we make it more
> formal? And stop using colons." / "Is there a better synonym for hardening?"

Decision: "Strengthening Learned Flight Controllers Against Motor Degradation in Preparation for Hardware Deployment".

## Tools
Claude Code (Claude Sonnet 5.5). Reviewer passes were run by separate review agents (Claude Opus 5.5), and the rubric
page was read with a web-fetch agent. The research question, the phase structure and every decision above are mine and
my team's.

## How it was tested
- Every number in the proposal was recomputed from the saved run files (the Quarter 1 final test, the fixed-size
  sweep and the D1 versus D3 experiment), not taken from memory, and compared with the text.
- I built the LaTeX after each round and read the pages: zero overfull boxes, no undefined references, and a 19-page
  result.
- The proposal was reviewed twice for content and once for layout, and I applied the fixes after reading each report.
- I checked the style files against the original template, and checked the drone folder and its final snapshot (backup
  08) against each other (identical).

## Outcome (for reference)
- A 19-page Quarter 2 proposal built on the course template. Its question: does giving a learned controller a model
  of its own drone's dynamics, and letting it imagine ahead inside that model, help it crash less than D3 across
  several kinds of motor degradation, and can the best such controller fly several different airframes?
- Quarter 1 evidence in the proposal: D3 crashes least on the final test (3.6%, not significance-tested); near the
  limit its surviving flights reach the target far more often than D1's (97.2% against 62.8%) and its crashes come later;
  all learned controllers stop working near 48.4% thrust loss against a 49.3% limit for this drone model and cap.
- Open: the author emails and the mentor's name are placeholders; the stiffness definition and the exact D5 design
  need confirming with the advisors; the schedule, division of work and elevator pitch are separate deliverables.
