# Integrating D2 and D3, the final test, and backups 06-08

## Summary
These days were for putting the finished D2 and D3 work into the single `drone/` pipeline, with the same seeds, simulators and metrics as D0 and D1. We then replaced the old, no-longer-blind test set with a new final test, settled the open question about how D3's reward values were chosen, and cut the three milestone backups (06, 07, 08) as clean snapshots.

## Where we were
- D0 and D1 already flew from `drone/` in Isaac Sim and MuJoCo, with a backup of the D1 state.
- The D2 teammate and the D3 teammate each had finished work (training data, policies, evaluation code) in the team's shared scratch repo. Their code had been edited independently, including in the same batch-flying script.
- The Q1 deadline was close, and a plan for preparing for quarter 2 was waiting until integration was done.

## Prompts and decisions (in order)

### 1. Integrate D2 and D3
> "Ok, it is now time for integrating D2 and D3. We talked briefly about it last time. I pulled from the shared repo, and D2 and D3 should be FINALIZED and done. Their training data are in the team folder. If they are missing something, please let me know. They claim that everything should be there, and if it's not, then it is most likely they don't have it. This is our next urgent task, a deadline is coming up. ... Let's get the integration done first. Plan and ask me questions."

Decision: integration first, quarter-2 preparation afterwards. The AI planned and asked questions before building.

### 2. Questions from my advisors
> "While it works, answer a couple of questions (when I gave my presentation to my advisors, they asked these): 1. in D0 observations and control, why is it collecting spin rate data? ... 2. the two objectives gate + weighted sum and MOTPE was a fantastic idea. However, one of the PhD students was confused on this methodology decision, giving feedback saying 'instead of MOTPE directly, you can use rewards based on normalized error estimates, along with domain randomization. That should make things simpler and better too.' What do you think of this?"

Decision: the AI answered in chat. I later told it, "[the D3 teammate's] answer: 'I haven't messed around with rewards at all'". I added that we would not change the reward methodology now because it would take too long before the Q1 deadline.

### 3. Outdated archive, cleanup
> "By the way, the zip file is OUTDATED work of his, from a couple of days ago. It was just sent so you could have the training data. Aside from the unpushable training data, his latest work should be in the shared repo."

> "Scratch runs, pycache, and [the D2 teammate's] .zip file need to get deleted. HOWEVER, [the D3 teammate's] zip file is ginormous. Can we just extract the relevant information out of there and put it in a folder for his work here?"

Decision: delete the scratch runs, caches and the D2 archive. Extract only the relevant D3 runs from the large archive. I deleted that archive myself afterwards and asked the AI to check.

### 4. README wording
> "Surely there must be some reason why those 2 hand edits were done. Check the shared repo again for the living markdown files. We also don't need to explicitly say 'no time for reward searching because of the deadline' in the README. That is not a clean deliverable; there should be no references to capstone-related logistics. Bad excuse."

Decision: the README gets no deadline or course-logistics wording. It states the method and what was done, not why time was short.

### 5. Slide edits
> "For the slides: 1. on D2, add a comparison between D0, D1, D2 (flight comparison on an identical fault). 2. likewise for D3, add the D2 plot image into the identical seed comparison. 3. get rid of the limitation '4 not fully checked' on D2. 4. for the reward weights on D3, get rid of 'Reward weights, set by hand and not searched; two settings tried, the second kept'. 5. replace the caption ... with the reasoning behind each reward change that differs from D1. 6. on D3 validation results, get rid of 'D2 and D3 recomputed from the validation flights of all five runs'. 7. on the D3 test results slide, get rid of 'Test seeds flown once per training; first flown on another machine, reproduced here'. 8. for limitations of D3, get rid of #2, and rephrase #4: talk about the reward search being the same, with only a couple of hand-picked rewards (that have justifications); needs exploring. 9. get rid of the 'D2 and D3 in the shared pipeline' slide."

Decision: all nine edits requested as listed.

### 6. Test set: forget 301+, re-fly only
> "Then run the Isaac flights of the test seeds. Again, I do not count [the D3 teammate's] word that he flew on the test seeds. But if it is truly needed, then we can start finding the test seeds from 1000+. DISCUSS with me about this first before we do."

The AI proposed a new test set. My reply:
> "1. Yes, that is what I was thinking. We can just forget about the 301+ seeds as 'test'. 1.5. I'm still confused on the D3 validation table in the slides, with 'shipped' and 'best of 5'. I thought it was supposed to follow the D1 and D2 validation setup, so what are these extra rows? 2. What are the advantages and disadvantages of this? Why did you suggest this? Will it be consistent? Is this what we have been doing so far? 3. Dropped. To be forgotten. 4. Not yet."

> "Overall, I feel like there is just some lingering problem with the way D3 was made, but I can't quite put my finger on it. Is it the methodology, the way it was validated, the test set, or something else? Why does D2 not have this problem?"

> "Just making sure: we are only rerunning the test set, right? There is no retraining that we need to do? I saw a glimpse of an 8-9 hour long job."

Decision: the 301+ seeds stop being called "test". The new final test is seeds 1000-1049 plus 50 severe seeds, disjoint from training and validation. There is no retraining, only flying the frozen policies on the new set. I wrote "I accept and approve of the plan", then "continue" and "go".

### 7. The D3 teammate's account of provenance
> "I told [the D3 teammate] my concerns: 1. my agent insists that there is no recorded code version, and the shipped config lacks settings. D2's runs are rebuildable from one command, which makes things inconsistent. Yes, I searched your ENTIRE repo, like 3 times. 2. my agent also says that those 2 hand-picked rewards have very iffy reasoning. 3. apparently you ran it on the test set, so it's not a blind set anymore. I am rerunning it right now."

His reply, which I forwarded, said he only ever ran D3 on the test set once, and that the older "standard rsl_rl" update performed much worse than his own PPO, so he did not use it. I answered that we lacked the exact data files, so the flights had to be redone, and asked whether the "blind" point was correct. I also asked what the six extra settings were, then decided:
> "The reason these are not included is because these are exclusively rsl_rl settings. They should be IRRELEVANT. We don't want to reproduce those previous ones, just the current working one. OR, if needed, we can just ignore, disregard, and omit them from our drone/ build altogether."

> "For now, do 1, until [the D3 teammate] gets back to me."

Decision: the rsl_rl comparison does not belong in the shipped D3; the README lists only the settings the shipped D3 actually trained with. I do not count his word as a blind test, which is why the new test set is flown here.

### 8. Who chose the reward values
(After his reply, which reached me on 22 November but was handled late.)
> "Please elaborate the 'Who chose the reward values' dilemma. I believe Claude did not choose the reward values directly, [the D3 teammate] had to manually approve of it. So this could be reasoned as 'I manually selected these values to test, with the help of an agent.'"

> "Now, make the plan, but before you do so, outline to me what the problems are now and how we can fix them?"

My answers: correct the wording, rerun on the new test set and use those numbers instead, and handle the open items ourselves (no further questions to the teammate, who had approved them). I wanted a short statement for the README, not exact session messages:

> "This drone/ repo is a DELIVERABLE only, not a full audit. A short statement is valid enough: With the help of an agent, it brainstormed and proposed these D3 reward changes that we manually reviewed and selected: a cost on changing the motor commands in place of D1's correction-size term (-0.05 at first, later -0.2); a heavier tilt weight (-0.5852 to -3.0); ending a training flight when the drone is 3 m from its target."

Decision: the statement stays short. I asked what the code hashes were for, and noted that hashes for outdated builds should be ignored. Reproducibility matters for D1 and D2; for D3 the README states the recovered settings.

### 9. Backups: order and scope
> "1. Yes, because I assume we had empty D2 and D3 folders once D1 was finished, in backup 06. 2. Polish the current integrated state first, then make the current one 08. I will be manually checking 07 and 08 myself, before we need to proceed to 09 (if needed). 3. Yes, keep the full data in each backup. However, remember to .gitignore appropriate large files (e.g. data) at the end, because each drone backup is a 'commit' that will need to be pushed. Refer to the other backup 05 if needed. 4. Yes. Archive the unused images though. 5. Yes. And as a note, we will soon be working on cleaning up OUR PLAN.mds, and updating our AI usage markdown for the deliverable."

Decision: keep full data in every backup, git-ignore it at the end, archive unused images.

### 10. Slide statements and gaps
> "Some notes: the value -3.0 is not otherwise justified; 3 m training end: without a controller a drone is otherwise free to fly away (training only; 3 m not varied). We do not need the 1st statement. That disclaimer is overkill for a slide. What is the second statement for? I don't like the wording '3 m not verified'. ... The purpose of this statement is unclear, and the current wording 'unverified' puts us down."

Decision: use only the statements as I phrased them, with no disclaimer wording. Also:
> "Get rid of the 'Next Steps' slides. Not needed for this presentation. Could you maybe add a slide explaining the policy used? I just see the line graph of training iterations vs crash rate, and someone might be confused on what exactly went through training. Like you could make a diagram of reward weights -> something -> output?"

> "Gaps: 1. I agree. Nothing should mention seeds 301-559 anymore. Too much unnecessary effort to report it (it adds no value). Keep it under the table, and report the actual test seeds used now. 2. DON'T work on 09 yet, until 07 and 08 are done. ALSO, we need to run the Isaac test flights, if those haven't been done yet. 3. Get rid of stale docs. 4. You can clean up the scratch folder; those were for another project. 5. YES. Please do, for backup 08 at least. Basically, I want my commits to show that I only ran the Isaac final test seed flights once ALL 3 drones are in."

I answered "yes" to its follow-ups. On the Isaac flights:
> "Only run them once 08 is frozen, just in case some other change makes the test flight RNG unreproducible. Let me know when you get to that step. I am also assuming that 07 would be done by then."

Decision: the Isaac flights wait until backup 08 is frozen. Then:
> "I approve. Start it. By the way, 07 should be named d2-built and 08 should be named d3-built, and 06 should be named d1-built."

### 11. Last cleanup rounds
Short replies to the AI's finding lists, 28 November: "yes, change it" / "yes, fix it", and then:
> "1. Yes, 06, 07 and 08 should have NO mention of the old test set 301-350+."

I asked what the slides said after one proposal, then agreed. I approved the AI looking at model.pt versus policy.pt and clearing the live caches, and asked for "anything else that needs critical attention; if it is a minor thing, let me know, but I would suggest leaving it alone for now if the fix is a hassle." Last:
> "1. Yes, fix. ALL data should be .gitignored, so that wording needs to be clear. But the README.md should say the structure of it (as it is right now). 2. Yes, fix the leftover .gitkeep."

Decision: all data is git-ignored, and the README still describes its layout. Minor items are left alone unless the fix is cheap.

## Tools
Claude Code (Claude Opus 5.5 as manager; Claude Sonnet 5.5 as parallel workers).

## How it was tested
- All simulation-free tests pass: the existing ones, the new ones and the extended ones.
- D0 and D1 flights were byte-identical before and after the merge; the old and new batched simulator are bit-identical in residual mode.
- The D2 and D3 validation flights reproduced the numbers the D2 and D3 authors reported.
- Isaac versus MuJoCo on seeds 0-10 gave the same crash outcomes (seed 8 only); each shipped policy gives the same output in both Python environments.
- The new test protocol was written before flying; policies were frozen and each flown once (100 flights per policy, MuJoCo). Isaac was then flown once on the same 100 seeds with the shipped models, as a cross-check; it is not bit-reproducible, so that is one draw.
- Each backup was checked as a clean snapshot, and the sample run's code hashes were checked against the matching version.

## Outcome (for reference)
- D2 and D3 are integrated into one pipeline with the same seeds, simulators and metrics. Shipped policies: D1 model 22 rep 1, D2 k=4 rep 1, D3 seed 2. D2 and D3 are opt-in flags, so a plain batch still flies D0 and D1.
- Final test (seeds 1000-1049 plus 50 severe seeds, flown once, no retraining), crash rate: D0 31.0%, D1 5.6%, D2 5.2%, D3 3.6%. D1 and D2 are indistinguishable; D3 is lower by about 2 points than D1 on one shared set of 100 seeds, which is suggestive and not a significance test. The Isaac cross-check on the shipped models gave 31.0%, 3.0%, 3.0%, 3.0%.
- The old 301-559 set is no longer called test and is not mentioned in the shipped READMEs.
- D3's reward values were agent-proposed and manually approved; this became a short AI-use statement for the README. There is no recorded code version for the original D3 trainings; the README lists the settings the shipped D3 trained with.
- Backups 06 (D1), 07 (D0-D2) and 08 (D0-D3, the final snapshot) are each a clean snapshot, named d1-built, d2-built and d3-built. No 09 was made. Data is git-ignored, and the README describes its structure.
- Gap: this record does not cover everything done in the work session; the slide-deck edits and some intermediate AI questions and answers are only summarized.
