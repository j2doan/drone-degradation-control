# Finishing the Q1 deliverables: slides, Isaac cross-check, repo housekeeping

## Summary
This stretch was for closing out the Q1 deliverables. I moved the slides into editable `.pptx` files so I could fix
details myself, reviewed and simplified the Q1 deck, had the four shipped drones flown once more in Isaac Sim as a
cross-check of the MuJoCo final test, and then worked through the repo housekeeping list so the code base was ready
to hand in.

## Where we were
- D0 to D3 were integrated, trained and selected, and the final test had been run in MuJoCo.
- The Q1 and Q2 decks existed only as LaTeX, so every small fix meant editing and recompiling.
- Milestone backups 06, 07 and 08 of `drone/` existed or were being prepared; I handle the commits for them myself.
- The Q1 pipeline-evolution slides (before Drone 1) were drafted; I then edited them in the `.pptx`.

## Prompts and decisions (in order)

### 1. Editable slides (11-27)
> "While I review, can you make a .pptx slideshow of both the Q1 deck and the Q2 proposal? I am tired of telling you
> manual fixes for niche things, and I do not want to mess up the LaTeX and recompile each time. I would rather have
> a .pptx where I can adjust things myself, and then you can copy it to the LaTeX."

Decision: the `.pptx` is the reference and final version; the LaTeX is a port of it. I do not use speaker notes, so
anything written there is ignored.

### 2. Pipeline-evolution slide review (11-28)
> "I edited the slides for the Q1 deck, specifically the pipeline evolution section. Please review the .pptx, fix it
> up (DO NOT CHANGE THE DESIGN, especially on the research question slide), and then fill in any missing info (e.g.
> the ellipses)."

Decision: keep my design; only fix errors and fill gaps.

### 3. Isaac final test flights
> "While I work on these slides, I have downtime. Can you run the 2-3 hour job of the FINAL selected models D0 D1 D2
> D3 on Isaac? Confirm with me one more time before I give my approval."

> "Yes, start the 4-run Isaac final test flights. Run once. The one where it's about 33 minutes per run, so about 2.2
> hours for all four. Give me progress updates as each drone finishes, or if any issues arise."

Decision: I approved this only after a second confirmation, with one flight batch per shipped model and no
retraining. (I wrote "training" in the first message, but what was run was the final test flights.) After the runs
finished I said "yes, do steps 1-4"; the step list itself is not in my saved prompts, so I cannot reproduce it.

### 4. Show both simulators
> "Yes, show both MuJoCo and Isaac results in the results and README. Those discrepancies are important."

Decision: the README and the results file report MuJoCo and Isaac side by side, not just one of them.

### 5. Slide redesign and simplification (11-28)
> "For the research question (slide 3), I LIKE THE CURRENT DESIGN, however, it feels like there are too many parts.
> Can you take a look at the current slide, take a picture or something, and then recreate it? Maybe I did not
> center everything perfectly."

> "For the curved trajectories slide, can you add the little diagram below it, similar to the fault injection and
> initial startup slides? Having just the problem and solution feels empty. Also, change the fault injection diagram
> a bit more. It feels too vague. The initial setup slide is perfect; I want something like that."

> "Review the info in the fault model and baseline controller slide. See if it is correct. ... Basically, review
> everything before Drone 1 again."

> "As for the research question page, do you see how the diagram is made up of many elements? But it's not grouped
> like other slide diagrams. Can you fix that? If needed, you can take screenshots of the slide and use them to fix
> it."

> "MUCH BETTER. However, 1 issue: the wording might seem good to us, but it is too complicated. The intended audience
> is college-educated people with little to no background in drones. That was what I was originally aiming for in my
> previous wording. The design is GOOD, but can you simplify the wording?"

Decisions: recreate and group the research-question diagram so it behaves like the other diagrams; add a small
diagram to the curved-trajectories slide and make the fault-injection diagram more concrete, in the style of the
initial-setup slide; keep every design and simplify only the wording for readers with no drone background.

### 6. README fault-onset fix (11-28)
> The README line about the fault onset ("between 3 s and 1 s before arrival") does not match the code. [The AI
> asked:] "Do you want it fixed in live and 08?" "Yes, fix it."

Decision: fix the sentence in the live README and in backup 08. (Per the notes, 06 and 07 got the same corrected
sentence later, so all four READMEs agree.)

### 7. Review of the Drone 1 to Drone 3 slides
> "I went through D1, D2 and D3, all those slides. I edited some of the slide titles to be simpler. I also
> reorganized elements on each slide to be more 'centered' to a human eye. Please review. Also, go through the
> entire deck (except the literature review) and see if the information and diagrams are correct. I caught some
> errors on my end, like D1 running the 'test set' when it should have been a validation. I think I fixed it. Again,
> look for ANY errors, review my work, and center it."

> "Again, ignore the speaker notes. I do not use them. As for the 5 things that are clearly wrong, fix them. As for
> 6-13, fix them as well."

> "Just the must-fix list, then apply it once the text fixes land. Remember, the pipeline evolution slides are
> good."

Decisions: fix the five clear errors and items 6 to 13 from the review list (the lists themselves are not in my
saved prompts); leave the pipeline-evolution slides alone. I also wanted voluntary information removed from the
slides, for example where training ran; I do not have the exact wording of that request, only the decision.

### 8. Validation vs final-test slides (11-28)
> "Can we replace the 'final test results' on D1 and D2 with the validation results? Also, the 'final test results'
> slide on D3 needs more of an impact. The small 'now that each drone is selected, we can run the final test' is not
> good enough. It needs to have a giant takeaway. We can also get rid of 'current status across drones', which is
> redundant. OR, we can move the test set AFTER D3's limitations. What do you think?"

> "Yes, go ahead with the basis."

Decisions: D1 and D2 show validation results (the final test belongs to the end); D3's final-test slide gets a giant
takeaway; the redundant status slide is deleted rather than moved. The Isaac cross-check became a new slide placed
right after the final test. (The request to add it is not in my saved prompts; the notes record it as done.)

### 9. Housekeeping list (11-28)
> "OK, the presentation looks GOOD now, on both .pptx. Now, what are the housekeeping items left?
> 1. Integrate D2 and D3. Is it COMPLETELY done?
> 2. Are the 06, 07 and 08 backups done? Including the Isaac Sim test flights on 08? Note, if 08 is PERFECT, and
> that drone/ is ready to go as a deliverable as it is, then we probably don't need 09.
> 3. Are the slides done (.pptx)? Is there ANYTHING else needed to add (besides the literature review)?
> 4. .pptx -> LaTeX.
> TODO (soon, probably not today): 5. clean up the PLAN files (and collect the PLAN files from the rest of the team). 6. update anything
> else (like the AI-use record).
> Am I missing anything? Anything CRITICAL/URGENT/IMMEDIATE? I want to get action items 1-4 done before the next
> steps."

Decision: finish items 1 to 4 first; items 5 and 6 wait. I decided that if backup 08 is complete and `drone/` is
ready as it stands, there is no backup 09.

### 10. Code-base housekeeping answers (11-30)
> "OK, I got that covered. Now let us continue with housekeeping. What else needs to be done, code-base wise? Nothing
> for quarter 2 yet. My immediate priority is to get one of the Q1 deliverables done, which is the code-base repo."

I then answered the AI's numbered list. The list itself is not saved, so only my answers are recorded:
> "1. Yes, fix. 2. I will handle the commits with the backups. As long as 06, 07 and 08 are ready to go, do not
> worry about that. 3. Yes. 4. That's fine. 5. Archive all, except for the overnight image; put that in a notes
> folder. 6. You can fix that typo in the pptx and tex. 7. OK. 8. Why do we need to run this? I thought all the test
> flights and Isaac flights were already run?"

Decisions: stale build files and the old root README were archived rather than deleted (the unused image moved to
a notes folder); the slide-title typo was fixed in both the `.pptx` and the LaTeX; the AI's optional re-runs of old
tests were not needed, since the flights had already been run. I handle the backup commits myself.

### 11. Sample run next to the code (11-30)
> "Fine, add it so `sample_run/` is next to `drone`. Do it for backups 06, 07 and 08, and make SURE the README is
> correct on all 3."

Decision: the sample run already sat inside `drone/` as `drone/sample_run/` in the live folder and in backups 06, 07
and 08, and each README already pointed to it there. Nothing had to be added beside `drone/`; the check confirmed that
every link resolves in all three READMEs, so the placement stayed as it was.

## Tools
Claude Code (Claude Opus 5.5 as manager; Claude Sonnet 5.5 as parallel workers)

## How it was tested
- The Isaac final test was flown once for the four shipped models: D0, D1 model 22 rep 1, D2 k=4 rep 1 and D3 seed
  2, with 100 flights each. Isaac is not bit-reproducible, so this is one draw.
- I looked at the slides after each change; screenshots were used to check the recreated research-question diagram.
- `drone/sample_run/` was checked in backups 06, 07 and 08: every README link resolves and the manifest hashes
  match each backup's code.
- The LaTeX pages were compared to the slides (page k = slide k).

## Outcome (for reference)
- Isaac crash rates for D0 / D1 / D2 / D3 were 31.0 / 3.0 / 3.0 / 3.0 percent, against 31.0 / 4.0 / 3.0 / 3.0 in
  MuJoCo. The README and results show both side by side.
- The Q1 deck is 67 slides and the Q2 deck is 6 slides as `.pptx` files I edited myself, then ported word for word to
  LaTeX (page k = slide k). The Isaac cross-check slide was added to Q1.
- The root README was replaced by a short one, stale build files were archived, and a slide typo was fixed.
- `drone/sample_run/` was kept inside `drone/` and checked in backups 06 to 08. There is no backup 09.
- Still open: the AI-use record, the paper, and the Q2 plan.
