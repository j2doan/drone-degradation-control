# Weekly-meeting presentation on the pipeline and D1

## Summary
With the D1 checkpoint done, the goal was a short live presentation (10-15 minutes, on a laptop) at the weekly meeting
for teammates, the professor, and another team. It explains how the pipeline was built and how D1 was built. The
request asked for diagrams, pictures, tables and graphs rather than paragraphs, and then went through several rounds of
slide-by-slide edits.

## Where we were
- The D1 checkpoint was finished: the baseline pipeline, the fault model, the residual-PPO drone D1, the reward search
  and the test-set results.
- Nothing had been presented yet.

## Prompts and decisions (in order)

### 1. The request
> "Now that the D1 checkpoint is done, I want to make a quick presentation about my pipeline and how I built D1. This
> should be a quick 10-15 minute live presentation on my laptop at a weekly meeting for my teammates, professor, and
> other team."

> "For these slides, I want you to focus more on making diagrams, pictures, visual representations, tables, and graphs,
> rather than paragraphs of word vomit. Granted, you can make short explanations, I understand some of these slides
> will absolutely need some, but don't overdo it. Review my slide process. Am I missing anything?"

No live simulator run: if motion is wanted, a short pre-recorded MuJoCo flight.

### 2. Proposed slide order (about 25 slides, 15-20 minutes)
Each bullet is one slide.

Intro
1. Title slide.
2. The question: one motor suddenly loses thrust mid-flight. Can a learned controller still fly A to B safely? A crash
   is an automatic fail. (Picture: drone, one motor marked damaged.)
3. The four drones: D0 baseline plus D1-D3 (a table like the README), with who builds which.

Pipeline

4. Pipeline evolution, as a timeline (simple to complex; one milestone per problem and fix):
   - how do you even load Isaac Lab: THINK SIMPLE, a 3-script pipeline (inspect, fly one, fly a batch)
   - need a baseline drone: D0, our own PID (why not Isaac's Lee controller: no integral term, tied to Isaac)
   - need faults: a fault script
   - the fault did not damage the motor itself: a motor-output fault (the motor's maximum really drops)
   - drones fly too straight: random curved paths
   - data output too messy, one flight at a time: batches and organized data folders
   - teammates without an NVIDIA GPU: a MuJoCo backend (same scripts, `--sim mujoco`)
5. Faults in detail: what is randomized and why (which motor, 10-50% loss, onset 3 s to 1 s before B, at least 10 s
   after the fault, sensor noise; one seed is one flight, identical for every drone).
6. Survivable vs unsurvivable: hovering is physically possible up to about 49% loss; crash rates are counted on
   survivable faults only.
7. How to read a flight figure (distance to B, altitude, asked vs delivered thrust; one D0 crash example).
8. Current pipeline (the checkpoint deliverable): folder structure diagram, data layout per drone.

D1

9. What "residual" means: a diagram of the thrust chain (PID gives 4 thrusts, plus a bounded PPO correction, then the
   cap, the motor, the fault, and physics).
10. What the policy sees and does: the 23 inputs at each step (never the fault), giving a correction per motor.
11. Training: off-the-shelf PPO (rsl_rl, Isaac Lab's RL library) in a batched simulator (4096 drones at once in plain
    PyTorch, about 5 minutes per training); training flights use seeds of 1,000,000 and up.
12. The reward: the 7 terms, how the baseline weights were scaled (+1 per step alive, penalties as fractions of it, a
    crash equal to 2 s of being alive), and the search range of each (log-uniform magnitudes).
13. Train / validation / test split and seeds (a seed-split diagram).
14. Evaluation metrics, mapped to the professor's objectives (no crash, mission duration, recovery, risky maneuvers
    measured as tilt, smoothness).
15. Two objectives, not one sum: crash rate stays separate; the score S is the equal-weighted mean of 4 metrics
    relative to the baseline reward (S = 1).
16. Options considered: forward selection and best-subset (they choose which terms to include, not continuous
    weights; best-subset of 7 terms is 128 combinations x 5 min x several repetitions), rejected.
17. MOTPE: how it works, with a simple example (split the tried weights into good and bad, sample near the good ones;
    two objectives give a Pareto front).
18. Selection rule: confirm the Pareto front with 5 repetitions, gate on crash rate at most 2%, take the lowest S,
    then a sensitivity check.
19. The overnight run: 32 trials, a Pareto scatter (an image from the saved selection figures).
20. Sim checks: (a) the batched training simulator against MuJoCo and Isaac; (b) D1 flown in Isaac vs MuJoCo gives
    the same outcomes.

Results

21. Test-set results: D0 vs D1 table (crash rate, time to B, recovery, altitude lost, tilt, jitter).
22. The same fault, D0 vs D1 (the seed 5 figure pair: D0 crashes, D1 recovers).
23. Honest caveats: trade-offs (more tilt, busier motors), seed 1 (D1 survives but does not reach B), and the
    validation-to-test gap (1.8% to 8.4%, expected after selecting on validation).
24. Next steps: D2 and D3 (two teammates) on the same seeds and metrics; limitations (no obstacles, so tilt stands in
    for risky maneuvers).
25. Questions.

### 3. First round of edits (slide number: change)
> 3. "Add the actual question. Also add the keyword 'suddenly' loses 10-50%. Perhaps you could draw a 2D
> representation of the drone flying from A to B on the slide. Highlight the fault motor. For example, step 1 it flies
> fine, step 2 a motor fails (highlight), and then step 3 show it crashing and show an alternative solution of it
> stabilizing."

> 4. "Get rid of owner and status."

> 5. "Too cluttered. You can split this out into multiple (7) slides with pictures describing the problem. The
> pictures are the same from the previous slide, but with a slight change. For example, for Isaac Lab loading
> difficulties, you could just make a red + green path from A to B with a very straight drone."
> - PID: "make the drone more realistic + add a label tag on it (PID). Say why we picked PID, because using the Isaac
>   Lab Lee controller may not be MuJoCo compatible, or vice versa with other controllers. Better to make one from
>   scratch we can all use."
> - Faults: "add a fault, like an X damaging the drone mid-flight."
> - Fault motor: "show the motor damage directly, highlight a motor."
> - Flight too straight: "curve A to B path."
> - Batches: "make multiple copies of the drone flights, like A LOT."
> - MuJoCo backend: "show checkmark on two laptops."

> 7. "Label WHERE we set the fault at. Also label a DEFINITION of what entails a randomized fault. The content is
> there though, just label it."

> 8. "Get rid of D1 for now. But keep this comparison slide in mind, we will reuse it later."

> 10. "Kind of confusing. I would better structure this as a folder nested structure to explain the drone/ architecture.
> We are all coders, we understand it better. If you want to explain HOW the pipeline works, you can add another slide
> after it and show how it works (e.g. end-to-end, from the command line to the image output)."

> 13. "Add a slide before this to show the sensory info that D0 sees. Or, rather, I think an explanation of how D0 works
> is in order to explain how D1 works. Maybe that can go in the pipeline section? Or not. Regardless, it should be
> before D1."

> 14. "The box on the left makes no sense. I would just delete it; the 4096, 5 min, 1 mil, PPO, Sim, and Checked make
> sense."

> 15. "You could make a box labeled rsl_rl, and then the chart pointed to that box, showing that rewards are just
> CONFIGURATIONS that we need to manually set. Do not reveal selected yet, just the baseline. You can also add this
> to another slide after, but EXPLAIN how you chose the baseline weights. They cannot be interpreted as random.
> Someone will question why +1 vs -200. Also, explain the LOG scale choice. Why that range that we need to
> investigate? This is crucial."

> 16. "I think this could be better represented as dots (seeds) in 4 batches: 1-50 (colored dots), 51-300 (gray dots,
> the specific seed dots that were selected are colored), 301-350 (different colored dots), 351+ (same deal as the
> validation set), and then ellipses, and then 1 mil+ for training. Need to mention why we picked those for severe.
> They happened to be the first 50 severe seeds for that set after we picked the first normal 1-50 or 301-350."

> 17. "Get rid of the red highlight. Maybe put a star next to no crash to show that it is the most important out of the
> 5, but we need to account for them all."

> 19. "For 2^7, need to clarify that 2 is the EASIEST example, because those are discrete values. Also need to show a
> demonstration of what 'discrete' reward options look like. Perhaps you can show a list?"

> 20. "You never defined what the Pareto front is in this case. What ARE the two objectives? The picture is also
> confusing. What is the gray dotted line and the green line? Are they models? Distributions? And then a 'try next'
> star on top? It makes no sense."

> 22. "Get rid of the words on the right. Also, I think the graph is hard to see because of the outliers. Otherwise, it
> just looks like a random bunch of clusters at the bottom left corner with black and red lines and a star."

> 23. "Show a box representing a drone (e.g. D0, D1, D2, or D3) and then two arrows pointing to Isaac Sim and MuJoCo and
> passing. Show the 10 flights are identical."

> 25. "Show the final reward parameters on a slide before. On this current slide, make the blue highlight consistent.
> Don't make gray highlight, even if it's worse. Blue = this one is the best in this column."

> 28. "Next steps slide unnecessary, can delete."

> 29. "Questions slide unnecessary, can delete."

> "Also, pay attention to the positioning of each content in the slides. It should be centered vertically between the
> bottom of the page and the bottom of the blue top bar, not the bottom of the page and the top of the page. Doing it
> as the latter, and then adding the blue bar, makes it look vertically uncentered."

### 4. Second round of edits
> 3. "The drone pictures are squished. You can reduce the size of text if needed."

> 4. "No need to highlight blue on anything."

> 10. "The actual vs ideal makes no sense. Get rid of it on this slide, but repurpose it for the next slide."

> 11. "Make a bunch of curved green lines from A to B, and then a bunch of simulated red lines from A to B. This
> represents 'batch' flights of CURVED runs."

> 12. "Whole thing is not centered."

> 13. "Add an arrow or something similar from the fault onset window to the 5 boxes. Right now, it looks very cluttered
> and messy. Either separate the two concepts (where and what) or connect them somehow."

> 16. "Can you demonstrate this as code structure, like with the right angle lines and Ts, showing folder nests? Slashes
> do not work."

> 17. "Cut off on the right. Also 'PID (+PPO for D1)' is incorrect. It should be D0 or D1 or D2 or D3."

> 18. "I am so confused on this slide. I have no words for it, it is awful. I cannot tell what is going on."

> 25. "Redundant table. Can replace with a table with the actual log scale numbers, and explaining why that log scale."
> Quoting the earlier explanation: the weights are scale factors, so what matters is the ratio, not the difference.
> Doubling a weight should count the same whether it is 0.01 or 100. Uniform sampling over 20-1000 would put almost
> every sample above 100. The weights also differ by about 7 orders of magnitude, from spinning (about 1e-2) to
> crashing (about 1e2). Log-uniform sampling is the standard choice for scale hyperparameters; Bergstra and Bengio
> (2012), already in the literature list, use log scales for exactly this.

> 26. "Why is 51-300 stretched SIGNIFICANTLY longer than 351-560? Is the whole line by scale?"

> 29. "The Pareto front red line in the diagram is wrong. There are trials that could beat the selected one for S. Also,
> why are there two red dots for min crash%?"

> 31. "Still confused. Maybe you could present this diagram as a residual plot? Like, the horizontal line is the Pareto,
> and you measure the distance between each, and then using the closest dot, somehow convey something of 'try these
> parameters next'."

> 33. "Just use the whole image."

> "ALSO. WHAT DID I SAY ABOUT THE ALIGNMENT. Now, some things are not even horizontally centered as well. Be careful
> on the vertical alignment; it should stay centered between the bottom of the blue bar and the bottom of the page."

### 5. Third round of edits
> 7. "Drone object too far to the left."
> 9. "Drone object too far to the left."
> 11. "I meant make many flight samples SPREAD OUT across the page. For example, do 9 of them in a 3x3 orientation."

> 16. "Structure still bad. Good start, but I want it strictly based on the right-angled lines for nesting. For example,
> d1_residual_ppo/ D1. I do not know if D1 is a comment or a part of the path. Make it more clear. paths/, motors/,
> sensors/ should be on their own lines."

> 18. "The PID box overlaps some of the lines of text under 'What it sees'."

> 30. "The graph cuts into the text on the left. Also, better graph, but label what A, B, C and F are."

> 31. "The arrow pointing to the star is confusing. That doesn't mean anything since it is coming from the red dot. I
> thought the models being tested were the gray ones."

### 6. Wrap-up tasks
> "The slides are good for now. Now, a couple of tasks:
> 0. Rename the PDF to 'drone-degradation-control'.
> 1. Clean up the slide folder. There are a lot of files here, which looks very unorganized. For starters, you
> can contain all of the demo into a 'template'. Delete unnecessary files if needed.
> 2. Repurpose this presentation as an ongoing presentation, to which I will add when D2 and D3 are completed.
> 3. That said, change the title slide to include all team members in a set order. Then, change the title to 'Drone
> Degradation Control'. Then, change the section names: Objective, Pipeline Evolution, Drone 1. You can also get rid
> of the 'Results' category.
> 4. Finally, do a QA check and make sure everything is in order. Is there anything else that needs attention? Or
> looks wrong? Ask me questions for polishing."

Decisions: the deck became a running presentation that D2 and D3 would extend later; the next-steps and questions
slides were dropped; "Results" was removed as a section.

## Tools
Claude Code (Claude Opus 5.5 and Sonnet 5.5)

## How it was tested
Checked by reading the rendered slides after each round and sending the next round of corrections (alignment,
overlapping text, unclear diagrams). A final QA pass was requested at the end.

## Outcome (for reference)
- The deck was built as Beamer (LaTeX) slides and exported as a PDF named "drone-degradation-control".
- It was set up as an ongoing presentation with a new title, an ordered team list, and the sections Objective,
  Pipeline Evolution and Drone 1.
- The deck kept growing over the following days.
