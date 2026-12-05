# D3 review and deck update

## Summary
The D3 teammate finished the D3 work and pushed it to the team's shared scratch repo. This stretch was for reviewing
that work and his docs, working out what was still missing for a good audit, getting those items from him, and then
updating the weekly-meeting deck (a D2 section, a D3 section, and slide fixes). I also set a working rule: the manager
model only converses and manages Sonnet worker agents.

## Where we were
- D0 (PID baseline) and D1 were done and in the deck; the D2 teammate had finished D2 and needed D1 to compare against.
- D3 had been trained by the D3 teammate in his own folder, but I had not reviewed it, and his four other trained
  policies and validation data were not yet with me.
- The deck did not yet have D2 or D3 sections.

## Prompts and decisions (in order)

### 1. Working rule: manager plus Sonnet swarm, and the D3 review
> "Your job is to only converse with me, and manage Sonnet agents. You do not code, or do basic tasks like grep, you
> leave that to a swarm of Sonnet agents that you will spawn in. Continue working like this from now on. When I give
> you a 'task', use Sonnet agents to complete it, do not do the heavy work."

> "Next, [the D3 teammate] finished D3. He pushed his code to the shared repo. Please take a look at his
> project status document. Please review his work, and then everything in his folder except the experiments and
> archive parts. Report back to me once you understand how his work was done."

Decision: the manager model does no heavy work itself from here on; all reading, searching and checking goes to
parallel Sonnet agents. Follow-up (23:09): "try again. continue with agent swarming. also, read the info in
his batched-training folder". The saved prompt does not say what was wrong with the first attempt.

### 2. What to ask the D3 teammate for
> "let me know what other information i could tell [the D3 teammate] to get for me on his end. i briefly saw that some
> things were missing? i want to keep a good audit of everything built for d3."

Decision: I wanted an audit of everything D3, so I asked for a list of gaps rather than guessing. The model's list is
not in the saved prompts; my message to the teammate (item 5) shows what I settled on.

### 3. Finding old methodology paragraphs and slide titles
> "Can you find our archived methodology paragraphs that we omitted from the first checkpoint report? I believe it
> should have only been 3 paragraphs, but I can't find it, I think it had % comments in it"

> "sorry, i meant the slide titles, for example: 'two objectives, not one sum'"

Decision: I had asked for the wrong thing; what I wanted was the slide titles. The answer is not in the saved prompts.

### 4. Second review of his latest push, and what stays on our side
> "[the D3 teammate] just pushed his latest work. Please check it. That should be everything. Is it good enough? Can we
> improve his slides?"

> "could the test run and isaac run be on our end? so would i just be his 4 other policies + data/?"

> "put the D3 remaining work into the 'Next Steps' section"

Decision: the test flight and Isaac runs would be done on our end, so I only needed his other four policies and his
`data/` from him. The remaining D3 work went under Next Steps in the deck. The model's answer to the "just be his 4
other policies + data/" question is not in the saved prompts, so I cannot say what it confirmed.

### 5. What I told the D3 teammate, and his reply
> "Next time, can u help me get these things (i need them):
>
> The 4 other policies, as whole training-run folders. Each folder should include policy.pt, model.pt, the config and
> the training log, not just the .pt file.
> Your data/: the validation flights behind his tables, so the numbers can be audited. You can email me a .zip folder
> if needed. But it is to match [the D2 teammate] and I, because we have data/.
> One line saying which version of your code u trained d3 on. Ur configs don't record it. for last_layer_scale, we can
> read from ur code (it's 0.01)."

His reply, which I pasted: "all of that should be findable in the repo, 1 for sure, 2 was gitignored, will send
separately, idk about 3 i have to double check". I then asked: "so please search again", meaning to search the repo
again for items 1 and 3.

Decision: items 1 and 3 were searched for again by workers; item 2 (the gitignored data) came as a zip the teammate sent
separately. No prompt found for what that search turned up on item 3.

### 6. Deck edits: remove the request box and "Our end"
> "also, get rid of this in the slides: '1. From [the D3 teammate]: the other 4 training-run folders (policy.pt,
> model.pt, config, training log), his data/ (validation flights), and the code version that trained them'. we can just
> keep that between us on the team for now. also get rid of 'Our end'"

Decision: the request list was a teammate-to-teammate matter, so it came off the slides, along with the "Our end" text.

### 7. Integrating his zip and updating the deck
> "[the D3 teammate]'s zip folder is now with the team's work (a local folder), please review, see feasibility of integrating, and then
> update slides. it should have EVERYTHING about d3."

Decision: review the zip first and judge whether it could be integrated, then update the slides from it so the D3
section covers everything.

### 8. Slide formatting and the open question
> "fix slide 59, the format is inconsistent on both boxes"

> "fix slide 61, open question should just be: TBD"

### 9. Add D2 validation
> "where is the validation for d2 on slide 54? can you add that?"

### 10. Isaac demo command
> "`.\run.ps1 03_fly_batch.py --name demo_330 --seeds 330 --drones d0 d1` would this work? isaac. no healthy run btw"

Decision: I wanted to check this command before running it in Isaac for a demo that was not a healthy run. The
answer is not in the saved prompts. No prompt found for the result of running it.

## Tools
Claude Code (Claude Opus 5.5 as manager; Claude Sonnet 5.5 as parallel workers)

## How it was tested
No prompt found for specific tests this stretch. From the notes, the deck's D3 numbers were recomputed from the
validation summary files of all five runs in the teammate's zip, and the D1 numbers from the D1 selection validation
data, using the same metrics code.

## Outcome (for reference)
- D2 and D3 sections were added to the weekly-meeting deck, plus a "Where we are" table and related work slides.
- D2 test (100 flights, k = 4): crash 7.2% +- 0.4% (D1 8.4% +- 1.4%), recovery 1.9 s (D1 2.8 s), tilt 11.0 deg,
  jitter 0.056.
- D3 validation, five runs (std, ddof 0): crash 1.8% +- 1.5%, recovery 0.97 +- 0.11 s, tilt 15.4 +- 1.5 deg, jitter
  0.040 +- 0.004. This replaced the earlier 1.7% / ~15 deg figure.
- The notes record no code hash or commit for D3's training. No saved prompt confirms that the D2
  validation slide (54) was actually added, only the request.
