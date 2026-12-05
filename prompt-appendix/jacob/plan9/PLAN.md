# Q2 proposal slides

## Summary
The team finished a tentative Quarter 2 proposal: a first draft, then a refined version written after catching some
mistakes and ironing out nuances (still waiting on the professor's advice). The goal was a short slide deck, in the
style of the earlier deck, that presents the refined written Q2 proposal to a reviewer. After several rounds, the deck
was finalized as a .pptx that I edited myself, and the LaTeX version was rebuilt from it.

## Where we were
- The written Q2 proposal (draft and refined versions) was done.
- The earlier slide deck existed as a model for style.
- The professor's feedback on the proposal was still pending.

## Prompts and decisions (in order)

### 1. The request
> "Similar to the earlier deck, make another set of PDF slides about our refined Q2 proposal. Brand it as our Q2
> Proposal, not a 'refined', or 'second', etc."

> "Keep it simple, leave more complex details in the written proposal. Simplify wording as much as possible, reducing
> paragraphs into sentences. For example, related work could be reduced to a couple of sentences (do cite), but keep
> the summary 1-2 points, relevance 1-2 points, and feasibility / exploration another 1-2 points. Opt to use more
> tables if necessary to present information. It is more structured, and can provide cross-sectional information
> easier than bullet points or paragraphs."

Non-negotiable rules:
- Maximum 5 slides, excluding the title slide.
- Do not cram wording into the slides unless absolutely necessary. Assume the audience is a reviewer who knows the
  project but not the details, who will ask follow-up questions in a 15-30 minute meeting after a debrief on all of Q1
  progress, so information must be conveyed concretely. Intentionally vague details or directions we are unsure of
  must be stated explicitly.
- The tentative 6-7 week plan is the last slide, as a table.
- Ask how the slides should be structured and what content is relevant.

### 2. First round of improvements
> "There are a lot of improvements to be made. First, you can reduce the font size. Then, how about explain it like
> this."

Slide 1: the title is fine.

Slide 2:
> "Our D1, D2, D3 drones fly perfectly fine. We are most likely going to select D3; however, it all fails near 48+%
> (L50)."
> - "Explain what is L50?"
> - "SHOW graph."
> - "They don't spin because... 49.3% thrust loss is the theoretical limit for a drone that holds its heading (maybe
>   explain what this means in a couple of words if space permits). Past 49.3% the drone has to spin."
> - "A paper (cite) investigated a study where several motors got damaged. To prolong the flight and ability of the
>   drone, they got the drone SPINNING, which made it go further and keep control. Or seen in training (cite)."
> - "Their study spins with the fault known, ours differs by not telling our drones the fault!"
> - "CAN we make our drone spin more, to reach closer to or beyond that 49.3% threshold? YOU MUST BOLD AND CLARIFY THE
>   QUESTION."
> - "Define in a footnote the definition of yaw. Something better (more technically correct, but must be human
>   understandable) than: SPINNING, looking down from a top view."

Slide 3:
> "For the table, there is Drone, Variable, and Change. But I either want to replace Change or add a new column for
> 'Interpret'. Like, what do we expect? What does this change do? For example, 'No yaw-rate penalty. Vertical-axis
> turning is free': what am I supposed to get from that? How about 'Allows the drone to spin, reward does not get
> penalized for spinning whatsoever because no penalty term!' or something like that, more correct, but
> INTERPRETABLE."

Slide 4:
> "What are the eval metrics? I'm less interested in predictions, and more in a concrete plan of success criteria. The
> visual diagram makes no sense."

Slide 5 (unclear wording, especially in the Open section):
> 1. "Drag form, inertia, gyro clip; yaw torque per thrust 3.5-7 times measured. What does this mean? Are we exploring
>    it? Are we installing it? I am assuming this comes from the logic of 'need to add a spin drag, otherwise drones
>    would keep spinning and accelerating forever'. Clarify the wording of WHAT we are doing with those vocab words.
>    Also, what is 3.5-7 times measured? That looks like no sense."
> 2. "I would rephrase it as 'preliminary training', or maybe a better synonym if you can find one. Also, instead of
>    'freeze plan', it should be something like 'solidify gameplan / methodology metrics'. Why does the fault range
>    start at 10%? Shouldn't it be at 0? And shouldn't this be phrased as 'what is the upper fault limit?'"
> 3-4. "I would replace it with 'real training'. I do not know where 52 and 240k came from. Also, isn't the oracle a
>    REFERENCE? Just say 'drone may never learn to spin (fallback S5)'."
> 4. "Good."
> 5. "What is 'simulators may disagree at fast spins'? It sounds poorly worded. Are we comparing something? Revise
>    that."
> 6. "'Final cliff'? Bad wording. Just say 'run on test set and eval' or something like that."
> 7. "Instead of 'write-up, presentation, buffer', just say 'clean up and prepare deliverables', because it could
>    include many things like a GitHub repo, paper, website, presentation, demo, etc. In fact, mention those in the
>    'Open' section."

> "As a matter of fact, I decided you can add ONE more slide. I revised the non-negotiable rules on the MAX SLIDE
> LIMIT. Please see. Overall, I am very confused by this presentation. I am looking for a more concretely laid out
> presentation."

### 3. Table readability (2026-11-24)
> "For the tables, they are difficult to read because the next row does not have a border, so content between rows
> could get confusing and be read as overlap. Could you add a small, extremely faint border between each row? Don't
> add a thick solid border between each row, that would create visual clutter, but we need some indicator."

Decision: a faint line between table rows, not a heavy one.

### 4. Two questions about the slide wording (2026-11-24)
> "For my understanding, what does 'main drag value' mean? Also, what does 'Oracle gain share per drag value
> (reported only)' mean? These might be questionable things."

Decision: these two items were explained to me and then reworded on the slide (see the next step and the later
.pptx edits).

### 5. Footnotes and layout (2026-11-24)
> "Make 'main drag value' have a superscript of 2, like yaw with 1, and put its explanation at the bottom. It needs to
> be separated from the Main test sentence. ALSO, on slide 1, move the bullet points down slightly. They are too high
> up on the page."

Decision: definitions moved to numbered superscript footnotes at the bottom of the slide.

### 6. The fallback arm (2026-11-28)
> "We will wait on the Isaac flights. Right now, I am cleaning up the slides on my end, starting with the Q2 proposal.
> First, answer me this: S2, S4 and S5, our wording says that S5 is the ultimate fallback if S2 and S4 L50 < 55.4%.
> Why is that so? How can we be sure that S5 won't fail? Also, remind me again what 55.4% is."

### 7. New wording for weeks 3-4 (2026-11-28)
> "What do you think of this wording for weeks 3-4 and end of week 4:
> 'Drone may never learn to spin (if S2 & S4 end up bad, fall back to S5). Revise any methodology if needed. Build new
> drones S[N] if needed.
> Deliver S5 or new drones S[N] only if S2 & S4 L50 < S1 L50.'"

### 8. Moving to a .pptx he edits himself (2026-11-28)
> "Take a look now at the .pptx. I made all the changes there, and updated the wording and centered things and more
> design polish. Verify it is correct, then apply EXACTLY like that to the LaTeX."

> "Nah, I edited the .pptx again. That is final. I purposely omitted some wordings (like the p-value test). Use the
> .pptx as the reference. Rebuild the LaTeX."

> "Oops, I meant S0 instead of oracle. Change all instances to that. I updated the .pptx."

> "Also, I do not care about speaker notes. So any writings there can be ignored."

Decisions: the .pptx is the single source of truth; omitted wording (such as the p-value test) was deliberate and was
not to be restored; "oracle" was renamed S0 everywhere; speaker notes were ignored.

## Tools
Claude Code (Claude Opus 5.5 and Sonnet 5.5)

## How it was tested
Checked by reviewing the rendered slides after each round and by comparing the rebuilt LaTeX deck against the final
.pptx, which I edited and treated as the reference.

## Outcome (for reference)
- The final deck is 6 slides (title plus 5).
- It was built as a .pptx and ported word for word to LaTeX.
- The 6-7 week plan is the last slide, as a table.
