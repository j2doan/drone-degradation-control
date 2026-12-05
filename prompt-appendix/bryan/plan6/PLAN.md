# Quarter 2 proposal draft: spinning past the limit

## Summary
I drafted a Quarter 2 proposal. The question is whether a learned drone that drives its four motors directly, and is never told about the fault, can be pushed past the level-hover limit (about 49.3% thrust loss on one motor) by letting it spin about its vertical axis. The draft sets out why the limit exists, what would be tested, the success criteria fixed in advance, and the open questions. It is a written proposal only.

## Where we were
- The Quarter 1 drones (D1, D2, D3) fly almost perfectly below about 47% thrust loss on one motor and all fail near 48%. A survival-cliff study on D3 showed half of its flights crashing at about 48.4% loss and every flight crashing from about 49.25% up.
- In our model, a drone that holds its heading cannot stay up past 49.3% loss: any motor setting that holds it up also twists it about its vertical axis (yaw). The limit comes from the cap on each motor command, which every Quarter 1 drone uses.
- Past the limit the only option is to let the drone spin and keep using the damaged motor's remaining thrust. Spinning after a failure is known from published work, but the learned versions I found used the true fault during learning or flew under a hand-designed controller.

## Prompts and decisions (in order)

### 1. The question
I framed the proposal as one question: how far past 49.3% can a drone get when it drives its motors directly, never sees the fault, and has no teacher or hand-designed controller above it? The reference point is a hand-built controller that is told the fault, so the gap between the two can be reported.

Decision: keep the claim narrow. The new part would be a survival curve for learned, un-told drones on both sides of their no-spin limit, not "learned spinning" in general.

### 2. The reasoning
- Past 49.3% the drone has to spin. Our simulators have no spin drag (the air resisting the spin), so a spinning drone would speed up forever. Plausible drag values give a realistic target of about 55-65% loss at the main drag value, not about 90%.
- The Quarter 1 drones do not spin for three reasons: their reward has no heading term but its spin penalty grows with spin rate, every flight started facing the same way, and training faults stopped at 50%.
- Fast spins are hard to steer at 100 Hz because the motors respond slowly, which caps useful spin rates at roughly 25-35 rad/s.

Decision: keep the motor-command cap (changing it would change the drone rather than test spinning), add spin drag at three values, and treat every result as "in this model".

### 3. The proposed design
The draft proposes (nothing built):
- Four new drones differing in one thing each: a control with the Quarter 1 reward on bigger faults; one with no yaw-rate penalty; one with the yaw penalty only below the limit (its scoring network sees the fault, the drone never does); one with a weak yaw penalty, the candidate to show a switch from holding heading to spinning on its own near 49.3%. An optional fifth adds memory of recent sensor readings.
- Two references that are kept as they are: the Quarter 1 D3 and the hand-built controller told the fault.
- Changes to the main pipeline's simulator, each as an option whose default keeps Quarter 1 exactly: spin drag; making the two simulators agree at fast spins; random start headings; an orientation input that does not jump while spinning; a gyro range limit; and a yaw-rate metric.

Decision: learn from scratch on faults across the whole range instead of growing them in 5% steps, with several runs per drag value.

### 4. The decision rules
Predictions are fixed before any run:
- The reference controller reaches roughly 61-66% at the main drag value.
- The control drone stops where the fault needs a spin faster than its reward tolerates.
- The no-penalty and weak-penalty drones beat the control and pass 57.4%.
- The weak-penalty drone holds heading below 47% and its yaw rate follows the predicted steady rate above it.
- No side effects: crash share on healthy and small-fault flights within 1 point of the references, and no spinning when healthy.
- The drone told the fault during learning beats the control; if the others come close, our drone does not need that aid.

Success is measured by the survival-cliff L50 (the fault size where half the flights crash), extended to about 30 fault sizes up to 95%, on new unseen seeds named in advance. One main test decides: an exact two-sided permutation test, at p of 0.05 or below, between the best new drone's runs and the control's. Everything else is described, not tested.

Decision: fix the plan, seeds, margins and the single main test before any flight, as in Quarter 1.

### 5. What is left open
- Drag form (linear or quadratic) and its value, since the yaw twist per unit of thrust in our model is several times larger than measured values.
- Whether to keep our inertia or use a flatter, real-shaped one, which spins about a tilted axis and more slowly.
- Whether to clip the simulated gyro at the range of common real sensors.
- Risks: the drone may never learn to spin; results depend on drag; the two simulators may still disagree at fast spins; someone may have done this already, so some papers must be read in full before claiming novelty; and real hardware is not known to be available.

## Tools
An AI coding assistant.

## How it was tested
This was a written proposal; nothing was run for it.

## Outcome (for reference)
The proposal draft itself, still to be discussed with the team.
