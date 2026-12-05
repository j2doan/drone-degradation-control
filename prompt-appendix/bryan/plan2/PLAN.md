# D3 against rsl_rl's update

## Summary
D3 is the PPO policy with no PID underneath, trained with my own PPO update written in plain PyTorch. I compared that update with the one in rsl_rl, which the main pipeline's D1 was trained with. An independent
review had found that my trainer differed from rsl_rl in six ways. I retrained D1 exactly like rsl_rl, trained D3 five
times with four of rsl_rl's update settings, then took the settings one at a time, then trained D3 with all of them
except `std_type`. Each comparison was fixed in writing before its flights. With D3's reward, rsl_rl's update made D3
crash far more, and `std_type` accounted for most of it. On D1 the rsl_rl update did not hurt. Decision: the reported
D3 keeps its own update.

## Where we were
- D3 had been built and trained: a policy that reads the 23-number observation and sets the four
  motor thrusts itself, with no PID and no residual. It matched D1's crash rate on the validation seeds (9 of 495
  survivable faults across five trainings).
- My trainer is a PPO update in plain PyTorch, so it needs no rsl_rl and no NVIDIA GPU. D1 in the main pipeline was
  trained with rsl_rl.
- D3 had two additions of mine to the update: a small last layer (an untrained policy starts near a hover) and a guard
  against one oversized update.
- Nothing yet showed whether the difference between my update and rsl_rl's mattered.

## Prompts and decisions (in order)

### 1. The independent review of the trainer
I asked for an independent review that compared my PPO code line by line with rsl_rl's source. Besides the three
differences I had declared (the small last layer, undoing oversized steps, a standard deviation stored as its
logarithm), it found three I had not intended:
- gradients of the actor and the critic were clipped together, while rsl_rl clips each on its own (the critic's
  gradient was 10 to 200 times larger, so the actor's step was cut to about 3% of rsl_rl's);
- the observation normaliser was updated during the rollout instead of once after the update;
- a new minibatch order was drawn in every epoch.

In short trial runs (one seed, 100 iterations), rsl_rl's gradient clipping alone and its standard deviation alone each
made the policy narrow its exploration about twice as fast. Decision: make each of the three a setting, with rsl_rl's
behaviour available and my defaults left exactly as the earlier trainings used them.

### 2. The trainer checked on D1
D1 has a known good answer, so I retrained it with my trainer and D1's own reward: three times with my update (one of
them without my two additions) and three times exactly like rsl_rl (all six settings), flown on the validation seeds.
- Exactly like rsl_rl: 6 of 297 survivable faults crashed (2.0%), against 9 of 495 for D1's five original trainings.
- With my update: 19 of 297 (6.4%), and more height lost than the shipped D1.
- Counted per training, every training with my update crashed more than every one like rsl_rl, but three against three
  cannot give a stronger result than p = 0.10 two-sided. The flight-level p-values overstate the evidence.
- Two things favoured rsl_rl's side: D1's original five were selected on these same flights, and its reward weights
  were tuned under rsl_rl.

Decision: treat this as modest evidence that the trainer, not luck, accounts for the gap on D1, and test the same
question on D3.

### 3. D3 trained with rsl_rl's update
I trained D3 five times (PPO seeds 0 to 4) with four of rsl_rl's settings: per-network gradient clipping, the
normaliser updated once per iteration, one minibatch order per iteration, and `std_type` (the standard deviation stored
directly rather than as its logarithm). D3's two additions and its reward stayed. This is not the change tried on D1,
which took all six settings and so dropped the additions. Each seed used the same device and thread count as its
counterpart with my update.

Fixed before the flights: crashes per training on the 99 survivable validation faults, these five against the five
trainings with my update, with an exact two-sided permutation test over the 252 ways to split ten trainings.

Result: 93 of 495 crashes against 9 of 495. Every training with rsl_rl's update crashed more than every training with
mine (p = 0.008, the smallest value five against five can give). The new crashes were of another kind: 62 of the 93
came within 2 s of the fault, against none of my nine, and exploration narrowed much faster. Several choices favoured my
update (the reward settings and the guard were settled with it; nothing was tuned with rsl_rl's), though how much was
not measured.

### 4. One setting at a time
To find which setting does the damage I trained D3 again with only one of the four taken from rsl_rl and my way kept for
the other three, five trainings per setting, twenty in all.

The plan was fixed after these trainings had started and before any of them flew. An independent review
corrected it when only the five gradient-clipping trainings had started. Fixed in it:
- four tests, so a setting counted as raising crashes only at p <= 0.0125 (0.05 / 4), which with five trainings each
  means complete separation;
- only a rise counts: one training with my update had no crash, so fewer crashes than my update is not read as an
  improvement;
- everything else (flights that never reach B, healthy flights, crashes within 2 s, time to crash, the policy's
  standard deviation, training crash rate and reward) described, not tested;
- the plan is a diagnostic: the shipped D3 stays with my update whatever it shows.

Result: no single setting reached the bar. Crashes out of 495: gradient clipping 17, normaliser update 14, minibatch
order 7, `std_type` 65 (p = 0.024, the closest, but not said to raise crashes by the bar fixed in advance). Gradient
clipping alone narrowed exploration as early as all four settings but crashed only 17 times, so early narrowing alone
does not bring most of the crashes.

### 5. rsl_rl's update without `std_type`
Since none of the settings passed alone and `std_type` came closest, I trained D3 with rsl_rl's update except
`std_type`: the other three settings from rsl_rl, my logarithm storage, D3's two additions, the same reward, PPO seeds
0 to 4, all five trained at once.

The plan was recorded before these trainings started. While they trained, two independent
reviewers (one for the statistics and what each outcome shows, one for the facts and the driver) corrected its wording before any training flew. They read only a few early rows of the logs to confirm the runs were as planned. The
measure, the two tests and the bar did not change. Fixed in it:
- test (a): does leaving `std_type` out lower the crashes against rsl_rl's update (32, 20, 8, 24 and 9)? Test (b): do
  the other three settings raise the crashes against my update (1, 4, 0, 3 and 1)?
- two tests, so p <= 0.025 (0.05 / 2) for each, only in its own direction; a rise at (a) would be the opposite result;
- the bar is looser than the one-at-a-time bar, was set after `std_type` alone's p = 0.024 was known, and is stated as
  such; the chance of a false pass over all six tests of the two plans is at most 10%;
- "most of the damage goes" defined as 41 or fewer of the 84 crashes beyond my update's 9;
- limits stated in advance: both groups compared against were known beforehand and not picked at random, and five
  trainings cannot show whether the parts add up.

Result: (a) passed, (b) did not. The five crashed 1, 5, 6, 3 and 6 times (21 of 495), every one fewer than every
training with rsl_rl's update (p = 0.008), and against my update's 9 the difference was p = 0.127. The update needs
`std_type` for at least part of its damage and, by the measure fixed in advance, for most of it (12 of the 84 extra
crashes remain). These did not show that `std_type` does the damage alone (65 on its own), why it matters, or whether
any of it holds for other reward weights or for D1.

### 6. Decision
The comparison was a diagnostic, and the plans said so before the flights. Decision: the reported D3 keeps its own
update. A group that crashed less than my update could not have replaced it, since it would have been judged on the
same flights.

## Tools
An AI coding assistant.

## How it was tested
- Every comparison was fixed in writing before its flights, with the code hashes recorded at the time; changes after the
  plan were listed, and none touched a file that a training or flight imports.
- Flights and trainings repeat bit for bit: the validation flights, and the first iterations of earlier trainings, were
  reproduced exactly, including in a freshly installed Python environment with the same package versions.
- The training simulator was checked against MuJoCo step by step, and nothing tells a policy about the fault.
- The review's trials, and each plan's tests, were counted per training, not per flight, because the flights come from
  a few trainings flying the same seeds.

## Outcome (for reference)
- D1 retrained exactly like rsl_rl crashed on 6 of 297 survivable validation faults, against 19 of 297 with my update
  (three trainings each, modest evidence).
- D3 with four of rsl_rl's settings crashed on 93 of 495, against 9 of 495 with my update (p = 0.008).
- One setting at a time: 17, 14, 7 and 65 of 495; none reached the bar fixed in advance.
- Without `std_type`: 21 of 495 (test (a) p = 0.008 against rsl_rl's update; test (b) p = 0.127 against mine).
- The reported D3 keeps its own update.
