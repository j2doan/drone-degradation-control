# How D3 fails near the physical limit

## Summary
D3 (PPO with no PID underneath) was built and trained. I investigated how the drones fail close to the physical limit: a level hover is possible only up to about 49.3% thrust loss on one motor. Four studies were run in order: a survival-cliff sweep over fixed fault sizes, a failure-mode run, a reward check and an update check. Each study had its plan written and fixed before any flight, with seeds taken from unflown ranges under a rule. Independent reviews checked the design and later the results. The sweep's test fixed in advance (D3 against D1) did not pass. The three later studies found a consistent difference in how D3 fails.

## Where we were
- The main pipeline flew PID (D0) and the learned drones D1, D2 and D3 in MuJoCo with seeded thrust-loss faults. The team's crash rate counts crashes on faults of random size, so it mixes how large the faults are with how well a drone handles them.
- Every learned drone has its motor commands capped at 6 N, and a level hover needs 3.04 N from each motor. Once one motor loses more than 49.31% of its thrust, no setting of the four motors holds the drone level without a roll, pitch or yaw torque. I call this "the limit". None of these drones was trained to fly with such a torque.
- Question: how close to the limit does each kind of controller fly, and does D3 fail differently from the others near it?

## Prompts and decisions (in order)

### 1. The survival-cliff sweep
Question: at a fixed fault size, what share of flights crash, and at what size does half of a drone's flights crash?

Plan, fixed in advance:
- 100 seeds, each keeping its route, faulty motor and onset, IMU noise and motor parameters. The faulty motor lost each of 22 fractions in turn, from 30% to 60%, densest near the limit (47, 47.5, 48, 48.25, 48.5, 48.75, 49, 49.25, 49.5, 49.75, 50%).
- Seeds: the first 100 from 51 up that are not validation seeds. No drone had flown them, and nothing had been chosen on them.
- 11 drones: D0, four D1s (the shipped one and three retrained like rsl_rl), the shipped D2 and five D3s. That is 24,200 flights.
- A setup check before the sweep: every drone flew the 100 validation seeds, and all 17 team metrics of each flight had to equal the stored ones (D2 within a relative 1e-4, counts exact). If it failed, the sweep would not start.
- A per-flight bound on survival that uses the motors' ramp-up time, reported beside the crash curves.
- One test: D3's five half-crash sizes (L50) against D1's four, an exact two-sided permutation test over the 126 splits, passed at p <= 0.05. The smallest possible p is 0.008. If it failed, the flights would not separate D3 from D1.
- Expected: D1, D2 and D3 within about 1.5 points of the limit and the PID several points below.

Independent review: four reviewers read the script and plan before the flights and flew validation seeds only. They found that the bound left out the motors' ramp-up (it costs a drone with no torque 0.30 to 0.45 m/s of climb speed), that too few measures were recorded per flight, and that the setup check compared 9 of 17 metrics. All were fixed, and the sizes, seeds, drones and test did not change. A second review after the sweep confirmed the data and found wording problems, which I corrected.

Result: L50 was 46.20% for D0, 48.33% +/- 0.17 for D1, 48.51% for D2 and 48.39% +/- 0.18 for D3 (the shipped D3 48.57%), against the limit at 49.31%. The bound's L50 was 49.07 to 49.10% for every drone. The test gave p = 0.603 and did not pass. No flight survived a fault its bound rules out. Seen afterwards and marked as not planned: near the limit D3's crashes came later and more of its surviving flights reached B.

Decision: report the test as not passed ("these flights do not separate D3 from D1"). Test the two observed differences on new trainings and new seeds.

### 2. How D3 fails near the limit
Question: do D3 trainings crash later after the fault (H1) and bring a larger share of their surviving flights within 0.10 m of B (H2) than D1 trainings, on trainings and seeds not used to see it?

Plan, fixed in advance:
- H1: per training, the median time from the fault to a crash, over its crashes. H2: per training, the share of surviving flights that come within 0.10 m of B.
- Sizes 48, 48.25 and 48.5%. Seeds: the 100 non-validation seeds from 185 to 300, checked unused.
- 10 new trainings: five D3s (PPO seeds 5 to 9) and five D1s (rsl_rl recipe, seeds 3 to 7), all trained once with no drops. Also the cliff's nine, flown beside them. 6,000 flights.
- Tests: new D3s against new D1s for H1 and H2, exact one-sided permutation tests over 252 splits, Holm correction (smaller p <= 0.025, then the other <= 0.05). The cliff's nine were a check outside this family.
- A power calculation was written into the plan (about 99.6% under the cliff's values, about 55% with half the difference).

Independent review: a first review noted that flying only the cliff's trainings would show merely that the differences do not belong to the cliff's seeds, so new trainings were added. A second review found that a half-written policy file could have been flown, the retry rule could not be followed and the power statement did not reproduce. All were fixed in the code and plan before recording.

Result: new D3s' H1 was 3.62 to 4.54 s against 2.15 to 2.51 s for the new D1s, and H2 was 0.955 to 0.990 against 0.523 to 0.734. Both tests gave p = 1/252 = 0.004 and passed. The differences of the means were 1.686 s and 0.344. The check on the cliff's trainings held. Recomputed with separate code: the same. Seen and not tested: a few D3 trainings had many of their crashes by tipping past 60 degrees, which no D1 or D2 training did.

Decision: the difference holds for new trainings of these two recipes. It does not show why, since D3 also differs from D1 in reward, episodes and trainer.

### 3. Without the heavier costs
Question: does the difference survive replacing D3's heavier reward costs (tilt -3 and command change -0.2) with D1's tilt cost (-0.5852) and a lighter command-change cost (-0.05)?

Plan, fixed in advance:
- The first reward setting's five D3s against the D1 recipe's eight, for H1 and H2, exact one-sided tests over 1,287 splits with Holm correction. The second setting's ten, the shipped D1 and D2 flown beside them. 25 drones, 7,500 flights.
- Seeds 1001 to 1100, a new rule: each study takes the next 100 unflown seeds from 1001 up, fixed in its plan before any flight. Every seed in the earlier sets was already spent.
- The script recorded a hash of every file it needed and refused to fly if any changed. It also refused to fly these seeds again once its output existed.
- The plan stated what had been seen of the first setting and what had not.

Independent review: two reviewers found 8 problems in the code and 11 in the plan. A pipeline check had printed H1 and H2 on validation seeds, so the script was changed to give only crash counts for other seeds. The plan's claim that nothing had computed the first setting's statistics was corrected. All were fixed before recording.

Result: first-setting H1 was 3.18 to 4.80 s against 2.03 to 2.76 s, and H2 was 0.959 to 0.985 against 0.599 to 0.861. Both tests gave p = 1/1,287 and passed. The differences of the means were 1.562 s and 0.300. The second setting minus the first was -0.227 s and +0.009, described not tested. A later review changed wording only.

Decision: the heavier costs are not needed for a difference in this direction. How much of its size they account for is described, not tested.

### 4. With rsl_rl's update settings
Question: does the difference survive training D3 with rsl_rl's update settings in place of D3's own?

Plan, fixed in advance:
- Two groups of five already-trained D3s: all four of rsl_rl's update settings, and three of them with D3's standard-deviation storage kept. Each was tested against the D1 recipe's eight on H1 and H2: four exact one-sided tests over 1,287 splits, Holm correction over the four.
- Seeds 1101 to 1200, the next block by the rule. 32 drones, 9,600 flights.
- A test compared each group training's config with the D3 of the same PPO seed.
- The plan listed what had been seen of the groups (validation crashes at 47 to 49%), why each group was chosen, and which trainings were left out.

Independent review: three reviewers and a verifier found 37 findings, none an error in the code. The plan had wrongly said the groups were chosen before anything near the limit was seen, a pass was read too broadly, and H2 can rise for a group that survives only easier flights. All were fixed before recording.

Result: the group without D3's standard-deviation storage passed both tests. H1 was 2.350 to 3.600 s against 2.230 to 2.900 s, with p = 11/1,287, and H2 was 0.956 to 0.988 against 0.509 to 0.847, with p = 1/1,287. For the group with all four settings, the tests were not made as the plan fixed, because one training crashed on all 300 flights and so has no H2. That group crashed on 179 to 300 of 300 flights.

Decision: three of D3's four update settings are not needed for a difference in this direction. D3's own standard-deviation storage is left open. Its two additions and heavier costs remain untested.

## Tools
An AI coding assistant.

## How it was tested
- Each study had its plan recorded before its flights, with seeds, sizes, drones, tests and what was expected written down.
- Seeds came from unflown ranges under a stated rule, checked against every table with a seed column.
- A setup check re-flew the validation seeds and compared all 17 team metrics before any study flew.
- Independent reviewers checked the design before recording and the results afterwards. They flew only validation seeds.
- Every reported number was recomputed with separate code from the stored flights and matched.
- Each study flew once, the report and figure could be remade from the stored flights, and the recorded files were hashed.
- Tests that did not pass were reported as not passed. Observations made after flights were marked as not planned.

## Outcome (for reference)
- The sweep's test fixed in advance did not pass (p = 0.603).
- D1, D2 and D3 reach half-crash at about 48.1 to 48.6% loss, about one point below the limit, against 46.2% for the PID. The bound's L50 is about 49.1%.
- Later studies found that D3 trainings crash later and bring more of their surviving flights to B near the limit. This held on new trainings, without the heavier costs, and with three of rsl_rl's update settings.
- The cause is not established. D3 differs from D1 in having no controller, in its reward, its episodes, its trainer and its two additions.
- All results are MuJoCo only, at three fault sizes near the limit, with one faulty motor.
