# D3's test flight

## Summary
D3 (PPO with no PID) had been built and every choice about it made on the validation seeds. Plan 3 is the single flight
of D3 on the earlier development test set (50 seeds plus 50 severe seeds). I wrote the plan and recorded it before
flying, flew once in MuJoCo, wrote the results-collection code before reading any result, and checked the numbers
afterwards. Nothing was chosen on this flight.

## Where we were
- D3's five trainings of the second reward setting were finished, and one of them was the shipped D3.
- On the validation seeds the five trainings crashed on 1.8% +- 1.7% of survivable faults (9 of 495); the shipped one
  crashed on 0 of 99. That one was the best of five draws, so I did not expect its test row to hold.
- I had decided not to search the reward weights or study the action-noise setting any further before the test flight.
- The team's earlier results for D1 (8.4% +- 1.4%) and D2 (7.2% +- 0.4%), each the mean of five trainings, existed on
  the same test seeds.

## Prompts and decisions (in order)

### 1. Fix the plan before flying
I asked for the test flight and had the plan written and recorded before anything was flown. It fixed:
- **Setup check.** D0 had to reproduce the team's D0 test row (26% crashes, 31% never reach B, 14.6 s to B, 7.5 s
  recovery, 0.89 m lost, largest tilt 7.6 degrees, jitter 0.010). If it did not, that would be reported first and the D3
  numbers read with it.
- **Reported.** D3's crash rate on the survivable test faults, per training and as the mean +- sd of the five, beside
  the team's D1 and D2 and beside D0 and the shipped D1 flown on the same flights; the shipped D3's own row; the other
  measures in the team table (never reaches B, time to B, recovery, altitude lost, largest tilt, motor jitter); crashes
  by fault size; and the change from validation to test.
- **Not tested.** No significance test against D1 or D2. I believed their per-training test results were not available,
  so D3 was set beside their means and spreads only. The shipped D1 is one policy, not five, and is described, not
  tested.
- **Once.** After the flight nothing is retrained, re-selected or flown again on these seeds, and the flight script
  refuses a second test flight.

Decision: record the plan with the exact command and a fingerprint of the policies and code before starting.

### 2. The flight
The five trainings flew the 100 development test seeds exactly once in MuJoCo (50 seeds and 50 severe seeds with 40-49%
thrust loss), with D0 and the shipped D1 on the same flights. The run took about three minutes, ended cleanly, and
wrote a completion record listing the date, the five policies, the shipped D1 and the 100 seeds. No other test flight
was started.

Decision: use one command, one run, no retries.

### 3. Results code written before any result was read
While the flight was running I wrote the test section of the results-collection code. It reads the test flights only
once the completion record exists, refuses flights the flight script's records do not verify, and adds a section to
the summary plus two tables. I noted its fingerprint before I opened any output. Because it changed during the flight,
the last training's part records show that newer fingerprint; no flight code imports it, and every other code
fingerprint in the 36 records matches the plan.

Decision: the reporting logic is fixed before the numbers are seen, so the tables cannot be shaped by them.

### 4. Checks afterwards
- I added a test for the new section and ran the collection once; the summary only gained lines at its end.
- I confirmed that the only result files holding development test seeds were the 42 from this flight (six folders).
- One results table was later rewritten by an editor into a column-aligned layout. I regenerated it with the
  collection code.
- An independent review of the test result (three reviewers and a fourth who tried to refute each finding)
  recomputed the tables with separate code and found no difference. It found three things I corrected in the write-up:
  1. The plan's reason for not testing held for D1 only; D2's per-training test crashes (7, 7, 8, 7 and 7 of 100) were
     available. No test was added after the flight, and the write-up says so.
  2. D1's and D2's spread divides by 5; D3's divided by 4. With 5, D3's test crash rate is 8.0% +- 1.8%. I added that
     line, plus a refusal when the shipped D3 is not one of the five flown trainings, plus a test with stand-in
     flights (26 tests pass).
  3. The wording "every flight that did not crash reached B" is exact (30 of D3's 40 crashed flights never reached B),
     recovery is by the team's rule, tilt is over the whole flight, and the rise from validation to test is not
     put down only to the reuse of validation flights: the development test seeds hold 16 survivable flights at 47 to 49% loss
     against 8.

Decision: report the corrections in the write-up rather than change the plan after the fact.

## Tools
An AI coding assistant.

## How it was tested
- The setup check: D0 flown here matched the team's D0 row exactly, so the setups are the same.
- 26 automated tests of the results code pass, including stand-in flights that exercise every refusal.
- The reviewers' separate recomputation of the test tables found no difference.
- No second test flight exists, by design.

## Outcome (for reference)
Test seeds (100 flights per drone, MuJoCo), earlier development test set:

| | Crash rate | Never reaches B | Time to B | Recovery | Altitude lost | Largest tilt | Motor jitter |
|---|---|---|---|---|---|---|---|
| D0 (PID), flown here | 26.0% | 31.0% | 14.6 s | 7.5 s | 0.89 m | 7.6 deg | 0.010 |
| D1 (shipped), flown here | 7.0% | 1.0% | 11.2 s | 2.8 s | 0.24 m | 9.1 deg | 0.039 |
| D1, the team's five trainings | 8.4% +- 1.4% | 1.0% +- 1.1% | 11.2 s | 2.8 s | 0.27 m | 9.6 deg | 0.041 |
| D2, the team's five trainings | 7.2% +- 0.4% | 1.4% +- 1.4% | 10.9 s | 1.9 s | 0.19 m | 11.0 deg | 0.056 |
| D3, five trainings | 8.0% +- 2.0% | 0.0% | 10.5 s | 1.0 s | 0.14 m | 15.5 deg | 0.041 |
| D3 (shipped) | 5.0% | 0.0% | 10.5 s | 0.8 s | 0.15 m | 13.6 deg | 0.047 |

- D3 crashed on 40 of 500 survivable test faults (9, 10, 5, 9 and 7 per training); 38 of the 40 were at 47 to 49% thrust
  loss.
- Validation to test: D3 1.8% to 8.0%, D1 1.8% to 8.4%, D2 1.6% to 7.2%. Validation was used for every choice.
- Every D3 flight that did not crash reached B. Recovery was about 1 s against D1's 2.8 s and D2's 1.9 s. D3 tilts more
  over the whole flight.
