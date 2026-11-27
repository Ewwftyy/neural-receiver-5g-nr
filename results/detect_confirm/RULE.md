# Frozen rule for the confirmation run (written 2026-11-07, before the confirmation data exists)

Shadow LS on every 10th slot (10% extra decoding). Over the last 100 shadow slots, count
"LS-only passes": slots where LS decodes the block and the neural receiver does not.
Raise the alarm when the count reaches 3. No decisions during the first 500 slots.

Pass criteria, judged on the new data only:
- detection: at least 95% of lost runs alarmed within 1 s of the change, none before it
- false alarms: no alarm in any fine stream (main, close-call and long suites)
- the in-competence LS-only rate stays at or below 1 in 10,000 slots (95% upper bound)
Labels (lost / fine / tie) use the same 2-point rule as v2.
