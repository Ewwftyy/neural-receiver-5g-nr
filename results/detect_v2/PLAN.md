# Detector experiment v2: plan written before running

Written 2026-11-07, before any v2 data exists. The analysis follows this plan; changes
after seeing data are limited to bug fixes and are listed at the end of this file.

## Question
Can a base station tell "the neural receiver is lost" (falling back to the LS receiver
would help) from "the channel got harder" or "the signal got weaker" (falling back would
not help), using only quantities available in a real receiver?

## Ground truth (decided from data, not assumed)
For each stream, post-change pass rates of the neural receiver and of LS are measured over
all repetitions:
- lost: LS pass rate exceeds neural by more than 2 percentage points
- fine: neural exceeds LS by more than 2 points, or there is no change
- tie: within 2 points (reported separately, excluded from the headline rates)

## Streams (2000 slots before and 2000 after the change, 20 repetitions each)
nochange (narrow, wide); snr_drop 3 dB (narrow, wide); harder channel 100->2000 ns for the
wide model at 5 and 6 dB; narrow model 100->2000 ns at 11, 12, 13 dB; narrow 100->1500 ns
at 8 dB; narrow 100->1000 ns at 6 dB; narrow 100 ns at 13 dB -> 2000 ns at 11 dB (channel
shift and SNR drop together).

## Detectors
naive pass-rate drop; SNR-corrected pass rate (0.5 dB SNR estimate error); bit
disagreement with LS on every slot; mean |LLR| drop; shadow LS on 1 slot in k
(k = 5, 10, 20, 50) with a one-sided sign test on the discordant shadow slots.

## Scoring
The headline shadow detector runs LS on 1 slot in 10 (10% extra decoding); the other
fractions are reported as a cost-vs-speed trade-off. Settings are tuned on even repetitions (most detections with at most 5% of fine streams
raising any alarm), and all reported numbers come from the odd repetitions. Threshold-free
comparison: detection rate vs false-alarm rate across all settings (ROC envelope).

## Known limits kept on purpose
Independent channel draw per slot (no slot-to-slot correlation); fixed MCS (no link
adaptation); pilot-layout mismatch not tested (needs a different TB size).

## Changes after seeing data
1. Bug fixes in figures only: log-axis minor tick labels removed on the cost-vs-speed plot;
   the disagreement ROC line, which lay hidden under the x-axis at detection 0, is drawn dashed.
   No numbers changed.
2. Added test (2026-11-07, after the main run): every negative stream in the main run had the
   neural receiver far ahead of LS (20-60 points), so the shadow detector's tuned threshold sat
   at the most lenient value on the grid. That leaves its false-alarm rate untested where the two
   receivers are close. Five "close-call" streams were added (narrow model at 500 and 700 ns near
   its 90% point, and the wide model in range at 3.5 dB), 20 repetitions, labelled by the same
   rule. Their purpose is to try to break the detector, not to improve its numbers. Main-run
   results are kept as they were and reported alongside.

3. Exploratory finding after the close-call run (not part of the original plan): in every
   stream where the neural receiver is competent, slots that LS decodes but the neural
   receiver does not are almost absent (14 in 960,000 slots, 0.0015%). When the receiver is
   lost they appear in 4-6% of slots. This suggested a simpler rule than the sign test:
   alarm when at least 3 of the last 100 shadow slots (k = 10) are LS-only passes. On the v2
   data it caught 100/100 lost runs within 1 s (median 282 ms) with no false alarm. Because
   this rule was chosen after seeing the v2 data, it is frozen here and must be confirmed on
   new data (results/detect_confirm, new seeds) before any claim is made from it.
4. Bug fix (2026-11-07): the loader merged long-suite streams into main-suite runs with the
   same name and rep number. Runs are now keyed by source file. The v2 main and close-call
   results do not use the long suite and are unchanged; the confirmation result was re-scored.
