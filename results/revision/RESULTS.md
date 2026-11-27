# Revision results against the pre-written plan (2026-11-16)

All runs finished (run_log_20261115_150821.txt, 1150 min). No code, threshold or rule was changed
after seeing data. Numbers: Eb/N0 at 10% BLER, mean over 4 seeds with 95% interval; gaps negative =
learned receiver needs less Eb/N0.

## 1. Frequency vs time domain (cyclic prefix)
Echoes beyond the CP change little. Td minus fd shift at 2000 ns: LS +0.97 dB, genie LMMSE +0.70,
genie DD +0.80, learned receivers +0.06 to +0.35. At 100-300 ns all shifts are within 0.1 dB.
Signal-to-interference from the CP (TDL-C, no noise): >50 dB up to 300 ns, 22 dB at 1000 ns,
16 dB at 2000 ns. Paper 1's claim survives the rule: in the time domain the wide-trained neural
receiver beats the genie LMMSE at 2000 ns by 1.32 +- 0.05 dB (fd: 0.95 +- 0.05).

## 2. Matched training (both 100k steps), hybrid minus neural, time domain
Narrow training: +0.16 dB at 100 ns (neural better in range), -1.03 +- 0.79 at 1500 ns,
-2.53 +- 1.51 at 2000 ns (hybrid much better out of range). Wide training: hybrid +0.11 to +0.27 dB
worse at every delay spread. Complexity with the classical front end included: neural 85.07 MFLOP,
hybrid 21.83 MFLOP (front end 0.08 / 0.20 MFLOP, <1%): ratio 3.9.

## 3. Decision-directed baseline
Genie DD (scenario statistics, data-aided) is the strongest classical receiver at every delay
spread. The wide-trained neural receiver ties it in the time domain (+0.04 +- 0.05 dB at 2000 ns,
-0.04 +- 0.03 at 1500 ns) and beats every receiver that does not need scenario statistics by a
wide margin at 2000 ns: LS by 5.69 dB, practical DD by 9.85 dB; practical LMMSE never reaches
10% BLER at 2000 ns. Rule outcome: "beats the best classical receiver" is NOT supported against
genie DD; it is supported against all practical classical receivers.

## 4. Does the "lost" condition survive?
No, but not because of the time domain. With 100k-step training the narrow neural receiver is at
least as good as LS at every detector operating point (labels: tie or fine, LS 0.4-2.9 points
behind). The old 50k-step receiver is still lost at the same points (LS 1.8-4.9 points ahead,
fd and td alike). In range the two are identical (2.46 vs 2.50 dB at 100 ns), but at 2000 ns the
50k receiver needs 12.60 dB and the 100k receiver 9.76 +- 1.22 dB. The "lost" behaviour came from
shorter training, which in-range validation did not reveal.

## 5. Detector in the time domain (frozen rule, 100k receivers)
No stream was labelled lost, so detection could not be tested. False alarms: 22 of 312 fine runs
(criterion NOT MET). In-competence LS-only rate 2384 in 2.0 million slots (criterion NOT MET).
Cause: out of range but still ahead of LS (1000-2000 ns, narrow training), LS-only slots occur in
0.5-0.9% of slots, against 0.003% in range. Failure nesting holds in range; out of range it
weakens before the neural receiver becomes worse than LS, so the fixed threshold of 3 alarms in
streams where falling back costs 0.4-2.9 points.
