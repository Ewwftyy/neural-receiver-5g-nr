# Revision run 3: results (checked against PLAN.md)

Run: 2026-11-26, 00:03 to 14:10 local, `run_log_20261126_000311.txt`. No failures.
Every block evaluated on new slots (evaluation seed 777). Thresholds are Eb/N0 at 10% BLER
(first crossing). "Genie" receivers use the exact joint LMMSE (`nrx/lmmse2d.py`) with the
scenario's true statistics; "practical" ones use the training-mix statistics.

## Pre-registered rules

| Rule | Outcome |
|---|---|
| 1. DD from the true grid within 0.3 dB of perfect CSI at 100 ns | PASS (2.23 vs 2.25 dB) |
| 2. Repeat: learned thresholds move < 0.15 dB at 100-1500 ns, narrow neural spread at 1500 ns > 0.5 dB, wide spreads < 0.2 dB | FAIL, see below |
| 3. CFO stage blamed at 60 m/s only if LMMSE without it is >= 1 dB better on the clean channel | Condition met: 3.40 vs 6.38 dB (2.98 dB). The CFO stage is the cause |
| 4. Re-derive every LMMSE/DD claim | Done below; the main comparison with genie LMMSE changes sign |

### Rule 2 in detail
- 100-1000 ns: every learned receiver moved by at most 0.13 dB, except nn50_narrow_s42 at
  1000 ns (-0.25 dB).
- 1500 ns: the narrow neural receivers moved by +0.41 (s1), +0.14 (s2), -0.28 (s3), +0.22 (s42).
  Narrow neural spread is 0.49 dB in run 3 (6.91-7.40) against 1.09 dB in run 1. Wide spreads:
  0.06 dB (neural), 0.06 dB (hybrid). So two of the three conditions fail, narrowly.
- Why the thresholds move: out of range the narrow neural BLER curves are shallow near 10%
  (about a factor 1.7 per dB), so roughly 100 errors per point leave the threshold uncertain by
  about +-0.2 dB. The 10% threshold is not a precise enough statistic for these curves.
- What does replicate is the ranking. Seed 3 is the worst narrow neural receiver in both runs,
  and the difference is significant at fixed Eb/N0 (two-proportion z, seed 3 vs the other three
  pooled, run 3 only):
  - TDL-C 1500 ns: z = 2.4, 2.5, 2.3, 3.0 at 6, 7, 8, 10 dB (BLER 0.130 vs 0.095-0.104 at 7 dB)
  - TDL-C 2000 ns: z = 3.3, 3.7, 5.4 at 8, 10, 12 dB (BLER 0.121 vs 0.080-0.083 at 10 dB)
  - Seed 3 is also the worst on TDL-A 1000 ns (9.14 vs 7.39-8.37 dB; BLER 0.075 vs 0.050-0.056
    at 10 dB) and TDL-B 1000 ns (7.33 vs 6.39-6.53 dB).
  - The other three narrow seeds agree with each other within the noise.
  - Wide receivers: no seed differs (all |z| < 0.5).
  - Narrow hybrid: no significant seed difference at fixed Eb/N0 (|z| <= 1.5); its 0.85 dB
    threshold spread at 2000 ns is a flat-curve artefact.
- Consequence for the paper: the seed claim is restated as "one of four narrow neural seeds,
  the one with the best validation score, is reproducibly and significantly worse out of range,
  in two independent evaluations and three delay profiles". The run-1 spread of 1.09 dB is not
  quoted as a stable number.

## Main block (TDL-C, time domain, impaired, 4 seeds, mean and 95% CI)

Genie LMMSE / genie DD / best practical:
100 ns 2.44 / 2.41 / 2.42; 300 ns 2.95 / 2.88 / 3.21; 1000 ns 3.92 / 3.82 / 5.72 (LS);
1500 ns 4.17 / 4.07 / 7.29 (LS); 2000 ns 4.45 / 4.27 / 10.70 (LS).

Gap of learned receivers to genie LMMSE (positive = learned worse):

| Delay | nn100 narrow | nn100 wide | hybrid narrow | hybrid wide |
|---|---|---|---|---|
| 100 ns | +0.03 | +0.02 | +0.15 | +0.16 |
| 300 ns | +0.22 | -0.03 | +0.16 | +0.12 |
| 1000 ns | +1.43 +-0.19 | +0.27 | +1.05 | +0.44 |
| 1500 ns | +2.91 +-0.34 | +0.67 +-0.04 | +1.76 | +0.90 |
| 2000 ns | +5.31 +-1.20 | +0.86 +-0.05 | +3.19 | +1.24 |

- In range every learned receiver is within 0.22 dB of genie LMMSE (neural 0.03 dB at 100 ns).
- **Changed claim.** The old "wide neural beats genie LMMSE by 1.32 dB" came from Sionna's
  separable estimator and is withdrawn. With the exact LMMSE, the wide neural receiver is
  0.67 dB behind genie LMMSE at 1500 ns and 0.86 dB at 2000 ns. It is still 2.45 dB and
  5.39 dB better than the best practical receiver there, because the practical LMMSE uses
  training-mix statistics and falls below LS.
- Narrow neural receivers lose to genie LMMSE by 1.4-5.3 dB out of range and only tie with LS.
- Training length (narrow): nn50 vs nn100 differ by 0.03 dB at 100 ns, 1.09 dB at 1500 ns and
  3.81 dB at 2000 ns. Invisible in range, large out of range.

## Baseline pitfall (Sionna separable LMMSE vs exact joint LMMSE, genie statistics)
1500 ns: 5.92 vs 4.17 dB (1.75 dB); 2000 ns: 7.03 vs 4.45 dB (2.58 dB); 100 ns: no difference
(frequency domain 2.46 vs 2.46). Diag NMSE at 1500 ns, 10 dB: exact genie pilot LMMSE -19.4 dB.

## Cyclic prefix (tdlc_fd vs tdlc, classical receivers)
Genie LMMSE: 3.85 vs 4.17 dB at 1500 ns (0.32 dB), 3.90 vs 4.45 at 2000 ns (0.55 dB).
LS at 2000 ns: 10.43 vs 10.70. The CP effect stays small next to the coverage effect.

## Known-answer block (oracle)
- 100 ns: DD from the true grid 2.23, perfect CSI 2.25, genie DD 2.37, genie LMMSE 2.40, LS 3.16.
- One DMRS 3 m/s: oracle 1.83 vs perfect CSI 1.86. One DMRS 30 m/s: 2.03 vs 2.07.
- At 1500 and 2000 ns the oracle beats "perfect CSI" (3.44 vs 3.61, 3.59 vs 3.81). Likely cause:
  the perfect-CSI receiver assumes noise only and ignores the inter-symbol interference from
  echoes beyond the CP, so its LLRs are overconfident; the LMMSE-based receivers add the
  estimation error variance. Not tested directly; describe as a likely cause or leave out.
- Diag: genie DD round 1 reaches -22.6 dB NMSE at 1500 ns, 6 dB (pilot LMMSE -16.6 dB).

## 60 m/s (two DMRS)
- Clean channel: genie LMMSE 3.40 dB without the CFO stage, 6.38 dB with it; LS 4.18 vs 8.30;
  genie DD 3.25 vs 4.66. The DMRS-based CFO estimator mistakes Doppler phase rotation between
  the two DMRS symbols for CFO. DD recovers part of the loss because it re-estimates from data.
- Mobility block (impaired, with CFO stage): learned receivers, genie and practical LMMSE all at
  7.2-7.5 dB, genie DD 4.81. 30 and 45 m/s: learned receivers within 0.4 dB of genie LMMSE.
- The narrow learned receivers at 60 m/s clean: 6.43-6.46 dB, 3 dB behind genie LMMSE without
  CFO stage. 60 m/s is outside the training range (0-15 m/s), so this is consistent with the
  coverage story but confounded with CFO handling; the paper should say so.

## Profiles (TDL-A/B/D)
- 300 ns: all learned within 0.19 dB of genie LMMSE.
- 1000 ns: narrow neural +4.50 dB (A) and +2.92 dB (B) behind genie LMMSE, wide +0.21 and +0.17.
- 2000 ns: narrow receivers never reach 10% BLER on A and B. Wide neural +3.31 (A), +1.93 (B).
  So on A/B at 2000 ns even the wide receivers lose clearly to genie receivers.
- TDL-D (LoS): no seed spread; wide neural within 0.33 dB at 2000 ns.

## Measured channels (indoor)
Learned receivers 0.08-0.26 dB behind genie LMMSE, 0.06-0.22 dB behind the best practical one.

## One DMRS (out of range above 15 m/s)
- 3 m/s: neural within 0.1 dB of every classical receiver; hybrid 0.32 +-0.28 dB behind.
- 30 m/s: neural mean 5.27 +-2.42 vs genie DD 6.17. Three seeds beat genie DD by 1.5-1.8 dB
  (BLER 0.061-0.080 vs 0.104 at 6 dB), seed 2 is worse (7.55 dB). The old "4.08 dB" and
  "3.64 +-1.61 dB" claims came from the handicapped genie DD and are withdrawn. The mean gain
  is not significant.
- Seed variance appears again out of range in speed: neural seed 2 at 20 and 30 m/s; hybrid seed
  3 better than the other hybrid seeds everywhere, including 3 m/s (2.29 vs 2.64-2.65), so the
  one-DMRS hybrid differs by seed even in range.
- TDL-D 30 m/s: genie LMMSE 2.51 and genie DD 2.36 beat all learned receivers (3.70-6.37).
- 45 m/s: nothing reaches 10% BLER except one neural seed (13.45 dB).

## LoS pitfall
Nominal LMMSE 2.45 (no CFO stage) vs 2.63 (with), genie with CFO 2.46, LS 3.10. The old
2.46 vs 3.24 dB gap does not reappear with the exact estimator; drop the pitfall claim or
restate it as 0.18 dB (was 0.78 dB with the separable estimator).

## What the paper can claim now
1. In range, all learned receivers match the exact genie LMMSE within 0.22 dB (two-DMRS,
   TDL-C/A/B/D up to 300 ns, measured channels) and seeds agree.
2. Out of range, narrow-trained receivers lose 1.4-5.3 dB to genie LMMSE on TDL-C and more on
   TDL-A/B; training on wider coverage closes most but not all of the gap (0.67-0.86 dB behind
   on TDL-C, 1.9-3.3 dB behind on TDL-A/B at 2000 ns).
3. Underspecification: validation and in-range tests do not separate receivers that differ out
   of range. Evidence: (a) nn50 vs nn100 (0.03 dB in range, 1.1-3.8 dB out of range); (b) the
   narrow neural seed with the best validation score is reproducibly the worst out of range
   (significant in two independent evaluations and three profiles); (c) one-DMRS seed outliers
   above the training speed.
4. Practical relevance: the learned receivers beat the practical LMMSE by large margins out of
   range only because the practical LMMSE uses mismatched statistics. Against a receiver that
   knows the statistics they lose.
5. Methods pitfalls: Sionna's separable LMMSE understates the genie baseline by 1.75-2.58 dB at
   1500-2000 ns; the DMRS CFO estimator costs 3 dB at 60 m/s.
