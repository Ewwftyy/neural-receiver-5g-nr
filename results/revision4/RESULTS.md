# Revision run 4: results and interpretation

Run: 2026-11-28 to 2026-12-01 (stopped once on 2026-11-28 for GPU temperature and resumed;
finished blocks are not rerun). All 47 checks passed at both starts. Automatic evaluation of the
pre-registered rules: `RESULTS_auto.md`; tables: `thresholds.csv`, `outlier_tests.csv`,
`validation_correlation.csv`.

## Verdicts against PLAN.md

| Rule | Outcome |
|---|---|
| R1 threshold stability (95% of pairs within 0.1 dB) | FAIL: 90.2%. All 10 failing pairs are narrow neural receivers out of range (largest 0.31 dB). Every wide and classical threshold, and every in-range threshold, is stable |
| R2 in-range agreement of 10 narrow seeds (span <= 0.15 dB) | PASS: 0.012 dB at 100 ns, 0.053 dB at 300 ns |
| R3 outliers | 1 of 10 (seed 3) |
| R4 seed 3 replicates | REPLICATED: outlier in 4 of 4 scenarios (+0.62, +1.43, +1.11, +0.70 dB vs the median seed; adjusted p < 1e-160) |
| R5 spread out of range >= 3x in range and >= 3x wide | PASS: narrow span 0.85 / 2.08 / 1.71 / 1.06 dB, wide 0.03-0.09 dB, in range 0.05 dB |
| R6 large-set validation predicts out-of-range rank | NOT SHOWN: Spearman rho -0.10 to +0.05 (p > 0.78) |
| R7a/b perfect-CSI code checks | PASS |
| R7c "ignored interference" explains oracle > perfect CSI | NOT ACCEPTED: accounting for it moves perfect CSI by 0.02-0.07 dB only |

## Interpretation

- R1: even with 10,240 blocks per point, out-of-range narrow-neural thresholds move by up to
  0.31 dB between independent evaluations. These curves are so flat near 10% BLER that the
  threshold itself is a poor statistic there. This confirms the run-3 diagnosis. Per the rule,
  seed comparisons use paired BLER at the fixed points, and these pairs' thresholds are only
  quoted pooled (20k blocks) with that caveat. Spans in R5 (0.85-2.08 dB) are far above this noise.
- Underspecification, with the corrected numbers: ten networks trained identically except for the
  random initialization are indistinguishable in range (0.012 and 0.053 dB spans) and spread by
  0.85-2.08 dB out of range. Wide training removes the spread (<= 0.09 dB).
- The spread is mostly a continuum (seeds 5 and 6 consistently best, 8 and 9 somewhat worse) with
  one clear outlier: seed 3 is the worst network in all four out-of-range scenarios, in run 1,
  run 3 and run 4. The claim for the paper is "1 of 10", not "1 of 4".
- Validation: neither the training-log score nor a 32x larger validation set ranks the networks
  out of range. Large set: rho about 0. The best large-set seed (9) is below the median out of
  range.
- Exploratory, not pre-registered as a rule: the training-log score and the 100 ns BLER correlate
  negatively with out-of-range BLER (rho -0.60 to -0.73, p 0.02-0.08 uncorrected, 16 tests). That
  would mean slightly better in range goes with worse out of range. With 10 seeds and no
  correction this is a hint at most; the paper may mention it as such or leave it out.
- Gaps to genie LMMSE (pooled, about 20k blocks per point):

| Scenario | genie LMMSE | genie DD | narrow neural median (range) | wide neural |
|---|---|---|---|---|
| TDL-C 100 ns | 2.45 | 2.41 | 2.46 (2.46-2.47) | 2.47-2.48 |
| TDL-C 300 ns | 2.93 | 2.87 | 3.14 (3.11-3.16) | 2.93-2.94 |
| TDL-C 1500 ns | 4.16 | 4.05 | 6.84 (6.58-7.43) | 4.80-4.83 |
| TDL-C 2000 ns | 4.42 | 4.28 | 9.64 (9.01-11.09) | 5.38-5.47 |
| TDL-A 1000 ns | 3.60 | 3.50 | 8.06 (7.44-9.15) | 3.80-3.86 |
| TDL-B 1000 ns | 3.74 | 3.65 | 6.77 (6.40-7.46) | 3.88-3.94 |

- Perfect CSI vs re-estimation from the true grid (R7c): reported as an observation without an
  explanation.

## What changes in the paper
1. Seed claims come from run 4: 10 seeds, paired McNemar tests at fixed Eb/N0, Holm correction.
2. Main underspecification statement: in-range spread <= 0.05 dB, out-of-range spread 0.85-2.08 dB,
   one network reproducibly worst in every out-of-range scenario and in three independent
   evaluations, not identified by validation.
3. Methods note: 10% thresholds are unreliable on flat curves even with 10k blocks; use paired
   fixed-point tests.
4. Wide-training numbers in the six scenarios above use run 4's pooled values; the rest stay run 3.
