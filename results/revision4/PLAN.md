# Revision run 4: plan written before running (2026-11-26)

## Why
Run 3 (results/revision3/RESULTS.md) failed its repeat rule narrowly. Out of range, the narrow
neural thresholds moved by up to 0.41 dB between runs 1 and 3. The spread of the four narrow seeds
at 1500 ns came out at 0.49 dB, not 1.09 dB. Our reading is that the 10% threshold is imprecise on
flat BLER curves when each point stops at about 100 block errors (about +-0.2 dB per run). The
ranking did repeat: seed 3 was the worst narrow neural receiver in both runs and on three
profiles. But "one outlier in four networks" is a small sample, and the seed comparisons in run 3
used an unpaired test. Run 4 is meant to settle these questions. It is not a repeat of run 3.

## What is new in the code (tested before the run)
- `evaluate.py --fixed-blocks N --save-blocks f.npz --ebno ...`: every receiver runs exactly the
  same N blocks at every point, with no early stop, and the error flag of every block is saved.
  This is what makes paired tests possible. The old adaptive mode was re-run on a small case and
  gives byte-identical output to the run-3 code.
- `perfect_csi_own` and `perfect_csi_isi` receivers (step 4).
- `val_bmd.py`: in-range validation score on a 32x larger shared validation set.
- `analyze_rev4.py`: applies the rules below to the raw block flags.
- `verify_rev4.py`: 7 known-answer tests, including the whole analysis on synthetic data with a
  planted outlier (must be found) and without one (must report none). All pass on CPU. The run
  starts with these, the 27 tests of verify_all.py and the 13 sanity checks; any failure stops it.

## Steps
1. Train six more narrow neural receivers, seeds 4-9, with exactly the settings of seeds 42/1/2/3
   (configs/base.json, neural, width 64, dilations 1,2,3,2,1,1, 100k steps). This gives 10
   narrow seeds. The wide receivers stay at 4 seeds.
2. `val_bmd.py` on all 14 receivers: 256 batches x 64 slots from the training mix, seed 2024.
3. Perfect-CSI test: TDL-C 100/1500/2000 ns, time domain, no impairments, receivers perfect_csi,
   perfect_csi_own, perfect_csi_isi, dd_oracle_genie, lmmse_empirical; Eb/N0 1.5-5.5 dB in 0.5 dB
   steps; 10240 blocks per point; evaluation seed 888.
4. Precision block: 10 narrow + 4 wide neural receivers, LS, genie LMMSE and genie DD on the same
   blocks; 10240 blocks per point; evaluation seeds 888 and 999 (independent slots, both new);
   0.5 dB steps over these windows:

   | Scenario | Window (dB) | Fixed point (dB) |
   |---|---|---|
   | delay_tdlC_100ns (in range) | 1.5-4.0 | 2.5 |
   | delay_tdlC_300ns (in range) | 2.0-4.5 | 3.0 |
   | delay_tdlC_1500ns | 3.5-9.0 | 7.0 |
   | delay_tdlC_2000ns | 3.5-12.5 | 10.0 |
   | profile_tdlA_1000ns | 2.5-11.0 | 9.0 |
   | profile_tdlB_1000ns | 2.5-9.0 | 7.0 |

   Impairments as in run 3 (CFO up to 2%, IQ imbalance 1 dB / 5 deg, CFO stage on). The fixed
   points were chosen from run-3 curves so that the narrow receivers are near 10% BLER there.

## Decision rules (applied by analyze_rev4.py; thresholds = first 10% crossing)
- R1 stability: the thresholds from evaluation seeds 888 and 999 agree within 0.10 dB for at least
  95% of receiver/scenario pairs. Pairs that differ by more are not quoted as thresholds; their
  fixed-point BLER is used instead.
- R2 in-range agreement: at 100 and 300 ns the 10 narrow seeds span at most 0.15 dB (pooled
  thresholds). If this fails, the paper cannot say the seeds are indistinguishable in range.
- R3 outliers: at each out-of-range scenario's fixed point, each narrow seed is compared with the
  median seed by an exact paired McNemar test, Holm-corrected over all 36 tests. A seed is an
  outlier in a scenario if it is significantly worse (adjusted p < 0.05) and its threshold is at
  least 0.3 dB worse. It is an outlier overall if this holds in at least 3 of the 4 scenarios.
  The paper reports the count k of 10, whatever it is (including 0).
- R4 seed 3: "replicated" only if seed 3 is an outlier overall under R3.
- R5 spread: in every out-of-range scenario, the span of the 10 narrow thresholds is at least 3x
  the largest in-range narrow span and at least 3x the wide span in the same scenario. If R5
  fails, the paper does not claim that narrow training makes seeds disagree out of range.
- R6 validation: Spearman correlation (10 narrow seeds, permutation p-value) between the large-set
  validation score and the out-of-range fixed-point BLER. "Validation predicts out-of-range
  rank" is claimed only if the correlation has the right sign with p < 0.05 in at least 3 of 4
  scenarios. Otherwise the paper says no relation was found with 10 seeds, and does not claim
  that validation cannot predict it. Same table for the training-log validation score and the
  in-range BLER at 100/300 ns (reported, no rule).
- R7 perfect CSI: (a) perfect_csi_own within 0.05 dB of Sionna's perfect_csi in all three
  scenarios (code check); (b) at 100 ns perfect_csi_isi within 0.05 dB of perfect_csi; (c) the
  explanation "perfect CSI is overconfident because it ignores the interference from echoes
  beyond the CP" is accepted only if, at both 1500 and 2000 ns, perfect_csi_isi is within 0.1 dB
  of (or better than) dd_oracle_genie and at least 0.1 dB better than perfect_csi. If (c) fails,
  the paper does not offer an explanation.

## What run 4 can change in the paper
Any learned-receiver claim about seeds, spread or validation is taken from run 4 under the rules
above. Comparisons with genie LMMSE and genie DD at these six scenarios use run 4's pooled
thresholds (about 20k blocks per point). Everything else stays as in run 3.

## Changes after seeing data
(none yet)
