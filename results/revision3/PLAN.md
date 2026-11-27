# Check run (revision 3): plan written before running (2026-11-25)

## Why
Before submitting, five weak points were listed: shaky 2000 ns thresholds; the 100k neural
results measured only once; genie DD losing to practical DD (one DMRS, 30 m/s); all receivers
converging at 60 m/s; and the decision-directed (DD) code never tested against a known answer.

## Found while preparing this run (CPU checks, before any GPU run)
1. The DD code passes a known-answer test: re-estimating from the TRUE transmitted grid gives a
   channel error of -28.5 dB and no block errors (one DMRS, 30 m/s, 6 dB).
2. BUG IN THE BASELINE: the "LMMSE" receivers used Sionna's PUSCHLMMSEChannelEstimator, which
   interpolates in separate frequency and time steps. With the true statistics it hits an error
   floor at long delay spreads: TDL-C 1500 ns, normalized MSE -11.6 dB at both 6 and 10 dB, against
   -16.6 and -19.3 dB for the exact joint LMMSE with the same statistics (2000 ns: -10.8 vs -18.1).
   With one DMRS at 30 m/s it was even worse with the true statistics than with the training-mix
   statistics (-6.8 vs -7.7 dB), which explains "genie DD worse than practical DD" (DD's first pass
   used the same estimator). At 100 ns the two agree within 0.7 dB.
   Fix: nrx/lmmse2d.py implements the exact joint LMMSE (all DMRS resource elements with a
   non-zero pilot, pilot power accounted for). All LMMSE receivers and the first pass of DD now
   use it. Sionna's estimator is kept as lmmse_sep_* for reference only. Effect on BLER (CPU, TDL-C
   1500 ns, no impairments): genie LMMSE reaches 10% BLER near 4 dB instead of about 5.6 dB.
   Learned receivers are not affected (the hybrid uses LS, the neural receiver no estimator).

3. Verification suite (scripts/verify_all.py, 27 known-answer tests, all passing on CPU before
   the run): time-domain channel against an independent numpy implementation (difference 1e-6,
   echoes up to 6x the CP); fractional delays inside the CP give y = h x (-99 dB); NR CP lengths;
   noise variance and channel energy; joint LMMSE estimate and error variance against a float64
   brute force; genie LMMSE at least as accurate as practical and its predicted error matching
   the measured error (1500 ns, 60 m/s, one DMRS 30 m/s); DD from the true grid close to perfect
   CSI; DD not worse than its first pass; CFO estimator on a known CFO; Doppler following
   Clarke/Jakes; threshold extraction; confidence intervals. One test first failed because it
   compared the time correlation AFTER the per-slot power normalization (which both channel
   models apply, as Sionna's OFDMChannel does) with Jakes; the raw path gains match Jakes exactly
   (0.879 vs 0.879 at lag 9), so the test was corrected, not the code. The paper states the
   normalization. The suite and the original 13 sanity checks run first on the GPU machine.
4. Consistency fix: with --domain time, the practical receivers' training-mix statistics are now
   measured through the time-domain channel as well (before: frequency-domain).
5. Thresholds: where a BLER curve crosses 10% more than once (interference floors at 2000 ns), the
   first crossing is reported.

## Blocks (all time domain unless stated; evaluation seed 777 = new, independent slots)
A oracle    known-answer test: perfect-CSI receiver vs DD re-estimated from the true grid, plus
            LS, genie LMMSE and genie DD; TDL-C 100/1500/2000 ns, 60 m/s; one DMRS 3 and 30 m/s.
B diag      channel-estimate error (NMSE) and BLER for each estimator: one DMRS 30 m/s, TDL-C
            1500 and 2000 ns, 60 m/s (no impairments).
C speed60   60 m/s with and without the DMRS-based CFO stage, clean and impaired.
D1 tdlc     TDL-C 100-2000 ns with all 16 matched receivers and the 8 50k-step receivers; doubles
            as the independent repeat of revision run 1 for the learned receivers.
D2 tdlc_fd  same, frequency-domain channel, classical receivers only (cyclic-prefix section).
D3-D7       one DMRS, profiles, mobility, measured, LoS pitfall: as in revision run 2, with the
            corrected LMMSE.

## Decision rules
1. Known answer: the DD code is accepted if DD from the true grid is within 0.3 dB of the
   perfect-CSI receiver at 100 ns.
2. Repeat: learned-receiver conclusions stand if, at 100-1500 ns, every learned receiver's
   threshold moves by less than 0.15 dB between runs, the narrow neural seed spread at 1500 ns
   stays above 0.5 dB, and the wide spreads stay below 0.2 dB.
3. 60 m/s: the CFO stage is named as the cause only if, on the clean channel, LMMSE without it is
   at least 1 dB better than with it.
4. All paper claims that compare with LMMSE or DD receivers are re-derived from run 3 and the
   paper is changed wherever the numbers change, including the main claim.

## Changes after seeing data
(none yet)
