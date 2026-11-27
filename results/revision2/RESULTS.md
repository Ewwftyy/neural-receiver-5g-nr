# Second revision run: results against the pre-written rules (2026-11-18)

All blocks finished (run_log_20261117_170902.txt, 851 min). No rule, threshold or code changed
after seeing data. Eb/N0 at 10% BLER, time-domain channel; learned: mean over 4 seeds [range].

Evaluation precision (found while checking): where BLER curves flatten near 10% (long delay
spreads with interference from echoes beyond the CP), the 10% threshold is ill-conditioned. LS at
TDL-C 2000 ns gave 11.14 dB in run 1 and 10.48 dB here; the 50k seed-42 neural receiver 13.66 vs
12.95 dB. At 1500 ns and below, the same receivers agree to 0.02-0.06 dB across runs. 2000 ns
results are therefore backed by BLER at fixed Eb/N0 with Wilson intervals.

1. Training length: rule NOT met as written. 50k minus 100k (paired by seed, across runs) is
   0.07-0.08 dB at 100 ns and 0.04-0.14 dB at 300 ns (seed 42: 0.14 > 0.1). At 1500 ns the 50k
   receivers need 8.25 dB [8.14, 8.35] against 6.96 [6.59, 7.68] (+1.29), at 2000 ns 13.47
   [12.95, 14.57] against 9.82 (+3.65). Validation BMD ranks 50k below 100k correctly; it does not
   indicate that the out-of-range gap is 10-25 times the in-range gap. Claim reworded accordingly.
2. Seed spread (max-min): reported per scenario (summary.csv in each block).
3. Profiles: TDL-A/B at 1000 ns repeat the TDL-C picture: narrow neural spread 1.30 (A) and
   0.95 dB (B), mean worse than LS (+0.66, +0.32 dB); wide neural matches genie DD (-0.06+-0.05,
   +0.01+-0.07) with spread <= 0.09 dB. At 2000 ns only wide receivers and genie DD reach 10%;
   wide neural is behind genie DD by 1.26+-0.06 (A) and 0.34+-0.05 dB (B): a limit of the TDL-C
   conclusion. TDL-D (line of sight, not in training): spread <= 0.08 dB everywhere, learned
   within 0.2-0.8 dB of genie; delay spread matters little.
4. Mobility (2 DMRS, 30-60 m/s, training 0-15): seed spread <= 0.08 dB. Learned within 0.03-0.25
   dB of genie LMMSE, 0.10-0.55 dB behind genie DD at 30-45 m/s. At 60 m/s every receiver using
   the DMRS-based CFO stage needs 7.3-7.4 dB (LS, genie LMMSE, all learned); genie DD 5.13 dB.
5. Measured (DICHASUS): learned 0.09-0.21 dB behind genie LMMSE and 0.07-0.21 dB behind the best
   practical receiver (intervals exclude 0); seed spread <= 0.04 dB. Transfer only.
6. Sparse pilots: rule NOT met at 20 m/s (neural vs genie DD -0.54+-0.87 dB). The earlier
   4.08 dB claim was against LMMSE; DD recovers it. At 30 m/s the neural receiver beats genie DD
   by 3.64+-1.61 dB and practical DD by 2.16+-1.61 dB, with spread 2.2 dB. TDL-D 30 m/s: genie DD
   and genie LMMSE beat both learned receivers by 2.0-2.4 dB (spread 2.8 dB). At 45 m/s nothing
   reaches 10% except one neural seed (15.94 dB). Hybrid one-DMRS receivers vary by 0.39-0.54 dB
   across seeds even at 3-10 m/s.
7. LoS pitfall: confirmed. Analytical-statistics LMMSE 2.46 dB without CFO compensation, 3.24 dB
   with it (0.78 > 0.3); genie (empirical) 2.46 dB; LS 3.09 dB.
