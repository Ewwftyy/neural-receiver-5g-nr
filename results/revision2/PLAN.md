# Second revision run: plan written before running (2026-11-17)

Purpose: close the remaining gaps for the rewritten paper 1. Everything uses the time-domain
channel with the NR cyclic prefix (except measured channels, which are frequency responses),
matched training (100k steps), 4 seeds, and the decision-directed baselines. Rules below are
fixed before any data exists. Results go to results/revision2/<block>/.

## Blocks
B1 length    TDL-C 100-2000 ns: 50k-step neural receivers, seeds 42, 1, 2, 3, narrow and wide
             (existing checkpoints), compared with the 100k-step receivers of revision run 1.
B2 profiles  TDL-A, TDL-B, TDL-D at 300, 1000, 2000 ns, 3 m/s; all 16 matched receivers.
B3 mobility  TDL-C 100 ns at 30, 45, 60 m/s (training covered 0-15 m/s); all 16 matched receivers.
B4 measured  DICHASUS ad25, clean and impaired; all 16 matched receivers.
B5 sparse    One DMRS symbol: train neural and hybrid (100k steps) seeds 1, 2, 3 in addition to the
  pilots     existing seed 42; evaluate TDL-C 100 ns at 3-45 m/s and TDL-D 300 ns at 30 m/s.
B6 LoS       TDL-D 300 ns, 30 m/s, no impairments: LMMSE with analytical statistics, with and
             without CFO compensation, against empirical (genie) statistics.

## Decision rules
1. Training length (B1 + run 1). "In-range validation does not reveal out-of-range behaviour" is
   claimed only if, paired by seed, the 50k and 100k neural receivers differ by less than 0.1 dB
   at 100 and 300 ns for every seed, and the mean difference at 2000 ns has a 95% interval that
   excludes 0.
2. Spread over seeds. Reported as max minus min over the 4 seeds, inside and outside coverage.
3. Profiles (B2). For each profile, the wide-trained receivers are compared with genie DD and with
   the best practical receiver (LS, practical LMMSE, practical DD). Any profile where the run-1
   TDL-C conclusions do not hold is reported as a limit of those conclusions, not dropped.
4. Mobility (B3). Same comparisons; speeds 30-60 m/s are outside the training range.
5. Measured (B4). Report gaps to genie LMMSE and genie DD; no claim beyond "transfer" unless a
   gap's 95% interval excludes 0.
6. Sparse pilots (B5). The original paper's claim (a large gain over the best classical receiver
   at 20-30 m/s) is kept only against genie DD, with a 95% interval that excludes 0. If DD closes
   the gap, the paper says the gain came from using data resource elements, which DD also does.
7. LoS pitfall (B6). Called a pitfall only if the analytical-statistics LMMSE loses more than
   0.3 dB with CFO compensation than without.

## Changes after seeing data
(none yet)
