# Detector robustness test v3: plan written before running (2026-11-07)

The shadow rule is the one frozen in results/detect_confirm/RULE.md and is not changed here:
shadow decoding on every 10th slot; alarm when at least 3 of the last 100 shadow slots are
decoded by the fallback but not by the neural receiver; no decisions in the first 500 slots.

## What v3 adds
1. Time-correlated channels for every stream (corr_channel.py): one continuously evolving TDL
   fading process per stream phase, sampled per OFDM symbol, cut into slots, each slot
   normalised to unit power as in the main simulator. A sanity step first checks that the
   per-slot pass rates match the independent-draw simulator and that consecutive slots are
   correlated; the run stops if it fails.
2. New kinds of mismatch: speed jumps from 3 to 100 or 150 m/s (training covered 0-15 m/s),
   and a pilot-layout change from 2 to 1 DMRS symbols with the same trained weights. Control:
   the same layout change where the base station also switches to the receiver trained for
   1 DMRS (this must not alarm unless that receiver is worse than the fallback).
3. A second fallback, practical LMMSE (channel statistics from the 30-300 ns training mix),
   logged on every slot. Labels and the rule are evaluated separately for each fallback.

## Labels
Same 2-point rule as v2, derived from measured pass rates, per fallback.

## Pass criteria (same as the confirmation run), per fallback
- at least 95% of lost runs caught within 1 s, none before the change
- no alarm in any fine run
- in-competence fallback-only rate at or below 1 in 10,000 slots (95% upper bound)
Reported in addition: burstiness of fallback-only events (variance/mean per 100-shadow window,
1 = Poisson), the empirical share of fine windows that reach the alarm count, delays, ties.

## What counts as failure
If a criterion fails, it is reported as a failure of the rule under that condition. The rule is
not re-tuned on v3 data.

## Changes after seeing data
1. Sanity-check bug (2026-11-07, first attempt): per-slot pass rates matched (neural 0.833
   independent vs 0.842 correlated; LS 0.531 vs 0.531), but the check failed because the
   slot-to-slot correlation metric took the magnitude of each slot pair before averaging, which
   gives independent draws a positive bias (0.55 measured). The metric now averages the complex
   inner products first. The check also now compares the correlated value with the Clarke/Jakes
   theory, J0(2 pi fD x one slot) = 0.997 at 3 m/s; the generator measured 0.997. No stream
   data had been generated; the generator itself is unchanged.
