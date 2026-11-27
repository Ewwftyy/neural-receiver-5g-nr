# v5: looking for other ways a neural receiver becomes worse than LS (plan, 2026-11-09)

Rule unchanged (results/detect_confirm/RULE.md). Labels: 2-point rule against LS.

## Why
In v4 every non-delay-spread cause (phase noise, IQ, clipping, interference) left the monitored
receiver tied with or ahead of LS at 8 dB, so detection was only ever tested on one cause.

## Stage 1: screen (exploratory, seed 5001)
Monitored receivers: narrow neural, wide neural, narrow hybrid. Eb/N0 4 and 6 dB. Channel
TDL-C 100 ns, 3 m/s, time-correlated. Causes, all stronger than anything in training:
phase noise 2 and 3 degrees per sample; IQ imbalance 5 dB / 25 degrees; PA clipping at 0-1 dB;
CFO up to 5% and 8% of the subcarrier spacing (training: 2%); co-channel interferer that only
occupies data resource elements (no pilot contamination) at SIR 10 and 5 dB; interferer with the
same pilots at SIR 15 dB. 4 x 2000 slots per condition. A condition counts as "lost" if LS beats
the monitored receiver by more than 2 points and the difference is more than 2 standard errors
(paired, assuming only 1 slot in 20 is independent). The screen is deliberately lenient: a false
positive costs only confirmation time, because stage 2 re-labels every condition on new data.

## Stage 2: confirm (new seed 5002)
Every lost condition from stage 1 (at most 12, largest gap first) becomes a stream: 2000 clean
slots at the same Eb/N0, then 4000 slots with the cause, 10 repetitions. The frozen rule and the
policy comparison (always neural, always LS, Elnashar R5 and R5c, shadow rule, per-slot oracle)
are scored with analyze_v4.py. Pass criteria as before (95% caught within 3 s, none early).

## If stage 1 finds nothing
Then no cause tested here makes these receivers worse than LS. That is reported as a finding:
in this setup, "lost" arises only from delay-spread mismatch under narrow training.

## Changes after seeing data
(none yet)
