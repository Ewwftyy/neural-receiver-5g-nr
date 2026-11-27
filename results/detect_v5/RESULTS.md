# v5 results (2026-11-09)

Stage 1 screen: 0 of 54 conditions lost. In every condition (phase noise 2-3 deg, IQ 5 dB/25 deg,
clipping 0-1 dB, CFO 5% and 8%, data-only interferer at SIR 10 and 5 dB, pilot-contaminating
interferer at SIR 15 dB; Eb/N0 4 and 6 dB; narrow neural, wide neural, narrow hybrid) the monitored
receiver was as good as LS or better: from equal (CFO, both receivers use the same classical CFO
correction) to 32 points better (heavy clipping). Stage 2 did not run, as planned.

Shadow rule on the screen streams (each 4 x 2000 slots, all fine or tie): 0/216 runs alarmed.

Base rate of LS-only slots under these impairments: 0.05% overall (214 in 432,000 slots), up to
0.2-0.4% under heavy clipping and data interference, against about 0.003% on clean TDL channels.
At 0.375% per slot, a Poisson estimate gives roughly 0.7% chance per 1000-slot window of reaching
3 events, i.e. on the order of tens of false alarms per hour in sustained operation at that
impairment level. The 2-second screen streams are too short to observe this directly.

Finding: in this setup, nothing tested except delay-spread mismatch under narrow training made a
neural receiver worse than LS. Limitation: under severe hardware impairments or interference,
failure nesting weakens and the fixed threshold of 3 would need recalibration for a low false-alarm rate.
