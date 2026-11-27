# v4 results against the pre-written plan (2026-11-09)

Rule unchanged. Only change after data: the policy figure's y-axis headroom (labels were clipped).

## 1. Three-second window
Lost runs: 99/100 caught within 1 s, 100/100 within 3 s, none early; median delay 310 ms.
The v3 misses were slow detections, not missed ones. Fine controls: 0/40 alarms.

## 2. Hybrid receiver as the monitored receiver
No lost run: the narrow-trained hybrid stays ahead of LS even at 1500-2000 ns (0.98 vs 0.94,
0.97 vs 0.92), so this suite tests false alarms only. 0/70 fine runs alarmed. LS-only rate
0.000-0.015% of slots: failure nesting holds for the hybrid architecture.

## 3. New failure causes (impair suite) - design shortfall
At the planned Eb/N0 of 8 dB, phase noise, IQ imbalance and clipping left both receivers at
99.3-100% pass rate (ties, no information), and interference hurt both receivers but the
monitored one stayed ahead (fine). No lost run was created, so this suite does not test
detection. False alarms 0/60 fine, 0/120 tie. Under interference the LS-only rate rose to about
0.03-0.05% of slots (about 10x the clean rate), and the impair group misses the 1e-4 criterion
(63 in 600,000 slots, upper bound 1.3e-4). Pooled over all suites the criterion is met (7.3e-5).

## 4. Measured channels (DICHASUS)
0/60 fine runs alarmed. LS-only rate 0.010-0.020% of slots on measured channels, higher than on
TDL (about 0.003%) but within the criterion (upper bound 9.8e-5).

## Comparison with Elnashar's detect-and-rollback (R5, R5c), reproduced as published
Pass rate after the change, pooled over suites:
- lost runs: always neural 0.886, always LS 0.927, R5 0.927, R5c 0.896, shadow rule 0.923,
  per-slot oracle 0.938
- fine runs: always neural 0.691, always LS 0.431, R5 0.509, R5c 0.580, shadow rule 0.691,
  per-slot oracle 0.691
The shadow rule matches R5 within 0.4 points when the receiver is lost and keeps every slot of
the neural receiver's advantage when it is not, where R5 loses 18 points and R5c 11 points.
R5 and R5c need the classical receiver on every slot; the shadow rule decodes LS on 10%.
R5 uses tau = 0.05, the published default; Elnashar reports that no single tau suits all cases.
