# v3 results against the pre-written criteria (2026-11-07)

Sanity check: passed. Per-slot pass rates match the independent simulator (neural 0.833 vs
0.842, LS 0.531 vs 0.531); slot-to-slot correlation 0.018 independent vs 0.996 correlated
(Clarke/Jakes theory 0.997).

## Fallback = LS
- Detection within 1 s: 94/100 lost runs, none early. Criterion (>= 95%): NOT MET, by one run.
  Misses: 1500 ns 2/20, 2000 ns at 12 dB 1/20, at 13 dB 2/20, with SNR drop 1/20. Streams end
  1 s after the change, so later detections could not be observed.
- False alarms: 0/372 fine runs, including 12 long runs and all Doppler and pilot-layout runs. MET.
- In-competence LS-only rate: 73 in 2.64 million slots, 95% upper bound 3.5e-5. MET.
- Burstiness under correlated channels: variance/mean 1.00 (Poisson). Correlation did not make
  LS-only events cluster.
- Doppler (100, 150 m/s) and pilot-layout (2 -> 1 DMRS) mismatch: in every case the neural
  receiver stayed better than LS, so no run was labelled lost and none alarmed. These axes
  therefore test false alarms only, not detection.

## Fallback = practical LMMSE
- In range this fallback is about as good as the neural receiver (0.98 vs 0.98 pass), so the
  in-competence fallback-only rate is 0.3-0.5% of slots, about 100x the LS rate. Criterion
  (<= 1e-4): NOT MET. False alarms 3/450 fine runs: NOT MET. Empirical share of fine windows
  reaching the alarm count: 1.6e-3.
- The frozen threshold does not transfer to a fallback that is not clearly weaker in range.

No rule or threshold was changed after seeing this data.
