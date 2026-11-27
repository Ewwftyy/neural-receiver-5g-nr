# Revision experiments: plan written before running (2026-11-15)

Paper 1 was rejected by IEEE WCL. These runs answer the reviewers' technical points and
decide what both papers (paper 1 and the detector letter) can still claim. Nothing here is
tuned on the new data; the decision rules below are fixed now.

## Code changes (all checked on CPU before release)
- `nrx/time_channel.py`: waveform-level TDL channel with the standard NR cyclic prefix
  (15.36 MHz sampling; CP 36 samples = 2.34 us, 44 samples = 2.86 us for symbol 0 of each
  slot). Same CIR draws and normalization as Sionna's OFDMChannel. Neighbouring slots carry
  random 16QAM data. Check: with 1 ns delay spread the residual is 72 dB below the signal.
- `nrx/config.py`: scenario field `domain` ("freq" default, "time").
- `nrx/dd.py`: decision-directed classical receiver (LMMSE from pilots, decode, re-encode,
  2D LMMSE re-estimation using all occupied resource elements, 2 rounds).
- `scripts/evaluate.py`: `--models name=ckpt ...` (many receivers on the same slots),
  `--domain freq|time|both`, `--scenario`, receivers `dd_practical_cfo`, `dd_genie_cfo`.
- `scripts/detect_stream_v2.py`: `--domain`.
- `scripts/complexity.py`: adds the classical front end (CFO, LS, interpolation, LMMSE,
  demapping) to the FLOP count and measures its latency.
- New: `check_time_domain.py`, `summarize_revision.py`, `run_revision.ps1`.

## Models
- New: full neural receiver trained for 100,000 steps (width 64, dilations 1,2,3,2,1,1, same
  optimizer and cosine schedule), seeds 42, 1, 2, 3, narrow (30-300 ns) and wide (30-1000 ns):
  `runs/neural100k_seed*`, `runs/neural100k_wide_ds_seed*`. This matches the hybrid receivers,
  which were already trained for 100,000 steps.
- Existing: hybrid 100k, seeds 42, 1, 2, 3, both ranges; the old 50k neural (seed 42) is
  evaluated alongside to show whether the shorter training changed anything.

## Evaluation
TDL-C, 3 m/s, CFO up to 2% and IQ imbalance (1 dB, 5 deg) on every slot; delay spreads 100,
300, 1000, 1500, 2000 ns; frequency-domain (fd) and time-domain (td) channel; Eb/N0 0-20 dB in
0.5 dB steps; each point runs until 100 block errors or 10,000 blocks. All receivers see the
same slots. Receivers: LS, practical LMMSE (training-mix statistics), genie LMMSE (scenario
statistics), practical DD, genie DD, 8 neural, 8 hybrid, 2 old neural.
Threshold = Eb/N0 at 10% BLER by log-linear interpolation between the two grid points around
the crossing. Spread over seeds: mean and 95% t-interval (n = 4).

## Questions and decision rules
1. Frequency vs time domain. Report the td - fd shift for every receiver. Paper 1's claim that
   the wide-trained neural receiver beats the genie LMMSE at 2000 ns is kept only if, in the
   time domain, its mean gap is below 0 and the 95% interval excludes 0. Otherwise the claim is
   removed or narrowed to what the data supports.
2. Matched training. Hybrid minus neural (both 100k), paired by seed, every delay spread and
   domain. Any efficiency or accuracy comparison in the paper uses only these matched pairs.
3. Decision-directed baseline. "Learned beats classical" is stated only against the best
   classical receiver at that point (lowest threshold among LS, practical LMMSE, genie LMMSE,
   practical DD, genie DD), and only where the 95% interval of the gap excludes 0.
4. Does the "lost" condition survive the time domain? At the detector's operating points
   (1500 ns, 8 dB; 2000 ns, 11-13 dB) compare the narrow neural receiver's pass rate with LS,
   using the 2-point rule.
5. Detector in the time domain. The frozen rule (results/detect_confirm/RULE.md) is applied
   unchanged to new streams simulated in the time domain (new seeds 9101-9103, monitored
   receivers: 100k neural, seed 42). Pass criteria as in RULE.md. If no stream is labelled
   lost, the report says detection could not be tested in the time domain.

## Changes after seeing data
(none yet)
