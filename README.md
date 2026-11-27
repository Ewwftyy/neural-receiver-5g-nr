# Neural and hybrid receivers for 5G NR PUSCH

Link-level simulation of a 5G NR uplink (PUSCH) with 3GPP TDL channels, hardware impairments,
classical baselines, a fully convolutional neural receiver and a lightweight hybrid receiver.
The question studied is when learned receivers help, and how far their behaviour outside the
training range can be predicted from in-range tests.

Built on [Sionna](https://nvlabs.github.io/sionna/) 2.x with PyTorch.

## Correction to earlier versions of this repository

Up to November 2026 the "genie LMMSE" baseline used Sionna's `PUSCHLMMSEChannelEstimator`. That
estimator interpolates in frequency and then in time as two separate steps. Given the true channel
statistics it still has an error floor at long delay spreads (normalized MSE about -11.6 dB at
TDL-C 1500 ns for both 6 and 10 dB Eb/N0, against -16.6 and -19.3 dB for the exact estimator).
It is replaced by the exact joint time-frequency LMMSE in `nrx/lmmse2d.py`; Sionna's estimator is
kept as `lmmse_sep_*` for reference. With the corrected baseline, the earlier claim that learned
receivers beat genie LMMSE at 1500-2000 ns delay spread no longer holds. The tables in
`EXPERIMENTS.md` and the files directly under `results/` predate the correction.

## Current findings (revision run 3, `results/revision3/RESULTS.md`)

Eb/N0 needed for 10 % BLER after LDPC decoding; TDL-C, time-domain channel with the NR cyclic
prefix, CFO up to 2 %, IQ imbalance; mean of 4 training seeds. Gap to genie LMMSE, positive means
the learned receiver needs more power.

| Delay spread | Neural, narrow training (30-300 ns) | Neural, wide training (30-1000 ns) | Hybrid, narrow | Hybrid, wide |
|---|---|---|---|---|
| 100 ns | +0.03 dB | +0.02 dB | +0.15 dB | +0.16 dB |
| 300 ns | +0.22 dB | -0.03 dB | +0.16 dB | +0.12 dB |
| 1000 ns | +1.43 dB | +0.27 dB | +1.05 dB | +0.44 dB |
| 1500 ns | +2.91 dB | +0.67 dB | +1.76 dB | +0.90 dB |
| 2000 ns | +5.31 dB | +0.86 dB | +3.19 dB | +1.24 dB |

1. Inside the training range every learned receiver is within 0.22 dB of genie LMMSE on TDL-C,
   within 0.19 dB on TDL-A/B/D at 300 ns, and within 0.26 dB on measured indoor channels.
2. Outside it, narrow-trained receivers lose 1.4-5.3 dB to genie LMMSE. Wider training closes most
   of the gap on TDL-C but not on TDL-A/B (1.9-3.3 dB behind at 2000 ns).
3. Against a practical LMMSE (statistics from the training mix) the learned receivers win clearly
   out of range, because those statistics are wrong there.
4. In-range tests do not separate receivers that differ out of range. A 50k-step and a 100k-step
   network differ by 0.03 dB at 100 ns and by 3.8 dB at 2000 ns. One of four narrow seeds, the one
   with the best validation score, was the worst out of range in two independent evaluations.
   Revision run 4 (below) tests this with 10 seeds and paired statistics.
5. Two baseline pitfalls: the separable LMMSE above (1.75-2.6 dB at 1500-2000 ns), and DMRS-based
   CFO estimation at 60 m/s, which treats Doppler rotation between the two DMRS symbols as CFO
   and costs about 3 dB.

## Reproducing

Windows PowerShell, with the Python environment path set at the top of each `run_*.ps1`.

```powershell
pip install -r requirements.txt      # after installing PyTorch with CUDA from pytorch.org
cd scripts
python sanity_checks.py              # 13 checks of the transmit/receive chain
python verify_all.py                 # 27 known-answer tests (channel, LMMSE, DD, CFO, statistics)
python verify_rev4.py                # 7 tests of the run-4 code and analysis
cd ..
powershell -ExecutionPolicy Bypass -File .\run_revision3.ps1   # about 14 h on an RTX 4050 laptop
powershell -ExecutionPolicy Bypass -File .\run_revision4.ps1   # about 18 h, includes training
```

Each run script starts with the checks above and stops if any fails. Each one has a pre-registered
plan with its decision rules, written before the run: `results/revision3/PLAN.md`,
`results/revision4/PLAN.md`. Re-running a script resumes it.

## Main files

| File | Purpose |
|---|---|
| `nrx/system.py` | PUSCH transmitter, channels, noise, impairments |
| `nrx/time_channel.py` | Time-domain TDL channel with the NR cyclic prefix (inter-symbol interference from echoes beyond the CP) |
| `nrx/lmmse2d.py` | Exact joint time-frequency LMMSE channel estimator |
| `nrx/dd.py` | Decision-directed receiver (re-estimation from decoded data) |
| `nrx/classical.py` | LMMSE detection, CFO estimation, demapping and decoding helpers |
| `nrx/models.py` | Neural receiver (66,500 parameters) and hybrid receiver (17,224) |
| `nrx/external_channel.py` | Measured or ray-traced channels from `.npz` files |
| `scripts/train.py` | Training with validation and checkpoints |
| `scripts/evaluate.py` | Paired Monte Carlo BLER; adaptive or fixed-block mode with per-block error flags |
| `scripts/diag_estimation.py` | Channel-estimate error of each estimator |
| `scripts/summarize_rev2.py` | Thresholds, seed statistics and gaps per evaluation block |
| `scripts/analyze_rev4.py` | Applies the run-4 rules (paired McNemar tests, Holm correction, rank correlations) |
| `scripts/val_bmd.py` | Validation score on a large shared validation set |
| `tools/dichasus_to_npz.py` | Converts DICHASUS measurements to the simulated subcarrier grid |

## Receivers

- `ls_lin(_cfo)`: LS estimation with linear interpolation, with or without DMRS-based CFO removal.
- `lmmse_empirical_cfo` (genie LMMSE): exact joint LMMSE with the statistics of the test scenario.
- `lmmse_practical_cfo`: exact joint LMMSE with one set of statistics from the training mix.
- `dd_genie_cfo`, `dd_practical_cfo`: two rounds of decision-directed re-estimation.
- `perfect_csi`: true channel; not an upper bound under impairments or inter-symbol interference.
- Neural and hybrid receivers: names in the result files give training range and seed,
  e.g. `nn100_narrow_s3` (100k steps, 30-300 ns, seed 3).

## Setup and limitations

4 PRB (48 subcarriers), 30 kHz spacing, 14 symbols, 2 receive antennas, 16QAM (MCS 14), LDPC.
Channel taps are constant within an OFDM symbol, so Doppler inter-carrier interference is not
modelled (about -27 dB at 60 m/s). Channels are normalized per slot, as in Sionna's `OFDMChannel`.
Single user and single layer. The measured channels are indoor snapshots, so they carry no
long delay spreads and no intra-slot Doppler.

## Citation

See `CITATION.cff`.
