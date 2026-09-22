# Neural and hybrid receivers for 5G NR PUSCH

Standard-compliant 5G NR uplink (PUSCH) link-level simulation with 3GPP TDL channels and
hardware impairments, used to compare a fully convolutional neural receiver, a lightweight
hybrid receiver, and several classical baselines, including genie-aided LMMSE channel
estimation.

Built on [Sionna](https://nvlabs.github.io/sionna/) (PyTorch) and released for reproducibility.

## Main findings

All numbers are the Eb/N0 required for 10 % BLER after LDPC decoding. Negative means better
than the reference.

| Condition | Full neural | Hybrid (ours) | Practical LMMSE | Reference |
|---|---|---|---|---|
| Inside training range (dense pilots) | +0.03 to +0.15 dB | +0.05 to +0.15 dB | +0.05 to +1.53 dB | genie LMMSE |
| Delay spread 2000 ns (outside training) | **-0.90 dB** | **-0.89 dB** | did not reach 10 % BLER | genie LMMSE |
| One DMRS symbol, 20 m/s | **-4.08 dB** | -2.51 dB | reference | best classical |
| One DMRS symbol, 30 m/s | works (4.47 dB) | works (6.39 dB) | fails | - |

1. **Inside the training range, learned receivers only match a well-tuned classical receiver.**
2. **They win where classical assumptions break:** strong frequency selectivity, and sparse pilots
   with mobility.
3. **Generalization is set by training coverage, not architecture.** Widening the training delay
   spread from 30-300 ns to 30-1000 ns turned a 5.97 dB deficit at 2000 ns into a 0.90 dB
   advantage, costing at most 0.1 dB at speeds up to 45 m/s.
4. **The hybrid matches the full neural receiver** (within 0.05 dB) with 3.9x fewer parameters
   (17,224 vs 66,500) and FLOPs (21.6 M vs 85.0 M per slot).
5. **Baseline pitfall:** DMRS-based CFO compensation also removes the Doppler shift of a dominant
   line-of-sight path, invalidating the LMMSE correlation model and costing 0.84 dB. Comparing a
   neural receiver against such a baseline creates an apparent gain that does not exist.

## Receivers compared

- `ls_lin` / `ls_lin_cfo`: LS channel estimation, linear interpolation, LMMSE equalization,
  with and without classical CFO compensation.
- `lmmse_nominal_cfo`: LMMSE with analytical 3GPP TDL statistics (mismatched after CFO
  compensation on line-of-sight high-speed channels; see finding 5).
- `lmmse_empirical_cfo`: LMMSE with the empirical statistics of the test scenario measured after
  CFO compensation. Genie-aided, the strongest classical receiver.
- `lmmse_practical_cfo`: LMMSE with one fixed set of statistics from the training mix, used in
  every scenario. The realistic classical competitor.
- `perfect_csi`: genie propagation channel (not an upper bound under impairments).
- `neural`: fully convolutional receiver with dilated depthwise-separable residual blocks.
- `hybrid`: classical front end plus a learned residual LLR correction, zero-initialized so that
  it starts exactly at the classical receiver.

## Simulation setup

- 5G NR PUSCH, single user, single layer, 2 receive antennas
- 4 PRBs (48 subcarriers), 30 kHz subcarrier spacing, 14 OFDM symbols per slot, 3.5 GHz
- MCS index 14 (16QAM, code rate 0.54), 5G LDPC with CRC
- DMRS type A, one or two symbols per slot
- Channels: 3GPP TDL-A/B/C for training, TDL-C/D/E for testing
- Impairments: CFO up to 2 % of the subcarrier spacing, IQ imbalance up to 1 dB and 5 degrees,
  transmitter clipping 5-10 dB above RMS
- Metric: BLER after LDPC decoding, at least 100 block errors or 10,000 blocks per point

## Installation

Requires Python 3.12 and an NVIDIA GPU (tested on an RTX 4050 laptop, 6 GB).

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux:    source .venv/bin/activate
pip install --upgrade pip
# Install PyTorch with CUDA using the command from https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

## Quick start

```bash
cd scripts
python sanity_checks.py                                    # 13 correctness checks, all must pass
python train.py --config ../configs/base.json --model hybrid --steps 100000 --out ../runs/hybrid
python evaluate.py --config ../configs/final_eval.json --neural ../runs/neural/best.pt --hybrid ../runs/hybrid/best.pt --out ../results/eval.csv
python summarize_results.py --csv ../results/eval.csv --out ../results/summary.csv
python plot_sweep.py --csv ../results/eval.csv --outdir ../figures
```

Full command sequences for every experiment in the paper are in [EXPERIMENTS.md](EXPERIMENTS.md).

## Repository layout

| Path | Contents |
|---|---|
| `nrx/` | Simulation engine: system model, impairments, classical receiver, learned models, metrics |
| `scripts/` | Training, evaluation, plotting, complexity measurement, sanity checks |
| `configs/` | JSON configuration for every experiment |
| `runs/` | Trained checkpoints and training logs |
| `results/` | Evaluation CSVs and summary tables |
| `figures/` | Generated figures |

## Correctness

`scripts/sanity_checks.py` runs 13 checks before any experiment, including: the transmitter matches
Sionna's own PUSCH transmitter; simulated 16QAM over AWGN matches the textbook BER within 2 %;
the classical receiver reproduces Sionna's receiver LLRs (correlation 1.0000); IQ imbalance places
its mirror image at the mirrored subcarrier; CFO produces the physically predicted phase
progression and is removed by the estimator; empirical channel correlations match Sionna's
analytical TDL model; and gradients flow through the data-extraction path.

## Reproducibility notes

- Every experiment is fully described by a JSON config in `configs/`.
- Random seeds are fixed; the validation set is independent of the training seed, so runs with
  different seeds are directly comparable.
- Evaluation CSVs include 95 % Wilson confidence intervals for each BLER point.
- Measurement uncertainty: about 0.02 dB in the waterfall region, up to 0.3 dB at 2000 ns and
  1.2 dB at 60 m/s, where the curves are nearly flat. Differences below 0.1 dB are ties.

## Limitations

- Simulated 3GPP TDL channels only; no ray-traced or measured channels (an `.npz` adapter for
  external channels is included but untested with real datasets).
- Single user, single layer, 2 receive antennas, 4 PRBs.
- The one-DMRS experiments exclude CFO, because DMRS-based CFO estimation needs two DMRS symbols.
- Batch-size-1 GPU latency is dominated by overhead, so complexity is reported as parameters and
  FLOPs rather than latency.

## License

MIT, see [LICENSE](LICENSE).

## Acknowledgements

Built with [Sionna](https://nvlabs.github.io/sionna/) and [PyTorch](https://pytorch.org/).
