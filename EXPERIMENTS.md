# Experiments

> **Note (November 2026).** The experiments and result files listed here predate the corrected
> genie LMMSE baseline (see the correction in `README.md`). Statements that the learned receivers
> beat genie LMMSE come from Sionna's separable estimator and are superseded by
> `results/revision3/RESULTS.md`.

Every command is run from the `scripts` directory. Replace `python` with the full path to your
environment's interpreter if it is not activated. Approximate times are for an RTX 4050 laptop GPU.

## 0. Correctness

```bash
python sanity_checks.py          # 13 checks, all must print PASS
python make_configs.py           # writes the sweep and one-DMRS configs
```

## 1. Baseline training (two DMRS symbols, delay spread 30-300 ns)

```bash
python train.py --config ../configs/base.json --model hybrid --steps 100000 --out ../runs/hybrid_100k          # ~2.7 h
python train.py --config ../configs/base.json --model neural --width 64 --dilations 1,2,3,2,1,1 --steps 50000 --out ../runs/neural   # ~1.9 h
python plot_training.py --log ../runs/hybrid_100k/train_log.csv --out ../figures/hybrid_training.png
```

## 2. Main evaluation (7 scenarios, 7 receivers)

```bash
python evaluate.py --config ../configs/final_eval.json --neural ../runs/neural/best.pt --hybrid ../runs/hybrid_100k/best.pt --out ../results/final_eval.csv    # ~55 min
python plot_results.py --csv ../results/final_eval.csv --outdir ../figures/final
python summarize_results.py --csv ../results/final_eval.csv --out ../results/final_summary.csv
```

## 3. Robustness sweeps (speed 10-60 m/s, delay spread 100-2000 ns)

```bash
python evaluate.py --config ../configs/eval_sweep.json --neural ../runs/neural/best.pt --hybrid ../runs/hybrid_100k/best.pt --out ../results/eval_sweep.csv      # ~1 h
python evaluate.py --config ../configs/eval_extreme.json --neural ../runs/neural/best.pt --hybrid ../runs/hybrid_100k/best.pt --out ../results/eval_extreme.csv  # ~20 min
python plot_sweep.py --csv ../results/eval_sweep.csv ../results/eval_extreme.csv --outdir ../figures/sweep
python summarize_results.py --csv ../results/eval_sweep.csv ../results/eval_extreme.csv --out ../results/sweep_summary.csv
```

## 4. Training coverage experiment (delay spread 30-1000 ns)

Tests whether the failure outside the training range is caused by coverage or by architecture.

```bash
python train.py --config ../configs/base_wide_ds.json --model neural --width 64 --dilations 1,2,3,2,1,1 --steps 50000 --out ../runs/neural_wide_ds
python train.py --config ../configs/base_wide_ds.json --model hybrid --steps 100000 --out ../runs/hybrid_wide_ds
python evaluate.py --config ../configs/eval_sweep.json --neural ../runs/neural_wide_ds/best.pt --hybrid ../runs/hybrid_wide_ds/best.pt --out ../results/eval_sweep_wide_both.csv
python evaluate.py --config ../configs/eval_extreme.json --neural ../runs/neural_wide_ds/best.pt --hybrid ../runs/hybrid_wide_ds/best.pt --out ../results/eval_extreme_wide_both.csv
python summarize_results.py --csv ../results/eval_sweep_wide_both.csv ../results/eval_extreme_wide_both.csv --out ../results/wide_both_summary.csv
python plot_sweep.py --csv ../results/eval_sweep_wide_both.csv ../results/eval_extreme_wide_both.csv --outdir ../figures/paper
```

## 5. Sparse pilots (one DMRS symbol per slot)

```bash
python train.py --config ../configs/base_1dmrs.json --model hybrid --steps 100000 --out ../runs/hybrid_1dmrs
python train.py --config ../configs/base_1dmrs.json --model neural --width 64 --dilations 1,2,3,2,1,1 --steps 100000 --out ../runs/neural_1dmrs
python evaluate.py --config ../configs/eval_1dmrs.json --neural ../runs/neural_1dmrs/best.pt --hybrid ../runs/hybrid_1dmrs/best.pt --out ../results/eval_1dmrs.csv
python evaluate.py --config ../configs/eval_1dmrs_wide.json --neural ../runs/neural_1dmrs/best.pt --hybrid ../runs/hybrid_1dmrs/best.pt --out ../results/eval_1dmrs_wide.csv
python summarize_results.py --csv ../results/eval_1dmrs.csv ../results/eval_1dmrs_wide.csv --out ../results/1dmrs_summary.csv
python plot_sweep.py --csv ../results/eval_1dmrs.csv ../results/eval_1dmrs_wide.csv --outdir ../figures/sweep_1dmrs
```

## 6. Seed robustness

```bash
python train.py --config ../configs/base_wide_ds.json --model neural --width 64 --dilations 1,2,3,2,1,1 --steps 50000 --seed 2 --out ../runs/neural_wide_ds_seed2
python evaluate.py --config ../configs/eval_extreme.json --neural ../runs/neural_wide_ds_seed2/best.pt --hybrid ../runs/hybrid_wide_ds/best.pt --out ../results/eval_extreme_seed2.csv
python summarize_results.py --csv ../results/eval_extreme_seed2.csv --out ../results/extreme_seed2_summary.csv
```

## 7. Complexity

```bash
python complexity.py --config ../configs/base.json --neural ../runs/neural/best.pt --hybrid ../runs/hybrid_100k/best.pt --out ../results/complexity.json
```

## Result files and what they support

| File | Supports |
|---|---|
| `results/final_summary.csv` | Learned receivers match genie LMMSE inside the training range |
| `results/sweep_summary.csv` | Failure of the narrow-trained neural receiver at large delay spread |
| `results/wide_both_summary.csv` | Training coverage fixes it; both learned receivers beat genie LMMSE at 1500-2000 ns |
| `results/1dmrs_summary.csv` | Large gains with sparse pilots and mobility |
| `results/extreme_seed2_summary.csv` | The advantage reproduces with a second training seed |
| `results/complexity.json` | Parameter and FLOP counts |
