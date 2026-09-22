"""Plot validation BMD rate during training (learned receiver vs classical front end).

    python plot_training.py --log ../runs/hybrid/train_log.csv --out ../figures/hybrid_training.png
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--log", required=True)
parser.add_argument("--out", required=True)
args = parser.parse_args()

steps, val, classical, lr = [], [], [], []
with open(args.log) as f:
    for row in csv.DictReader(f):
        steps.append(int(row["step"]))
        val.append(float(row["val_bmd_rate"]))
        classical.append(float(row["val_bmd_rate_classical"]))
        lr.append(float(row["lr"]))

fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.plot(steps, val, color="tab:red", label="Learned receiver")
ax.plot(steps, classical, linestyle="--", color="tab:gray", label="Classical LS + LMMSE front end")
ax.set_xlabel("Training step")
ax.set_ylabel("Validation BMD rate (bits per coded bit)")
ax.set_title("Training progress")
ax.grid(True, alpha=0.3)

ax2 = ax.twinx()
ax2.plot(steps, lr, color="tab:blue", alpha=0.35, linewidth=1, label="Learning rate")
ax2.set_ylabel("Learning rate")

lines = ax.get_lines() + ax2.get_lines()
ax.legend(lines, [l.get_label() for l in lines], loc="lower right")
fig.tight_layout()
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
fig.savefig(args.out, dpi=200)
