"""Convert one DICHASUS .tfrecords file into the .npz channel format used by nrx.

Run this in a SEPARATE environment that has TensorFlow (CPU is enough); it does not
touch the PyTorch environment.

    python dichasus_to_npz.py --tfrecord dichasus-ad25.tfrecords --out ../data/dichasus_ad25.npz

Defaults match the dichasus-adxx dataset (ARENA2036, 3.44 GHz, 64 antennas, 1024
subcarriers over 50.056 MHz) and the simulator's default grid (48 subcarriers,
30 kHz). Antennas 58 and 12 are two neighbours of array 1 ("close to roll-up door");
staying inside one array avoids the larger inter-array phase and timing offsets.

Output: h of shape [N, num_rx_ant, num_subcarriers], complex64, average power 1.
The simulator repeats each measurement across the 14 OFDM symbols of a slot, i.e.
the channel is static within a slot. That is a real limitation of this data: the
measurement interval is 48 ms, so intra-slot Doppler cannot be reproduced.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dichasus_core import (MEASURED_SUBCARRIERS, convert_csi, effective_delay_window,
                           normalize, power_delay_profile, rms_delay_spread)

FEATURES = {
    "cfo": tf.io.FixedLenFeature([], tf.string, default_value=""),
    "csi": tf.io.FixedLenFeature([], tf.string, default_value=""),
    "gt-interp-age-tachy": tf.io.FixedLenFeature([], tf.float32, default_value=0),
    "pos-tachy": tf.io.FixedLenFeature([], tf.string, default_value=""),
    "snr": tf.io.FixedLenFeature([], tf.string, default_value=""),
    "time": tf.io.FixedLenFeature([], tf.float32, default_value=0),
}


def parse(proto, num_antennas):
    record = tf.io.parse_single_example(proto, FEATURES)
    csi = tf.ensure_shape(tf.io.parse_tensor(record["csi"], out_type=tf.float32),
                          (num_antennas, MEASURED_SUBCARRIERS, 2))
    snr = tf.ensure_shape(tf.io.parse_tensor(record["snr"], out_type=tf.float32), (num_antennas,))
    pos = tf.ensure_shape(tf.io.parse_tensor(record["pos-tachy"], out_type=tf.float64), (3,))
    return csi, snr, pos, record["time"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tfrecord", required=True, nargs="+", help="one or more .tfrecords files")
    p.add_argument("--out", required=True, help="output .npz path")
    p.add_argument("--antennas", type=int, nargs="+", default=[58, 12],
                   help="antenna channel indices to keep (default: two neighbours of array 1)")
    p.add_argument("--num-subcarriers", type=int, default=48)
    p.add_argument("--subcarrier-spacing", type=float, default=30e3)
    p.add_argument("--band-offset", type=float, default=0.0,
                   help="centre of the extracted band, in Hz relative to the measurement centre")
    p.add_argument("--max-delay", type=float, default=4e-6,
                   help="impulse-response truncation; longer delays are treated as noise")
    p.add_argument("--max-points", type=int, default=5000)
    p.add_argument("--min-snr-db", type=float, default=10.0,
                   help="drop measurements whose mean SNR over the kept antennas is below this")
    p.add_argument("--num-antennas-total", type=int, default=64)
    args = p.parse_args()

    dataset = tf.data.TFRecordDataset(args.tfrecord).map(
        lambda proto: parse(proto, args.num_antennas_total))

    csi_list, snr_list, pos_list, t_list = [], [], [], []
    for csi, snr, pos, t in dataset.take(args.max_points):
        c = csi.numpy()
        s = snr.numpy()[args.antennas]
        if 10 * np.log10(max(np.mean(s), 1e-12)) < args.min_snr_db:
            continue
        csi_list.append(c[..., 0] + 1j * c[..., 1])
        snr_list.append(s)
        pos_list.append(pos.numpy())
        t_list.append(float(t.numpy()))

    if not csi_list:
        raise SystemExit("No measurements passed the SNR filter; lower --min-snr-db.")

    csi = np.stack(csi_list)                       # [N, 64, 1024], subcarrier 0 = lowest frequency
    h = convert_csi(csi, args.antennas, args.num_subcarriers, args.subcarrier_spacing,
                    max_delay_s=args.max_delay, band_offset_hz=args.band_offset)
    h = normalize(h).astype(np.complex64)          # [N, R, F]

    kept_csi = csi[:, args.antennas, :]
    ds = rms_delay_spread(kept_csi)
    window = effective_delay_window(kept_csi)
    pdp = power_delay_profile(kept_csi).mean(axis=0)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    np.savez_compressed(args.out, h=h, rms_delay_spread_s=ds, delay_window_s=window,
                        mean_power_delay_profile=pdp,
                        snr_db=10 * np.log10(np.maximum(np.stack(snr_list), 1e-12)),
                        position_m=np.stack(pos_list), time_s=np.array(t_list),
                        antennas=np.array(args.antennas),
                        subcarrier_spacing_hz=args.subcarrier_spacing,
                        source=os.path.basename(args.tfrecord[0]))

    print(f"kept {h.shape[0]} of {len(csi_list) + 0} measurements -> {args.out}")
    print(f"shape {h.shape} (measurements, antennas, subcarriers)")
    print(f"RMS delay spread: median {np.median(ds)*1e9:.0f} ns, "
          f"5th-95th percentile {np.percentile(ds,5)*1e9:.0f}-{np.percentile(ds,95)*1e9:.0f} ns")
    print(f"Delay window (last tap within 20 dB of the peak): median {np.median(window)*1e9:.0f} ns, "
          f"95th percentile {np.percentile(window,95)*1e9:.0f} ns")
    if np.percentile(window, 95) > args.max_delay:
        print(f"NOTE: some echoes extend beyond the --max-delay truncation of "
              f"{args.max_delay*1e6:.1f} us; consider raising it.")


if __name__ == "__main__":
    main()
