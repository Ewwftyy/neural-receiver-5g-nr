"""Report the link budget of a configuration: transport block size, pilot
overhead, and the exact mapping from the Eb/N0 axis to the received SNR per
resource element.

    python scripts/report_system_info.py --config ../configs/dmrs2_eval.json \
        --out ../results/sysinfo_dmrs2.json

Why this exists. Comparing DMRS densities on a throughput axis needs two numbers
that the BLER CSVs do not contain:

  * tb_size, the information bits carried by one slot. Fewer DMRS symbols leave
    more data resource elements, so at the same MCS the transport block is
    larger. That is the gain that pays for the worse channel estimate.

  * the Eb/N0-to-SNR offset. Sionna's ebnodb2no() is given the resource grid, so
    the Eb/N0 axis already charges the transmitter for the energy spent on
    pilots: at the same Eb/N0 label, a configuration with more pilots sees a
    *lower* SNR per resource element. The offset is a constant per configuration,
       snr_db = ebno_db + snr_offset_db,
    measured here rather than rederived, so the analysis can put every DMRS
    density on one physical SNR axis.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import warnings

warnings.filterwarnings("ignore")

import torch

from _common import pick_device

from nrx.config import load_config
from nrx.system import PUSCHSystem


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--out", default=None, help="JSON output path; printed to stdout as well")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    cfg = load_config(args.config)
    device = pick_device(args.device)
    system = PUSCHSystem(cfg.system, device)

    num_dmrs_symbols = cfg.system.dmrs_additional_position + 1
    if cfg.system.dmrs_length == 2:
        num_dmrs_symbols *= 2

    t = system.num_ofdm_symbols
    f = system.fft_size
    total_res = t * f
    pilot_res = int(system.pilot_mask.sum().item())
    data_res = total_res - pilot_res

    # Coded block length, taken from the encoder rather than assumed.
    b = system.binary_source([1, 1, system.tb_size])
    num_coded_bits = int(system.tx._tb_encoder(b).shape[-1])

    # Measured Eb/N0 -> SNR offset (constant, since no scales as 10^(-ebno/10)).
    no0 = float(system.ebno_to_no(torch.zeros(1)).reshape(-1)[0].item())
    snr_offset_db = -10.0 * math.log10(no0)
    check = float(system.ebno_to_no(torch.full((1,), 10.0)).reshape(-1)[0].item())
    residual = abs((-10.0 * math.log10(check) - 10.0) - snr_offset_db)

    symbol_duration = float(system.rg.ofdm_symbol_duration)
    slot_duration = symbol_duration * t

    info = {
        "config": os.path.abspath(args.config),
        "dmrs_length": cfg.system.dmrs_length,
        "dmrs_additional_position": cfg.system.dmrs_additional_position,
        "num_dmrs_symbols": num_dmrs_symbols,
        "num_ofdm_symbols": t,
        "fft_size": f,
        "cp_length": system.cp_length,
        "total_res_per_slot": total_res,
        "pilot_res_per_slot": pilot_res,
        "data_res_per_slot": data_res,
        "pilot_overhead": pilot_res / total_res,
        "tb_size": system.tb_size,
        "num_coded_bits": num_coded_bits,
        "bits_per_symbol": system.bits_per_symbol,
        "target_coderate": system.coderate,
        "actual_coderate": system.tb_size / num_coded_bits,
        "ofdm_symbol_duration_s": symbol_duration,
        "slot_duration_s": slot_duration,
        "snr_offset_db": snr_offset_db,
        "snr_offset_db_residual": residual,
        "max_spectral_efficiency_bits_per_re": system.tb_size / total_res,
        "max_throughput_mbps": system.tb_size / slot_duration / 1e6,
    }

    width = max(len(k) for k in info)
    for k, v in info.items():
        if isinstance(v, float):
            print(f"{k:<{width}}  {v:.6g}")
        else:
            print(f"{k:<{width}}  {v}")

    if residual > 1e-6:
        print("\nWARNING: the Eb/N0 -> SNR offset is not constant; the analysis assumes it is.")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(info, fh, indent=2)
        print("\nwrote", args.out)


if __name__ == "__main__":
    main()
