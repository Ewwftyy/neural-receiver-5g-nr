"""The simulated 5G NR PUSCH link: transmitter, channels, noise, impairments,
and the Sionna building blocks shared by all receivers."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from sionna.phy.channel import OFDMChannel
from sionna.phy.channel.tr38901 import TDL
from sionna.phy.mapping import BinarySource, Demapper
from sionna.phy.nr import (PUSCHConfig, PUSCHLSChannelEstimator, PUSCHReceiver,
                           PUSCHTransmitter)
from sionna.phy.ofdm import ResourceGridDemapper
from sionna.phy.utils import ebnodb2no

from .config import ScenarioConfig, SystemConfig
from .external_channel import NPZChannel
from .time_channel import TimeDomainTDL
from .impairments import pa_clipping, receiver_impairments


@dataclass
class Batch:
    y: torch.Tensor      # received grid [B, 1, num_rx_ant, T, F] (complex)
    no: torch.Tensor     # noise variance per example [B]
    h: torch.Tensor      # true channel [B, 1, num_rx_ant, 1, 1, T, F]
    b: torch.Tensor      # information bits [B, 1, tb_size]
    c: torch.Tensor      # coded (scrambled) bits = training labels [B, 1, num_coded_bits]
    ebno_db: torch.Tensor
    x: Optional[torch.Tensor] = None   # transmitted resource grid [B, 1, 1, T, F] (after PA clipping)


class PUSCHSystem:
    def __init__(self, cfg: SystemConfig, device: str = "cpu"):
        self.cfg = cfg
        self.device = device

        pc = PUSCHConfig()
        pc.carrier.subcarrier_spacing = cfg.subcarrier_spacing
        pc.carrier.n_size_grid = cfg.n_size_grid
        pc.num_antenna_ports = 1
        pc.num_layers = 1
        pc.dmrs.config_type = cfg.dmrs_config_type
        pc.dmrs.length = cfg.dmrs_length
        pc.dmrs.additional_position = cfg.dmrs_additional_position
        pc.dmrs.num_cdm_groups_without_data = cfg.num_cdm_groups_without_data
        pc.tb.mcs_table = cfg.mcs_table
        pc.tb.mcs_index = cfg.mcs_index
        self.pusch_config = pc

        self.tx = PUSCHTransmitter(pc, return_bits=False, device=device)
        self.rg = self.tx.resource_grid
        self.bits_per_symbol = int(self.tx._num_bits_per_symbol)
        self.coderate = float(pc.tb.target_coderate)
        self.tb_size = int(self.tx._tb_size)
        self.num_ofdm_symbols = int(self.rg.num_ofdm_symbols)
        self.fft_size = int(self.rg.fft_size)
        self.cp_length = int(self.rg.cyclic_prefix_length)

        self.binary_source = BinarySource(device=device)

        # Shared receiver blocks
        self.ls_estimator = PUSCHLSChannelEstimator(
            self.rg, self.tx._dmrs_length, self.tx._dmrs_additional_position,
            self.tx._num_cdm_groups_without_data, interpolation_type="lin", device=device)
        self.rx_ls = PUSCHReceiver(self.tx, device=device)                               # LS + linear interp + LMMSE
        self.rx_perfect = PUSCHReceiver(self.tx, channel_estimator="perfect", device=device)
        self.rg_demapper = ResourceGridDemapper(self.rg, self.rx_ls._stream_management, device=device)
        self.layer_demapper = self.rx_ls._layer_demapper
        self.tb_decoder = self.rx_ls._tb_decoder
        self.demapper = Demapper("maxlog", "qam", self.bits_per_symbol, device=device)

        # 1 on DMRS resource elements, 0 elsewhere: [T, F]
        self.pilot_mask = self.rg.pilot_pattern.mask[0, 0].float().to(device)

        self._channel_cache: Dict[Tuple, object] = {}

    # ------------------------------------------------------------------ helpers
    def ebno_to_no(self, ebno_db: torch.Tensor) -> torch.Tensor:
        return ebnodb2no(ebno_db, self.bits_per_symbol, self.coderate, self.rg).to(self.device)

    def get_channel(self, scenario: ScenarioConfig, model: Optional[str] = None):
        if scenario.kind == "npz":
            key = ("npz", scenario.npz_path)
            if key not in self._channel_cache:
                self._channel_cache[key] = NPZChannel(scenario.npz_path, self.cfg.num_rx_ant,
                                                      self.num_ofdm_symbols, self.fft_size, self.device)
            return self._channel_cache[key]
        if getattr(scenario, "domain", "freq") == "time":
            key = ("tdl_time", model, scenario.speed_mps)
            if key not in self._channel_cache:
                self._channel_cache[key] = TimeDomainTDL(self, model, scenario.speed_mps)
            return self._channel_cache[key]
        key = ("tdl", model, scenario.speed_mps)
        if key not in self._channel_cache:
            tdl = TDL(model, delay_spread=100e-9, carrier_frequency=self.cfg.carrier_frequency,
                      min_speed=scenario.speed_mps[0], max_speed=scenario.speed_mps[1],
                      num_rx_ant=self.cfg.num_rx_ant, num_tx_ant=1, device=self.device)
            ofdm_channel = OFDMChannel(tdl, self.rg, normalize_channel=True,
                                       return_channel=True, device=self.device)
            self._channel_cache[key] = (tdl, ofdm_channel)
        return self._channel_cache[key]

    # ---------------------------------------------------------------- simulate
    @torch.no_grad()
    def generate(self, batch_size: int, ebno_db: torch.Tensor, scenario: ScenarioConfig) -> Batch:
        ebno_db = ebno_db.to(self.device).float()
        no = self.ebno_to_no(ebno_db)

        b = self.binary_source([batch_size, 1, self.tb_size])
        c = self.tx._tb_encoder(b)
        x = self.tx._resource_grid_mapper(self.tx._layer_mapper(self.tx._mapper(c)))

        x = pa_clipping(x, scenario.impairments)

        if scenario.kind == "npz":
            y, h = self.get_channel(scenario)(x)
        else:
            model = random.choice(scenario.tdl_models)
            lo, hi = scenario.delay_spread_ns
            if getattr(scenario, "domain", "freq") == "time":
                td = self.get_channel(scenario, model)
                y, h = td(x, math.exp(random.uniform(math.log(lo), math.log(hi))) * 1e-9)
            else:
                tdl, ofdm_channel = self.get_channel(scenario, model)
                tdl.delay_spread = math.exp(random.uniform(math.log(lo), math.log(hi))) * 1e-9
                y, h = ofdm_channel(x)

        noise = torch.complex(torch.randn_like(y.real), torch.randn_like(y.real))
        y = y + noise * torch.sqrt(no / 2.0).view(-1, 1, 1, 1, 1)

        y = receiver_impairments(y, scenario.impairments, self.cp_length)
        return Batch(y=y, no=no, h=h, b=b, c=c, ebno_db=ebno_db, x=x)
