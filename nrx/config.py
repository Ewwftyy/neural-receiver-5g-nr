"""Experiment configuration.

Every setting lives in dataclasses so an experiment is fully described by one
JSON file. Load with `load_config("configs/base.json")`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple


@dataclass
class SystemConfig:
    """5G NR PUSCH link settings (single user, single layer, SIMO)."""
    carrier_frequency: float = 3.5e9      # Hz
    subcarrier_spacing: int = 30          # kHz
    n_size_grid: int = 4                  # PRBs (4 PRBs = 48 subcarriers, laptop friendly)
    num_rx_ant: int = 2                   # base-station receive antennas
    mcs_index: int = 14                   # MCS table 1, index 14 = 16QAM, rate ~0.54
    mcs_table: int = 1
    dmrs_config_type: int = 1
    dmrs_length: int = 1
    dmrs_additional_position: int = 1     # DMRS in OFDM symbols 2 and 11
    num_cdm_groups_without_data: int = 2


@dataclass
class ImpairmentConfig:
    """Hardware impairments. Each is applied per example with probability `p_*`,
    with its strength drawn uniformly up to the given maximum."""
    p_cfo: float = 0.0
    cfo_max: float = 0.0                  # normalized to subcarrier spacing (0.02 = 2 %)
    p_iq: float = 0.0
    iq_gain_db_max: float = 0.0           # receiver IQ amplitude imbalance
    iq_phase_deg_max: float = 0.0         # receiver IQ phase imbalance
    p_clip: float = 0.0
    clip_ratio_db_range: Tuple[float, float] = (6.0, 10.0)  # transmitter PA clipping level vs RMS
    p_phase_noise: float = 0.0
    phase_noise_std_deg: float = 0.0      # Wiener phase noise step per time sample


@dataclass
class ScenarioConfig:
    """A channel scenario. `kind="tdl"` uses Sionna TDL models; `kind="npz"`
    loads frequency responses from a file (measured or ray-traced channels)."""
    name: str = "train"
    kind: str = "tdl"
    tdl_models: List[str] = field(default_factory=lambda: ["A", "B", "C"])
    delay_spread_ns: Tuple[float, float] = (30.0, 300.0)   # sampled log-uniformly per batch
    speed_mps: Tuple[float, float] = (0.0, 15.0)           # sampled uniformly per example
    npz_path: Optional[str] = None
    impairments: ImpairmentConfig = field(default_factory=ImpairmentConfig)
    # "freq": Sionna OFDMChannel (per-resource-element product; echoes beyond the CP
    # are not modeled). "time": waveform-level convolution with the standard NR CP
    # (nrx/time_channel.py), which includes inter-symbol and inter-carrier interference.
    domain: str = "freq"


@dataclass
class ModelConfig:
    name: str = "hybrid"                  # "neural" (full neural receiver) or "hybrid" (ours)
    width: int = 64
    cfo_compensation: bool = True         # feed the network the classically CFO-compensated grid
    dilations: Tuple[int, ...] = (1, 2, 3, 2, 1, 1)


@dataclass
class TrainConfig:
    steps: int = 20000
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    ebno_db_range: Tuple[float, float] = (-2.0, 14.0)
    val_every: int = 500
    val_batches: int = 8
    grad_clip: float = 1.0
    amp: bool = True                      # mixed precision on CUDA
    seed: int = 42


@dataclass
class EvalConfig:
    ebno_db: List[float] = field(default_factory=lambda: [0, 2, 4, 6, 8, 10, 12, 14])
    batch_size: int = 128
    min_block_errors: int = 100
    max_blocks: int = 20000
    receivers: List[str] = field(default_factory=lambda: ["ls_lin", "ls_lin_cfo", "lmmse_nominal", "lmmse_nominal_cfo",
                                                          "perfect_csi", "neural", "hybrid"])


@dataclass
class ExperimentConfig:
    system: SystemConfig = field(default_factory=SystemConfig)
    train_scenario: ScenarioConfig = field(default_factory=ScenarioConfig)
    eval_scenarios: List[ScenarioConfig] = field(default_factory=list)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


def _scenario_from_dict(d: dict) -> ScenarioConfig:
    d = dict(d)
    imp = ImpairmentConfig(**d.pop("impairments", {}))
    for key in ("delay_spread_ns", "speed_mps"):
        if key in d:
            d[key] = tuple(d[key])
    if "clip_ratio_db_range" in imp.__dict__:
        imp.clip_ratio_db_range = tuple(imp.clip_ratio_db_range)
    return ScenarioConfig(impairments=imp, **d)


def load_config(path: str) -> ExperimentConfig:
    with open(path, "r") as f:
        raw = json.load(f)
    cfg = ExperimentConfig()
    if "system" in raw:
        cfg.system = SystemConfig(**raw["system"])
    if "train_scenario" in raw:
        cfg.train_scenario = _scenario_from_dict(raw["train_scenario"])
    if "eval_scenarios" in raw:
        cfg.eval_scenarios = [_scenario_from_dict(s) for s in raw["eval_scenarios"]]
    if "model" in raw:
        m = dict(raw["model"])
        if "dilations" in m:
            m["dilations"] = tuple(m["dilations"])
        cfg.model = ModelConfig(**m)
    if "train" in raw:
        t = dict(raw["train"])
        if "ebno_db_range" in t:
            t["ebno_db_range"] = tuple(t["ebno_db_range"])
        cfg.train = TrainConfig(**t)
    if "eval" in raw:
        cfg.eval = EvalConfig(**raw["eval"])
    return cfg


def save_config(cfg: ExperimentConfig, path: str) -> None:
    with open(path, "w") as f:
        json.dump(asdict(cfg), f, indent=2)
