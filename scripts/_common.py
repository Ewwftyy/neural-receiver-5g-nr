"""Shared helpers for the scripts."""
from __future__ import annotations

import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import sionna  # noqa: E402

from nrx.models import build_model  # noqa: E402


def pick_device(requested: str = "auto") -> str:
    """Sionna requires an explicit device index, e.g. "cuda:0" rather than "cuda"."""
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested == "cuda":
        return "cuda:0"
    return requested


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    sionna.phy.config.seed = seed


def load_checkpoint(path: str, system, device: str):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], system, ckpt["width"], ckpt["dilations"],
                        ckpt.get("cfo_compensation", True)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
