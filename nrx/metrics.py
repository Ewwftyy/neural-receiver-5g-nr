"""Training and evaluation metrics."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def bce_loss(llr: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy with LLRs as logits (Sionna convention: log P1/P0)."""
    return F.binary_cross_entropy_with_logits(llr, bits)


def bmd_rate(llr: torch.Tensor, bits: torch.Tensor) -> float:
    """Bit-metric decoding rate: 1 - BCE in bits. Higher is better (max 1)."""
    return 1.0 - bce_loss(llr.float(), bits.float()).item() / math.log(2.0)


def count_errors(b: torch.Tensor, b_hat: torch.Tensor):
    """Returns (bit errors, bits, block errors, blocks)."""
    bit_err = (b != b_hat).sum().item()
    blk_err = (b != b_hat).any(dim=-1).sum().item()
    return bit_err, b.numel(), blk_err, b.shape[0] * b.shape[1]
