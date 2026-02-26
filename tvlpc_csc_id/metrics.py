from __future__ import annotations

import torch


def sparsity_fraction(x: torch.Tensor, atol: float = 1e-8) -> float:
    if x.numel() == 0:
        return 1.0
    return (x.abs() <= atol).float().mean().item()

