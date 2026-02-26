from __future__ import annotations

import torch


def soft_threshold(x: torch.Tensor, thresh: torch.Tensor | float) -> torch.Tensor:
    if not torch.is_tensor(thresh):
        thresh = torch.tensor(thresh, device=x.device, dtype=x.dtype)
    return torch.sign(x) * torch.clamp(torch.abs(x) - thresh, min=0.0)

