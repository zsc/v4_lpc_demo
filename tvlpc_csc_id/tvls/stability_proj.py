from __future__ import annotations

import torch


def lpc_to_reflection(a: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Step-down recursion: LPC -> reflection (PARCOR) coefficients.

    a: [T,p] where A(z)=1 + sum a[i] z^{-i}
    returns k: [T,p]
    """
    if a.ndim != 2:
        raise ValueError(f"Expected a shape [T,p], got {tuple(a.shape)}")
    t, p = a.shape
    k = torch.zeros_like(a)
    a_curr = a.clone()
    for m in range(p, 0, -1):
        k_m = a_curr[:, m - 1].clone()
        k[:, m - 1] = k_m
        if m == 1:
            break
        denom = (1.0 - k_m * k_m).clamp_min(eps)
        left = a_curr[:, : (m - 1)]
        right = torch.flip(left, dims=[-1])
        a_curr[:, : (m - 1)] = (left - k_m[:, None] * right) / denom[:, None]
    return k


def reflection_to_lpc(k: torch.Tensor) -> torch.Tensor:
    """
    Step-up recursion: reflection -> LPC.

    k: [T,p]
    returns a: [T,p]
    """
    if k.ndim != 2:
        raise ValueError(f"Expected k shape [T,p], got {tuple(k.shape)}")
    t, p = k.shape
    a = torch.zeros_like(k)
    if p == 0:
        return a
    a[:, 0] = k[:, 0]
    for m in range(2, p + 1):
        k_m = k[:, m - 1]
        prev = a[:, : (m - 1)].clone()
        a[:, : (m - 1)] = prev + k_m[:, None] * torch.flip(prev, dims=[-1])
        a[:, m - 1] = k_m
    return a


def project_lpc_stable(a: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """
    Project LPC coefficients to a stable set by clamping reflection coefficients.
    """
    k = lpc_to_reflection(a)
    k = torch.clamp(k, min=-(1.0 - eps), max=(1.0 - eps))
    return reflection_to_lpc(k)

