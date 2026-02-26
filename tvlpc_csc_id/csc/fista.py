from __future__ import annotations

from dataclasses import dataclass

import torch

from .fft_conv import (
    conv_causal_same_fft,
    conv_full_fft,
    estimate_lipschitz_from_kernels,
    flip_time,
    next_pow_two,
)
from .soft_threshold import soft_threshold


@dataclass(frozen=True)
class FistaResult:
    s: torch.Tensor  # [B,K,N]
    recon: torch.Tensor  # [B,N]
    loss: torch.Tensor  # [iters] (cpu)


def _multi_kernel_forward(
    s: torch.Tensor, kernels: torch.Tensor, n_fft: int
) -> torch.Tensor:
    # s: [B,K,N], kernels: [B,K,L] -> y: [B,N]
    y = conv_causal_same_fft(s, kernels, n_fft)  # [B,K,N] via broadcasted FFT
    return y.sum(dim=1)


def _multi_kernel_adjoint(
    resid: torch.Tensor, kernels: torch.Tensor, n_fft: int
) -> torch.Tensor:
    # resid: [B,N], kernels: [B,K,L] -> grad: [B,K,N]
    k_rev = flip_time(kernels)  # [B,K,L]
    full = conv_full_fft(resid[:, None, :], k_rev, n_fft)  # [B,K,N+L-1]
    l = kernels.shape[-1]
    return full[..., (l - 1) : (l - 1 + resid.shape[-1])]


def fista_csc(
    target: torch.Tensor,
    kernels: torch.Tensor,
    lambda_s: float,
    num_iters: int,
    lambda_u_l2: float = 0.0,
) -> FistaResult:
    """
    Solve per-frame CSC:
      min_s 0.5||target - sum_k kernels_k * s_k||^2 + lambda_s * ||s||_1 + 0.5*lambda_u_l2*||u||^2

    target: [B,N]
    kernels: [B,K,L]
    returns s: [B,K,N]
    """
    if target.ndim != 2:
        raise ValueError(f"Expected target shape [B,N], got {tuple(target.shape)}")
    if kernels.ndim != 3:
        raise ValueError(f"Expected kernels shape [B,K,L], got {tuple(kernels.shape)}")
    if target.shape[0] != kernels.shape[0]:
        raise ValueError("Batch mismatch between target and kernels")

    b, n = target.shape
    _, k, l = kernels.shape
    n_fft = next_pow_two(n + l - 1)

    lipschitz = estimate_lipschitz_from_kernels(kernels, n_fft)  # [B]
    step = 1.0 / lipschitz

    s = torch.zeros((b, k, n), device=target.device, dtype=target.dtype)
    y = s.clone()
    t = torch.ones((b, 1, 1), device=target.device, dtype=target.dtype)

    losses = []
    for _ in range(num_iters):
        recon = _multi_kernel_forward(y, kernels, n_fft)  # [B,N]
        resid = recon - target
        grad = _multi_kernel_adjoint(resid, kernels, n_fft)  # [B,K,N]
        if lambda_u_l2 > 0:
            # Roughly encourage small u by penalizing recon energy; this is an approximation
            grad = grad + lambda_u_l2 * y

        y_next = soft_threshold(y - step[:, None, None] * grad, lambda_s * step[:, None, None])

        t_next = (1.0 + torch.sqrt(1.0 + 4.0 * t * t)) / 2.0
        y = y_next + ((t - 1.0) / t_next) * (y_next - s)
        s = y_next
        t = t_next

        with torch.no_grad():
            loss = 0.5 * (resid * resid).sum(dim=-1).mean()
            l1 = lambda_s * torch.abs(s).sum(dim=(1, 2)).mean()
            losses.append((loss + l1).detach().float().cpu())

    recon = _multi_kernel_forward(s, kernels, n_fft)
    return FistaResult(s=s, recon=recon, loss=torch.stack(losses))

