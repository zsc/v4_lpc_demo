from __future__ import annotations

import math

import torch


def next_pow_two(n: int) -> int:
    if n <= 0:
        raise ValueError("n must be positive")
    return 1 << (n - 1).bit_length()


def rfft_pad(x: torch.Tensor, n_fft: int) -> torch.Tensor:
    if x.shape[-1] > n_fft:
        raise ValueError(f"n_fft={n_fft} shorter than signal length {x.shape[-1]}")
    pad = n_fft - x.shape[-1]
    if pad > 0:
        x = torch.nn.functional.pad(x, (0, pad))
    return torch.fft.rfft(x, n=n_fft)


def conv_causal_same_fft(
    signal: torch.Tensor, kernel: torch.Tensor, n_fft: int
) -> torch.Tensor:
    """
    Causal linear convolution truncated to the first N samples.

    signal: [..., N]
    kernel: [..., L] (broadcastable to signal batch dims)
    returns: [..., N]
    """
    n = signal.shape[-1]
    if kernel.shape[-1] <= 0:
        raise ValueError("kernel length must be positive")
    full_len = n + kernel.shape[-1] - 1
    if n_fft < full_len:
        raise ValueError("n_fft too small for linear convolution")

    s_f = rfft_pad(signal, n_fft)
    k_f = rfft_pad(kernel, n_fft)
    y = torch.fft.irfft(s_f * k_f, n=n_fft)
    return y[..., :n]


def conv_full_fft(
    signal: torch.Tensor, kernel: torch.Tensor, n_fft: int
) -> torch.Tensor:
    """
    Full linear convolution (first N+L-1 samples).

    signal: [..., N]
    kernel: [..., L]
    returns: [..., N+L-1]
    """
    n = signal.shape[-1]
    l = kernel.shape[-1]
    full_len = n + l - 1
    if n_fft < full_len:
        raise ValueError("n_fft too small for full convolution")

    s_f = rfft_pad(signal, n_fft)
    k_f = rfft_pad(kernel, n_fft)
    y = torch.fft.irfft(s_f * k_f, n=n_fft)
    return y[..., :full_len]


def flip_time(x: torch.Tensor) -> torch.Tensor:
    return torch.flip(x, dims=[-1])


def estimate_lipschitz_from_kernels(kernels: torch.Tensor, n_fft: int) -> torch.Tensor:
    """
    kernels: [B, K, L]
    returns: [B] Lipschitz estimate for multi-kernel convolution operator
    """
    if kernels.ndim != 3:
        raise ValueError(f"Expected kernels shape [B,K,L], got {tuple(kernels.shape)}")
    k_f = rfft_pad(kernels, n_fft)  # [B,K,F]
    power = (k_f.real * k_f.real + k_f.imag * k_f.imag).sum(dim=1)  # [B,F]
    return power.max(dim=-1).values.clamp_min(1e-8)

