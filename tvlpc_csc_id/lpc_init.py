from __future__ import annotations

import torch


def autocorr_lpc(frames: torch.Tensor, order: int, eps: float = 1e-6) -> torch.Tensor:
    """
    Autocorrelation LPC (Levinson-Durbin) per frame.

    frames: [T,N]
    returns a: [T, order] for A(z)=1 + sum_{i=1..p} a[i] z^{-i}
    """
    if frames.ndim != 2:
        raise ValueError(f"Expected frames shape [T,N], got {tuple(frames.shape)}")
    if order <= 0:
        raise ValueError("order must be positive")

    t, n = frames.shape
    if n <= order:
        raise ValueError("frame_len must be > order")

    r = []
    for k in range(order + 1):
        r_k = (frames[:, k:] * frames[:, : (n - k)]).sum(dim=-1)
        r.append(r_k)
    r = torch.stack(r, dim=-1)  # [T, order+1]

    a = torch.zeros((t, order), device=frames.device, dtype=frames.dtype)
    e = r[:, 0].clamp_min(eps)

    for i in range(1, order + 1):
        acc = r[:, i].clone()
        if i > 1:
            # sum_{j=1..i-1} a_j * r_{i-j}
            a_prev = a[:, : (i - 1)]  # [T, i-1]
            r_seg = torch.stack([r[:, i - j] for j in range(1, i)], dim=-1)  # [T, i-1]
            acc = acc + (a_prev * r_seg).sum(dim=-1)
        kappa = -acc / e

        if i > 1:
            a_ref = a[:, : (i - 1)].clone()
            a[:, : (i - 1)] = a_ref + kappa[:, None] * torch.flip(a_ref, dims=[-1])
        a[:, i - 1] = kappa

        e = e * (1.0 - kappa * kappa).clamp_min(eps)

    return a


def ar_residual(frames: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """
    r[n] = y[n] + sum_{i=1..p} a[i]*y[n-i], with y[n<0]=0.
    frames: [T,N], a: [T,p]
    returns r: [T,N]
    """
    if frames.ndim != 2 or a.ndim != 2:
        raise ValueError("Expected frames [T,N] and a [T,p]")
    if frames.shape[0] != a.shape[0]:
        raise ValueError("Batch mismatch")
    t, n = frames.shape
    p = a.shape[1]
    r = frames.clone()
    for i in range(1, p + 1):
        r[:, i:] = r[:, i:] + a[:, i - 1 : i] * frames[:, : (n - i)]
    return r

