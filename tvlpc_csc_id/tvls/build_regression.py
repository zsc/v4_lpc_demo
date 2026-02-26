from __future__ import annotations

import torch


def build_normal_eqs(
    y_frames: torch.Tensor, u_frames: torch.Tensor, p: int, q: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build per-frame normal equations for:
      y[n] + sum_i a_i y[n-i] = u[n] + sum_{j=1..q} b_j u[n-j] + e[n]

    with b0 fixed to 1, and unknown theta=[a1..ap, b1..bq].

    Returns:
      xtx: [T, m, m]
      xty: [T, m]
    """
    if y_frames.ndim != 2 or u_frames.ndim != 2:
        raise ValueError("Expected y_frames and u_frames with shape [T,N]")
    if y_frames.shape != u_frames.shape:
        raise ValueError("y_frames and u_frames must have same shape")
    if p <= 0:
        raise ValueError("p must be positive")
    if q < 0:
        raise ValueError("q must be non-negative")

    t, n = y_frames.shape
    n0 = max(p, q)
    if n <= n0:
        raise ValueError("frame_len too small for given p/q")

    y_tgt = y_frames[:, n0:] - u_frames[:, n0:]  # [T,M]
    m = p + q
    cols = []
    for i in range(1, p + 1):
        cols.append(-y_frames[:, (n0 - i) : (n - i)])
    for j in range(1, q + 1):
        cols.append(u_frames[:, (n0 - j) : (n - j)])

    x = torch.stack(cols, dim=-1)  # [T,M,m]
    xt = x.transpose(1, 2)  # [T,m,M]
    xtx = torch.bmm(xt, x)  # [T,m,m]
    xty = torch.bmm(xt, y_tgt.unsqueeze(-1)).squeeze(-1)  # [T,m]
    return xtx, xty

