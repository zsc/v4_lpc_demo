from __future__ import annotations

import torch


def synthesize_arma_frames(u: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Synthesize y via per-frame ARMA recursion:
      y[n] + sum_{i=1..p} a_i y[n-i] = sum_{j=0..q} b_j u[n-j]

    u: [T,N]
    a: [T,p]
    b: [T,q+1]
    returns y_hat: [T,N]
    """
    if u.ndim != 2 or a.ndim != 2 or b.ndim != 2:
        raise ValueError("Expected u [T,N], a [T,p], b [T,q+1]")
    if u.shape[0] != a.shape[0] or u.shape[0] != b.shape[0]:
        raise ValueError("Batch mismatch")
    t, n = u.shape
    p = a.shape[1]
    q = b.shape[1] - 1

    y = torch.zeros((t, n), device=u.device, dtype=u.dtype)
    for idx in range(n):
        ma = torch.zeros((t,), device=u.device, dtype=u.dtype)
        for j in range(q + 1):
            jj = idx - j
            if jj >= 0:
                ma = ma + b[:, j] * u[:, jj]
        ar = torch.zeros((t,), device=u.device, dtype=u.dtype)
        for i in range(1, p + 1):
            ii = idx - i
            if ii >= 0:
                ar = ar + a[:, i - 1] * y[:, ii]
        y[:, idx] = ma - ar
    return y

