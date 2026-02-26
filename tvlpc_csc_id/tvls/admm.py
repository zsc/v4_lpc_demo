from __future__ import annotations

from dataclasses import dataclass

import torch

from ..csc.soft_threshold import soft_threshold


@dataclass(frozen=True)
class TvAdmmResult:
    theta: torch.Tensor  # [T,m]
    delta: torch.Tensor  # [T-1,m] (empty if T==1)
    dual: torch.Tensor  # [T-1,m] (empty if T==1)
    loss: torch.Tensor  # [iters] cpu


def tv_fused_lasso_admm(
    xtx: torch.Tensor,
    xty: torch.Tensor,
    lambda_tv: torch.Tensor,
    rho: float,
    num_iters: int,
    theta_init: torch.Tensor | None = None,
    theta0_anchor: torch.Tensor | None = None,
    jitter: float = 1e-6,
) -> TvAdmmResult:
    """
    Approximate ADMM for:
      min_{theta_t} sum_t 0.5||y - X_t theta_t||^2 + sum_{t>0} ||lambda_tv ⊙ (theta_t-theta_{t-1})||_1

    using variable split on deltas and a Jacobi-style theta update to keep batched per-frame solves.

    xtx: [T,m,m]
    xty: [T,m]
    lambda_tv: [m] (per-coefficient TV weights)
    """
    if xtx.ndim != 3 or xty.ndim != 2:
        raise ValueError("Expected xtx [T,m,m] and xty [T,m]")
    if xtx.shape[0] != xty.shape[0] or xtx.shape[1] != xty.shape[1] or xtx.shape[1] != xtx.shape[2]:
        raise ValueError("Shape mismatch between xtx and xty")
    if rho <= 0:
        raise ValueError("rho must be positive")
    if num_iters <= 0:
        raise ValueError("num_iters must be positive")
    if lambda_tv.ndim != 1 or lambda_tv.shape[0] != xty.shape[1]:
        raise ValueError("lambda_tv must have shape [m]")

    t, m = xty.shape
    device = xty.device
    dtype = xty.dtype

    if theta_init is None:
        theta = torch.zeros((t, m), device=device, dtype=dtype)
    else:
        if theta_init.shape != (t, m):
            raise ValueError("theta_init has wrong shape")
        theta = theta_init.clone()

    if t == 1:
        # No TV coupling; solve a single ridge system.
        a = xtx[0] + (jitter * torch.eye(m, device=device, dtype=dtype))
        rhs = xty[0]
        chol = torch.linalg.cholesky(a)
        sol = torch.cholesky_solve(rhs[:, None], chol).squeeze(-1)
        return TvAdmmResult(theta=sol[None, :], delta=theta.new_empty((0, m)), dual=theta.new_empty((0, m)), loss=torch.tensor([]))

    delta = torch.zeros((t - 1, m), device=device, dtype=dtype)
    dual = torch.zeros((t - 1, m), device=device, dtype=dtype)

    eye = torch.eye(m, device=device, dtype=dtype)
    alpha = torch.full((t,), 2.0, device=device, dtype=dtype)
    alpha[0] = 1.0
    alpha[-1] = 1.0

    thr = (lambda_tv / rho).to(device=device, dtype=dtype)[None, :]

    losses = []
    for _ in range(num_iters):
        theta_prev = theta

        rhs = torch.empty_like(xty)
        rhs[0] = xty[0] + rho * (theta_prev[1] - delta[0] + dual[0])
        rhs[-1] = xty[-1] + rho * (theta_prev[-2] + delta[-1] - dual[-1])
        rhs[1:-1] = xty[1:-1] + rho * (
            theta_prev[:-2]
            + theta_prev[2:]
            + (delta[:-1] - dual[:-1])
            - (delta[1:] - dual[1:])
        )

        a = xtx + (alpha[:, None, None] * rho) * eye[None, :, :]
        # Numerical jitter on the diagonal for cholesky robustness
        a = a + (jitter * eye)[None, :, :]

        chol = torch.linalg.cholesky(a)
        theta = torch.cholesky_solve(rhs.unsqueeze(-1), chol).squeeze(-1)
        if theta0_anchor is not None:
            if theta0_anchor.shape != (m,):
                raise ValueError("theta0_anchor must have shape [m]")
            theta[0] = theta0_anchor.to(device=device, dtype=dtype)

        diff = theta[1:] - theta[:-1] + dual
        delta = soft_threshold(diff, thr)
        dual = dual + (theta[1:] - theta[:-1] - delta)

        with torch.no_grad():
            # Quadratic part: 0.5 * (theta^T xtx theta - 2 theta^T xty), constant term omitted
            q = 0.5 * torch.einsum("tm,tmn,tn->t", theta, xtx, theta) - torch.einsum("tm,tm->t", theta, xty)
            tv = (lambda_tv[None, :] * torch.abs(theta[1:] - theta[:-1])).sum(dim=1)
            losses.append((q.mean() + tv.mean()).detach().float().cpu())

    return TvAdmmResult(theta=theta, delta=delta, dual=dual, loss=torch.stack(losses))

