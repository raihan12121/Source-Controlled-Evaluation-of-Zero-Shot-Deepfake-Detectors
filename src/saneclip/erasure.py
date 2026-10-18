"""Closed-form linear concept erasure (LEACE-style, Belrose et al. 2023).

Given features X (n x d) and nuisance concept vectors Z (n x k), fit a linear map
that makes the cross-covariance between the erased features and Z exactly zero, so
no linear classifier/regressor can read Z from the features, while moving X as
little as possible (in the whitened metric).

    W   = Sigma_xx^{-1/2}                (pseudo-inverse on the non-degenerate subspace)
    M   = W Sigma_xz
    P   = orthogonal projector onto colspace(M)
    x'  = x - W^+ P W (x - mu)

Erasure is LINEAR only. Always report a nonlinear (MLP) probe as well.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def fit_eraser(
    x: torch.Tensor,
    z: torch.Tensor,
    class_labels: torch.Tensor | None = None,
    eps: float = 1e-6,
    rank_tol: float = 1e-5,
    ridge: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (A, mu) with erased = x - (x - mu) @ A, A shape (d, d).

    If class_labels is given, x and z are centered per class before the covariances
    are estimated ("within-class erasure"), so the real/fake mean difference is not
    treated as nuisance signal.

    ridge > 0 shrinks the feature covariance towards a scaled identity (Sigma_xx + ridge * mean(eig) * I) before it is
    whitened. With few samples relative to the feature dimension the whitening otherwise amplifies estimation noise.
    """
    x = x.double()
    z = z.double()
    if z.ndim == 1:
        z = z[:, None]
    mu = x.mean(0)
    xc = x - mu
    zc = z - z.mean(0)
    if class_labels is not None:
        xc = xc.clone()
        zc = zc.clone()
        for c in class_labels.unique():
            m = class_labels == c
            xc[m] -= xc[m].mean(0)
            zc[m] -= zc[m].mean(0)
    n = x.shape[0]
    sxx = xc.T @ xc / n
    if ridge > 0:
        sxx = sxx + ridge * torch.trace(sxx) / sxx.shape[0] * torch.eye(sxx.shape[0], dtype=sxx.dtype)
    sxz = xc.T @ zc / n
    evals, evecs = torch.linalg.eigh(sxx)
    keep = evals > eps * evals.max().clamp_min(1e-30)
    ev, V = evals[keep], evecs[:, keep]
    W = V @ torch.diag(ev.rsqrt()) @ V.T
    W_pinv = V @ torch.diag(ev.sqrt()) @ V.T
    M = W @ sxz
    U, S, _ = torch.linalg.svd(M, full_matrices=False)
    U = U[:, S > rank_tol * S.max().clamp_min(1e-30)] if S.numel() else U[:, :0]
    P = U @ U.T
    # x_erased = x - W^+ P W (x - mu)  ->  row-vector form: (x - mu) @ (W^+ P W)^T
    A = (W_pinv @ P @ W).T
    return A.float(), mu.float()


class LinearEraser(nn.Module):
    """Fixed (non-trainable) affine eraser. Identity until fit() is called."""

    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("A", torch.zeros(dim, dim))
        self.register_buffer("mu", torch.zeros(dim))
        self.fitted = False

    @torch.no_grad()
    def fit(self, x: torch.Tensor, z: torch.Tensor, class_labels: torch.Tensor | None = None, ridge: float = 0.0) -> int:
        A, mu = fit_eraser(x.cpu(), z.cpu(), None if class_labels is None else class_labels.cpu(), ridge=ridge)
        self.A.copy_(A.to(self.A.device))
        self.mu.copy_(mu.to(self.mu.device))
        self.fitted = True
        return int(torch.linalg.matrix_rank(A))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.fitted:
            return x
        return x - (x - self.mu) @ self.A
