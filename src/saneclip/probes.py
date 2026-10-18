"""Held-out nuisance probes: how much identity / source / compression can be read from features?"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def probe_accuracy(x_tr, y_tr, x_te, y_te, kind: str = "linear", seed: int = 0) -> dict:
    """Train a probe on (x_tr, y_tr), score on held-out (x_te, y_te). Chance = majority rate."""
    sc = StandardScaler().fit(x_tr)
    xt, xe = sc.transform(x_tr), sc.transform(x_te)
    clf = (
        LogisticRegression(max_iter=2000, C=1.0)
        if kind == "linear"
        else MLPClassifier((256,), max_iter=300, random_state=seed)
    )
    clf.fit(xt, y_tr)
    vals, counts = np.unique(y_te, return_counts=True)
    return {"acc": float(clf.score(xe, y_te)), "chance": float(counts.max() / counts.sum()), "kind": kind}


# ----------------------------------------------------------------------------------------------------------------------
# GPU probes (PyTorch). Same models as scikit-learn's Ridge / LogisticRegression but solved on the GPU in float32/float64,
# which turns minutes into seconds when hundreds of probes are needed (mechanism probes, erasure grids).
# ----------------------------------------------------------------------------------------------------------------------
import torch  # noqa: E402


def _dev(device):
    return torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ridge_fit_predict(x_tr, y_tr, x_te, alpha: float = 1.0, device=None):
    """Closed-form ridge regression with an unpenalised intercept (matches sklearn.linear_model.Ridge). Returns predictions
    (n_te, k) as a numpy array. float64 solve for accuracy; the matrices are at most a few thousand wide."""
    dev = _dev(device)
    X = torch.as_tensor(np.asarray(x_tr), dtype=torch.float64, device=dev)
    Y = torch.as_tensor(np.asarray(y_tr), dtype=torch.float64, device=dev)
    if Y.ndim == 1:
        Y = Y[:, None]
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    d = Xc.shape[1]
    W = torch.linalg.solve(Xc.T @ Xc + alpha * torch.eye(d, dtype=Xc.dtype, device=dev), Xc.T @ Yc)
    Xt = torch.as_tensor(np.asarray(x_te), dtype=torch.float64, device=dev)
    return ((Xt - mx) @ W + my).cpu().numpy()


def logreg_fit(x_tr, y_tr, C: float = 1.0, max_iter: int = 200, device=None):
    """L2-regularised binary logistic regression by L-BFGS on the GPU; same objective as sklearn
    (C * sum of log-loss + 0.5 ||w||^2, intercept unpenalised). Returns a callable giving decision values."""
    dev = _dev(device)
    X = torch.as_tensor(np.asarray(x_tr), dtype=torch.float32, device=dev)
    y = torch.as_tensor(np.asarray(y_tr), dtype=torch.float32, device=dev)
    n, d = X.shape
    w = torch.zeros(d, device=dev, requires_grad=True)
    b = torch.zeros(1, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, tolerance_grad=1e-7, tolerance_change=1e-10,
                            history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, y) + (w * w).sum() / (2.0 * C * n)
        loss.backward()
        return loss

    opt.step(closure)
    w_, b_ = w.detach(), b.detach()

    def decision(x):
        return (torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev) @ w_ + b_).cpu().numpy()

    return decision
