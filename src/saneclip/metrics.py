"""Evaluation metrics. AUROC is primary; accuracy is never a headline metric."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def auroc(y, s) -> float:
    y = np.asarray(y)
    return float("nan") if len(np.unique(y)) < 2 else float(roc_auc_score(y, s))


def eer(y, s) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    i = np.nanargmin(np.abs(fpr - (1 - tpr)))
    return float((fpr[i] + 1 - tpr[i]) / 2)


def tpr_at_fpr(y, s, target: float) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= target
    return float(tpr[ok].max()) if ok.any() else 0.0


def video_aggregate(video_ids, y, s) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean frame score per video. Returns (video_ids, labels, scores)."""
    df = pd.DataFrame({"v": video_ids, "y": y, "s": s})
    g = df.groupby("v").agg(y=("y", "first"), s=("s", "mean"), ny=("y", "nunique"))
    if (g["ny"] > 1).any():
        raise ValueError("A video has mixed labels")
    return g.index.to_numpy(), g["y"].to_numpy(), g["s"].to_numpy()


def bootstrap_video_ci(y, s, n_boot: int = 1000, seed: int = 0, fn=auroc) -> tuple[float, float, float]:
    """95% CI resampling VIDEOS (inputs must already be video-level)."""
    y, s = np.asarray(y), np.asarray(s)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        v = fn(y[idx], s[idx])
        if not np.isnan(v):
            vals.append(v)
    return fn(y, s), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def summarize(video_ids, y, s) -> dict:
    """Frame- and video-level summary at a threshold-free level (+ TPR@FPR)."""
    out = {"frame_auroc": auroc(y, s), "frame_ap": float(average_precision_score(y, s))}
    _, vy, vs = video_aggregate(video_ids, y, s)
    a, lo, hi = bootstrap_video_ci(vy, vs)
    out.update(
        video_auroc=a, video_auroc_lo=lo, video_auroc_hi=hi, video_eer=eer(vy, vs),
        video_tpr_at_1fpr=tpr_at_fpr(vy, vs, 0.01), video_tpr_at_5fpr=tpr_at_fpr(vy, vs, 0.05),
        n_videos=int(len(vy)), n_real_videos=int((vy == 0).sum()), n_fake_videos=int((vy == 1).sum()),
    )
    return out


def threshold_at_fpr(y, s, target: float = 0.05) -> float:
    """Operating threshold chosen on SOURCE validation only, then frozen for all targets."""
    fpr, _, thr = roc_curve(y, s)
    ok = fpr <= target
    return float(thr[ok][-1]) if ok.any() else float(thr[0])
