"""Confusion matrices (video level) for the main models on every evaluation set.

Decision threshold = the one fixed on FF++ VALIDATION at 5% FPR (train_log.json: threshold_fpr5_source_val); it is never tuned on
the target set. Video score = mean frame probability (preds_<set>.csv written by 08_evaluate_all.py).
Output: outputs/figures/confusion/<model>/<set>.png  (one per set)  +  outputs/figures/confusion/<model>/_grid.png
        outputs/figures/confusion/_summary.csv   (TN, FP, FN, TP, TPR, FPR, accuracy, balanced accuracy per model x set)

  python scripts/44_confusion_matrices.py
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from saneclip.metrics import video_aggregate  # noqa: E402

MODELS = {
    "L14_A1_seed0": "outputs/E0/L14_paired_90ep_seed0", "L14_A1_seed1": "outputs/E0/L14_A1_90ep_seed1",
    "L14_A1_seed2": "outputs/E0/L14_A1_90ep_seed2", "L14_A2_seed0": "outputs/E0/L14_recon_90ep_seed0",
    "L14_A2_seed1": "outputs/E0/L14_A2_90ep_seed1", "L14_A2_seed2": "outputs/E0/L14_A2_90ep_seed2",
    "B16_A1_90ep_seed0": "outputs/E0/B16_paired_90ep_seed0",
}
SETS = ["ffpp_test", "ffpp_faceshifter", "celebdf", "dfdcp", "dfdc", "dfd", "wild", "aligned_224", "aligned_512",
        "df40_deepfacelab", "df40_simswap", "df40_heygen", "df40_sadtalker", "df40_whichfaceisreal", "df40_DiT",
        "df40_StyleGANXL", "df40_sd2.1", "df40_MidJourney", "df40_pixart", "df40_CollabDiff", "df40_styleclip"]
OUT = "outputs/figures/confusion"


def draw(ax, cm, title, sub):
    tot = cm.sum(1, keepdims=True)
    pct = cm / np.maximum(tot, 1)
    ax.imshow(pct, vmin=0, vmax=1, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n{pct[i, j] * 100:.0f}%", ha="center", va="center", fontsize=9,
                    color="white" if pct[i, j] > 0.55 else "black")
    ax.set_xticks([0, 1], ["pred real", "pred fake"], fontsize=7)
    ax.set_yticks([0, 1], ["real", "fake"], fontsize=7)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel(sub, fontsize=7)


rows = []
for mname, d in MODELS.items():
    thr = json.load(open(f"{d}/train_log.json"))["threshold_fpr5_source_val"]
    os.makedirs(f"{OUT}/{mname}", exist_ok=True)
    fig, axes = plt.subplots(3, 7, figsize=(21, 9.5))
    for ax, s in zip(axes.ravel(), SETS):
        df = pd.read_csv(f"{d}/eval/preds_{s}.csv", dtype={"video_id": str})
        _, y, sc = video_aggregate(df.video_id.to_numpy(), df.label.to_numpy(), df.score.to_numpy())
        pred = (sc >= thr).astype(int)
        cm = np.array([[((y == 0) & (pred == 0)).sum(), ((y == 0) & (pred == 1)).sum()],
                       [((y == 1) & (pred == 0)).sum(), ((y == 1) & (pred == 1)).sum()]])
        tn, fp, fn, tp = cm.ravel()
        tpr, fpr = tp / max(tp + fn, 1), fp / max(tn + fp, 1)
        rows.append(dict(model=mname, set=s, n_videos=int(cm.sum()), TN=tn, FP=fp, FN=fn, TP=tp, TPR=round(tpr, 4), FPR=round(fpr, 4),
                         accuracy=round((tn + tp) / cm.sum(), 4), balanced_accuracy=round((tpr + 1 - fpr) / 2, 4), threshold=round(thr, 4)))
        sub = f"TPR {tpr:.2f}  FPR {fpr:.2f}  thr {thr:.2f}"
        draw(ax, cm, f"{s}", sub)
        f1, a1 = plt.subplots(figsize=(3.4, 3.4))
        draw(a1, cm, f"{mname} | {s}", sub)
        f1.tight_layout()
        f1.savefig(f"{OUT}/{mname}/{s}.png", dpi=150)
        plt.close(f1)
    fig.suptitle(f"{mname}: video-level confusion matrices at the FF++-validation threshold (5% FPR); rows = true class, % per row",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(f"{OUT}/{mname}/_grid.png", dpi=110)
    plt.close(fig)
    print("done", mname, flush=True)
pd.DataFrame(rows).to_csv(f"{OUT}/_summary.csv", index=False)
print("wrote", len(rows), "rows;", len(MODELS) * (len(SETS) + 1), "images")
