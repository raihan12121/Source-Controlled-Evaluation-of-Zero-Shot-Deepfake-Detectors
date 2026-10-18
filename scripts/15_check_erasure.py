"""Verify on real data that the eraser really removes what it claims to, using HELD-OUT videos.

For a trained checkpoint it extracts the unit-norm backbone features z of a balanced sample of FF++ train crops, splits
the sample by source video into fit and held-out parts, and compares z (before erasure) with E(z) (after) on:
  * cross-covariance with the erased concept (should drop to ~0),
  * held-out ridge regression R^2 of the concept from the features (linear leakage; should drop to ~0),
  * a nonlinear (MLP) probe R^2 (erasure is only linear, so some leakage may remain: reported, not hidden),
  * held-out real-vs-fake linear-probe AUROC (should stay high: erasure must not destroy the label signal).

  python scripts/15_check_erasure.py --ckpt outputs/smoke/b16_erasure/last.pt [--n 6000] [--nuisance identity]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.neural_network import MLPRegressor
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import saneclip  # noqa: F401,E402
from saneclip.data.dataset import FaceDataset  # noqa: E402
from saneclip.engine import load_trainable  # noqa: E402
from saneclip.models import build_model  # noqa: E402
from saneclip.probes import logreg_fit, ridge_fit_predict  # noqa: E402


@torch.no_grad()
def features(model, df, device, bs=128):
    ds = FaceDataset(df, train=False, size=224)
    out = []
    for b in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=2):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out.append(model.features(b["image"].to(device)).float().cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--identity_npz", default="data/identity_pca64.npz")
    a = ap.parse_args()
    device = torch.device("cuda")
    ck = torch.load(a.ckpt, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    model = build_model(cfg)
    load_trainable(model, ck["state"])
    if model.eraser is None or not ck.get("eraser_fitted", False):
        raise SystemExit("checkpoint has no fitted eraser")
    model.eraser.fitted = True  # the flag is not part of the saved tensors; without it the eraser passes features through
    model.to(device).eval()

    z_all = np.load(a.identity_npz, allow_pickle=True)
    k = int(cfg["erasure"].get("identity_k", 8))  # the checkpoint was trained to erase this many leading identity components
    ident = dict(zip(z_all["paths"].tolist(), z_all["vecs"][:, :k]))
    tv = pd.read_csv("data/manifests/train_val.csv", dtype={"video_id": str, "source_video_id": str})
    tr = tv[(tv.split == "train") & (tv.category != "recon") & tv.path.isin(ident)]
    df = pd.concat([g.sample(min(len(g), a.n // 2), random_state=0) for _, g in tr.groupby("label")]).reset_index(drop=True)
    srcs = df.source_video_id.unique()
    rng = np.random.default_rng(0)
    held = set(rng.choice(srcs, int(0.3 * len(srcs)), replace=False))
    is_held = df.source_video_id.isin(held).to_numpy()
    print(f"{len(df)} crops from {len(srcs)} source videos; held-out videos: {len(held)} ({is_held.sum()} crops)", flush=True)

    Z = torch.from_numpy(np.stack([ident[p] for p in df.path])).float()
    X = features(model, df, device)                       # before erasure (unit norm)
    with torch.no_grad():
        E = model.eraser(X.to(device)).cpu()               # after erasure
    y = df.label.to_numpy()

    def cross_cov_norm(F_):
        Fc, Zc = F_ - F_.mean(0), Z - Z.mean(0)
        return float((Fc.T @ Zc / len(F_)).norm())

    print(f"\nconcept: identity (ArcFace PCA, leading components), eraser rank {int(torch.linalg.matrix_rank(model.eraser.A))}")
    print(f"cross-covariance norm  before {cross_cov_norm(X):.5f}   after {cross_cov_norm(E):.5f}")
    for name, F_ in (("before", X), ("after ", E)):
        Fn = F_.numpy()
        # probes on the GPU (ridge / logistic regression); the nonlinear MLP probe stays on the CPU (scikit-learn)
        r2_lin = r2_score(Z.numpy()[is_held], ridge_fit_predict(Fn[~is_held], Z.numpy()[~is_held], Fn[is_held], alpha=1.0, device=device))
        mlp = MLPRegressor(hidden_layer_sizes=(256,), max_iter=200, random_state=0).fit(Fn[~is_held] * 10, Z.numpy()[~is_held])
        r2_mlp = r2_score(Z.numpy()[is_held], mlp.predict(Fn[is_held] * 10))
        auc = roc_auc_score(y[is_held], logreg_fit(Fn[~is_held], y[~is_held], C=10.0, device=device)(Fn[is_held]))
        print(f"{name}: held-out identity R2  linear {r2_lin:+.4f}   MLP {r2_mlp:+.4f}   |  real-vs-fake linear-probe AUROC {auc:.4f}")

if __name__ == "__main__":
    main()
