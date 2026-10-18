"""Choose the eraser's fit-sample size and ridge by measuring leakage on HELD-OUT videos.

Features (unit-norm backbone output) of a balanced sample of FF++ train crops are extracted once on the GPU. The videos
are split into a fit pool and a held-out pool. For each (n_fit, ridge) the eraser is fit on n_fit crops of the fit pool
and applied to everything; we then measure on the held-out videos
  * cross-covariance with the identity concept (ratio to the un-erased value; 0 = perfectly removed),
  * identity R^2 of a ridge probe trained on ERASED fit-pool features and tested on erased held-out features
    (a fair leakage test: ~0 or negative means identity is no longer linearly readable),
  * real-vs-fake linear-probe AUROC (should stay high: erasure must not destroy the label).
Eraser fits are tiny matrix operations (CPU, float64); the probes run on the GPU (src/saneclip/probes.py).

  python scripts/16_erasure_grid.py --ckpt outputs/smoke/b16_erasure/last.pt
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import saneclip  # noqa: F401,E402
from saneclip.data.dataset import FaceDataset  # noqa: E402
from saneclip.engine import load_trainable  # noqa: E402
from saneclip.erasure import fit_eraser  # noqa: E402
from saneclip.models import build_model  # noqa: E402
from saneclip.probes import logreg_fit, ridge_fit_predict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--identity_npz", default="data/identity_pca64.npz")
    ap.add_argument("--cache", default="outputs/smoke/grid_feats.npz")
    ap.add_argument("--ks", type=int, nargs="+", default=[64], help="number of identity PCA components to erase")
    ap.add_argument("--nfits", type=int, nargs="+", default=[1000, 2000, 4000, 8000])
    ap.add_argument("--ridges", type=float, nargs="+", default=[0.0, 1e-3, 1e-2, 1e-1, 1.0])
    a = ap.parse_args()
    dev = torch.device("cuda")

    zz = np.load(a.identity_npz, allow_pickle=True)
    ident = dict(zip(zz["paths"].tolist(), zz["vecs"]))
    tv = pd.read_csv("data/manifests/train_val.csv", dtype={"video_id": str, "source_video_id": str})
    tr = tv[(tv.split == "train") & (tv.category != "recon") & tv.path.isin(ident)]
    df = pd.concat([g.sample(a.n // 2, random_state=1) for _, g in tr.groupby("label")]).reset_index(drop=True)

    if os.path.exists(a.cache):
        X = torch.from_numpy(np.load(a.cache)["X"])
    else:
        ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
        m = build_model(ck["cfg"])
        load_trainable(m, ck["state"])
        m.to(dev).eval()
        out = []
        with torch.no_grad():  # GPU forward pass; single-process loading (worker processes hung on this machine)
            for b in DataLoader(FaceDataset(df, train=False, size=224), batch_size=128, num_workers=0):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out.append(m.features(b["image"].to(dev)).float().cpu())
        X = torch.cat(out)
        os.makedirs(os.path.dirname(a.cache), exist_ok=True)
        np.savez(a.cache, X=X.numpy())
        del m
        torch.cuda.empty_cache()

    Z = torch.from_numpy(np.stack([ident[p] for p in df.path])).float()
    y = df.label.to_numpy()
    srcs = df.source_video_id.unique()
    rng = np.random.default_rng(0)
    held = set(rng.choice(srcs, int(0.3 * len(srcs)), replace=False))
    H = df.source_video_id.isin(held).to_numpy()
    fit_pool = np.flatnonzero(~H)
    print(f"{len(df)} crops; fit pool {len(fit_pool)}, held-out {int(H.sum())} (videos disjoint)", flush=True)

    def cc(F, Zt):
        Fc, Zc = F - F.mean(0), Zt - Zt.mean(0)
        return float((Fc.T @ Zc / len(F)).norm())

    yh = y[H]
    print(f"{'k':>3} {'n_fit':>6} {'ridge':>7} | {'cross-cov ratio':>15} | {'identity R2':>11} | {'label AUROC':>11}")
    for k in a.ks:
        Zk = Z[:, :k]
        Zn, Zh = Zk.numpy(), Zk[H].numpy()

        def leakage(F):  # probes trained on the fit pool, tested on held-out videos (GPU)
            Fn = F.numpy()
            r2 = r2_score(Zh, ridge_fit_predict(Fn[~H], Zn[~H], Fn[H], alpha=1.0, device=dev))
            auc = roc_auc_score(yh, logreg_fit(Fn[~H], y[~H], C=10.0, device=dev)(Fn[H]))
            return r2, auc

        base_cc = cc(X[H], Zk[H])
        r2_0, auc_0 = leakage(X)
        print(f"{k:3d} no erasure       | cross-cov {base_cc:.4f}  |  {r2_0:+11.4f} | {auc_0:11.4f}", flush=True)
        for n_fit in a.nfits:
            idx = rng.choice(fit_pool, min(n_fit, len(fit_pool)), replace=False)
            for ridge in a.ridges:
                A, mu = fit_eraser(X[idx], Zk[idx], torch.from_numpy(y[idx]).long(), ridge=ridge)  # CPU, float64
                E = X - (X - mu) @ A
                r2, auc = leakage(E)
                print(f"{k:3d} {n_fit:6d} {ridge:7.0e} | {cc(E[H], Zk[H]) / base_cc:15.3f} | {r2:+11.4f} | {auc:11.4f}", flush=True)


if __name__ == "__main__":
    main()
