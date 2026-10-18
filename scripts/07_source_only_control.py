"""E1: source-only control. Can TRIVIAL source statistics separate real from fake in each benchmark?

For every eval manifest two small gradient-boosting classifiers are trained with video-grouped 5-fold CV:
  meta   : dataset-construction metadata only (original width/height, file type)       -> leak in how the set was built
  pixel  : simple statistics of the 224x224 crop the model actually sees (colour mean/std, Laplacian variance, high-
           frequency energy, 8x8 blockiness, PNG file size, per-channel noise)         -> leak the model could exploit
Read: AUROC near 0.5 = clean; above about 0.7 = leaky (report with a caveat or prefer the matched variant).

  python scripts/07_source_only_control.py [--n 3000] [--sets celebdf dfdc ...]
Output: outputs/E1_source_only/source_only.csv
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold


def pixel_feats(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    f = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean())))
    yy, xx = np.indices(f.shape)
    r = np.hypot(yy - f.shape[0] / 2, xx - f.shape[1] / 2)
    hf = f[r > 0.35 * f.shape[0]].mean() / (f.mean() + 1e-6)
    d = np.abs(np.diff(g, axis=1))
    block = d[:, 7::8].mean() / (d.mean() + 1e-6)                      # 8-px block boundary strength
    noise = [float(np.abs(c - cv2.GaussianBlur(c, (3, 3), 0)).mean()) for c in cv2.split(img.astype(np.float32))]
    return [*img.reshape(-1, 3).mean(0), *img.reshape(-1, 3).std(0), float(lap.var()), float(hf), float(block),
            os.path.getsize(path) / 1000.0, *noise]


def cv_auroc(X, y, groups, seed=0):
    if len(np.unique(y)) < 2 or len(np.unique(groups)) < 5:
        return float("nan")
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            return float("nan")
        p[te] = HistGradientBoostingClassifier(max_iter=100, random_state=seed).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="max rows per manifest (balanced random sample)")
    ap.add_argument("--sets", nargs="*", default=None)
    a = ap.parse_args()
    names = a.sets or sorted(f[len("eval_"):-4] for f in os.listdir("data/manifests") if f.startswith("eval_") and f.endswith(".csv"))
    os.makedirs("outputs/E1_source_only", exist_ok=True)
    rng = np.random.default_rng(0)
    out = []
    for name in names:
        df = pd.read_csv(f"data/manifests/eval_{name}.csv", dtype={"video_id": str, "source_video_id": str})
        k = a.n // 2
        parts = [g.sample(min(len(g), k), random_state=0) for _, g in df.groupby("label")]
        df = pd.concat(parts, ignore_index=True)
        # Group by SOURCE video so a real video and the fakes made from it always fall in the same fold. Grouping by
        # video_id lets the classifier learn "this background = fake" from a fake and mislabel its real twin (AUROC < 0.5).
        y, groups = df.label.to_numpy(), df.source_video_id.to_numpy()
        ext = df.compression.str.lower().map({"png": 0, "jpg": 1, "jpeg": 1}).fillna(2).to_numpy()
        meta = np.c_[df.orig_w, df.orig_h, ext]
        with ThreadPoolExecutor(8) as ex:
            pix = np.array(list(ex.map(pixel_feats, df.path, chunksize=32)))
        meta_const = bool((meta.std(0) == 0).all())  # identical size and format for every image: nothing to learn
        r = dict(set=name, n_real=int((y == 0).sum()), n_fake=int((y == 1).sum()),
                 auroc_meta=0.5 if meta_const else cv_auroc(meta, y, groups), auroc_pixel=cv_auroc(pix, y, groups))
        out.append(r)
        top = max(np.nan_to_num(r["auroc_meta"]), np.nan_to_num(r["auroc_pixel"]))
        if name.startswith("aligned"):  # real vs VAE reconstruction: the ONLY difference is the decoder fingerprint
            flag = "fingerprint-only (not a confound)"
        else:
            flag = "LEAKY" if top > 0.7 else ("suspicious" if top > 0.6 else "ok")
        print(f"{name:26s} real={r['n_real']:5d} fake={r['n_fake']:5d}  meta={r['auroc_meta']:.3f}  pixel={r['auroc_pixel']:.3f}  {flag}", flush=True)
        r["flag"] = flag
    pd.DataFrame(out).to_csv("outputs/E1_source_only/source_only.csv", index=False)
    print("wrote outputs/E1_source_only/source_only.csv")


if __name__ == "__main__":
    main()
