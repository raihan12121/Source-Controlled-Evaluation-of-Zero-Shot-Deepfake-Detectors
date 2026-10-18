"""WP2: which KIND of cue separates real from fake without looking at the forgery? One source-only probe per feature group.

Feature groups (computed on the 224x224 crop the detectors see):
  colour      per-channel mean and std (6)
  sharpness   Laplacian variance, per-channel residual noise (4)
  frequency   24-bin log radial power spectrum + high-frequency energy ratio (25)
  compression 8x8 blockiness (horizontal, vertical), PNG size of the crop (3)
  border      colour/sharpness/frequency statistics of the outer 20% border only, face centre masked (8)
  all         everything above
Each group: gradient-boosted classifier, 5-fold CV grouped by video, AUROC. Near 0.5 = this kind of cue does not leak.

  python scripts/47_leak_probes.py --sets celebdf df40_CollabDiff df40m_CollabDiff ...   [--n 2000] [--workers 6]
Output: outputs/E1_source_only/leak_probes.csv (appends/updates rows per set)
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

GROUPS = {"colour": slice(0, 6), "sharpness": slice(6, 10), "frequency": slice(10, 35), "compression": slice(35, 38),
          "border": slice(38, 46)}
OUT = "outputs/E1_source_only/leak_probes.csv"


def radial_psd(g, bins=24):
    f = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))) ** 2
    yy, xx = np.indices(f.shape)
    r = np.hypot(yy - f.shape[0] / 2, xx - f.shape[1] / 2)
    rmax = f.shape[0] / 2
    idx = np.clip((r / rmax * bins).astype(int), 0, bins - 1)
    psd = np.bincount(idx.ravel(), f.ravel(), bins) / np.maximum(np.bincount(idx.ravel(), minlength=bins), 1)
    return np.log(psd + 1e-6), f, r


def feats(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    imgf = img.astype(np.float32)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    colour = [*imgf.reshape(-1, 3).mean(0), *imgf.reshape(-1, 3).std(0)]
    lap = cv2.Laplacian(g, cv2.CV_32F)
    noise = [float(np.abs(c - cv2.GaussianBlur(c, (3, 3), 0)).mean()) for c in cv2.split(imgf)]
    sharp = [float(lap.var()), *noise]
    lpsd, f, r = radial_psd(g)
    hf = f[r > 0.35 * f.shape[0]].mean() / (f.mean() + 1e-6)
    freq = [*lpsd, float(hf)]
    dh, dv = np.abs(np.diff(g, axis=1)), np.abs(np.diff(g, axis=0))
    comp = [dh[:, 7::8].mean() / (dh.mean() + 1e-6), dv[7::8, :].mean() / (dv.mean() + 1e-6), os.path.getsize(path) / 1000.0]
    h, w = g.shape
    b = int(0.2 * h)
    mask = np.ones_like(g, bool)
    mask[b:h - b, b:w - b] = False
    gb, lb = g[mask], lap[mask]
    fb = np.abs(np.fft.fft2(g * mask)) ** 2
    border = [*imgf[mask].mean(0), float(gb.std()), float(lb.var()), float(np.abs(lb).mean()),
              float(fb[h // 4:3 * h // 4, w // 4:3 * w // 4].mean() / (fb.mean() + 1e-6)), float(gb.mean())]
    return np.array(colour + sharp + freq + comp + border, dtype=np.float64)


def cv_auroc(X, y, groups):
    if len(np.unique(y)) < 2 or len(np.unique(groups)) < 5:
        return float("nan")
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        p[te] = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=2000, help="max frames per class")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    old = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
    rows = []
    for s in a.sets:
        df = pd.read_csv(f"data/manifests/eval_{s}.csv", dtype={"video_id": str, "source_video_id": str})
        d = pd.concat([g.sample(min(len(g), a.n), random_state=0) for _, g in df.groupby("label")]).reset_index(drop=True)
        with ThreadPoolExecutor(a.workers) as ex:
            X = np.stack(list(ex.map(feats, d.path, chunksize=32)))
        y, grp = d.label.to_numpy().astype(int), d.source_video_id.fillna(d.video_id).to_numpy()
        r = {"set": s, "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum())}
        for gname, sl in GROUPS.items():
            r[gname] = round(cv_auroc(X[:, sl], y, grp), 4)
        r["all"] = round(cv_auroc(X, y, grp), 4)
        rows.append(r)
        print(s, {k: r[k] for k in list(GROUPS) + ["all"]}, flush=True)
    new = pd.DataFrame(rows)
    if len(old):
        old = old[~old.set.isin(new.set)]
    pd.concat([old, new]).to_csv(OUT, index=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
