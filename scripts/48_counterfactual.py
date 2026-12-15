"""WP1/WP4 analysis: do detector scores and rankings change when the DF40 test sets are resolution/compression matched?

Variants of each of the 12 DF40 sets: df40 (original), df40m (both classes at 128 px), df40p (both at the pair's smaller
native size), df40pj (df40p + identical JPEG q75). Detectors: our ViT-L/14 A1 and A2 (mean of 3 seeds), ViT-B/16 A1,
Effort, Forensics Adapter, SBI, Xception, UnivFD linear and kNN.

Outputs (outputs/tables/):
  counterfactual_auroc.csv      long table: detector x set x variant AUROC (+ per-seed for A1/A2)
  counterfactual.md             (1) mean AUROC and rank per detector per variant, Kendall tau vs original with bootstrap CI
                                (2) per-set AUROC change (matched - original) per detector
                                (3) reconstruction-negative gain (A2 - A1, 3 seeds) per set per variant
                                (4) source-only leak per variant (from leak_probes.csv)
  python scripts/48_counterfactual.py
"""
import json
import os

import numpy as np
import pandas as pd

M = ["CollabDiff", "DiT", "MidJourney", "StyleGANXL", "deepfacelab", "heygen", "pixart", "sadtalker", "sd2.1", "simswap",
     "styleclip", "whichfaceisreal"]
V = {"df40": "original", "df40m": "matched 128 px", "df40p": "matched pair-min", "df40pj": "pair-min + JPEG75"}
A1 = ["outputs/E0/L14_paired_90ep_seed0", "outputs/E0/L14_A1_90ep_seed1", "outputs/E0/L14_A1_90ep_seed2"]
A2 = ["outputs/E0/L14_recon_90ep_seed0", "outputs/E0/L14_A2_90ep_seed1", "outputs/E0/L14_A2_90ep_seed2"]
DET = {"L14 A1 (3 seeds)": A1, "L14 A2 recon (3 seeds)": A2, "B16 A1": ["outputs/E0/B16_paired_90ep_seed0"],
       "Effort": ["outputs/E0/effort_ffpp"], "Forensics Adapter": ["outputs/E0/forada_ffpp"], "SBI": ["outputs/E0/sbi_ffc23"],
       "Xception": ["outputs/E0/xception_ffpp"], "UnivFD linear": ["outputs/E0/univfd_L14/linear"],
       "UnivFD kNN": ["outputs/E0/univfd_L14/knn"]}


def auc(d, s):
    f = f"{d}/eval/{s}.json"
    return json.load(open(f))["video_auroc"] if os.path.exists(f) else np.nan


def ranks(v):
    return pd.Series(v).rank(ascending=False).to_numpy()


def kendall(a, b):
    n, c = len(a), 0
    for i in range(n):
        for j in range(i + 1, n):
            c += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return c / (n * (n - 1) / 2)


rows = []
for det, dirs in DET.items():
    for v in V:
        for m in M:
            vals = [auc(d, f"{v}_{m}") for d in dirs]
            rows.append(dict(detector=det, variant=v, set=m, auroc=float(np.nanmean(vals)), n_seeds=int(np.sum(~np.isnan(vals))),
                             per_seed=";".join(f"{x:.4f}" for x in vals)))
L = pd.DataFrame(rows)
os.makedirs("outputs/tables", exist_ok=True)
L.to_csv("outputs/tables/counterfactual_auroc.csv", index=False)
missing = L[L.n_seeds == 0]
dets = list(DET)
A = {v: np.array([[L[(L.detector == d) & (L.variant == v) & (L.set == m)].auroc.iloc[0] for m in M] for d in dets]) for v in V}

out = ["# Counterfactual: original vs matched DF40 test sets", "",
       f"Detectors: {len(dets)}; sets: {len(M)} DF40 methods; video AUROC (image-level sets: frame = video). Missing cells: {len(missing)}.", "",
       "## 1. Mean AUROC over the 12 sets and rank per variant", "",
       "| detector | " + " | ".join(V.values()) + " |", "|---|" + "---|" * len(V)]
means = {v: np.nanmean(A[v], 1) for v in V}
rk = {v: ranks(means[v]) for v in V}
for i, d in enumerate(dets):
    out.append(f"| {d} | " + " | ".join(f"{means[v][i]:.3f} ({int(rk[v][i])})" for v in V) + " |")
rng = np.random.default_rng(0)
out += ["", "Kendall tau between the detector ranking on the original sets and on each matched variant (bootstrap over the 12 sets, 2000 draws):", "",
        "| variant | tau | 95% CI |", "|---|---|---|"]
for v in list(V)[1:]:
    t = kendall(means["df40"], means[v])
    bs = []
    for _ in range(2000):
        idx = rng.integers(0, len(M), len(M))
        bs.append(kendall(np.nanmean(A["df40"][:, idx], 1), np.nanmean(A[v][:, idx], 1)))
    out.append(f"| {V[v]} | {t:.2f} | [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}] |")

out += ["", "## 2. AUROC change, matched pair-min + JPEG75 minus original (points)", "",
        "| set | " + " | ".join(dets) + " |", "|---|" + "---|" * len(dets)]
for j, m in enumerate(M):
    out.append(f"| {m} | " + " | ".join(f"{(A['df40pj'][i, j] - A['df40'][i, j]) * 100:+.1f}" for i in range(len(dets))) + " |")
out.append("| mean abs change | " + " | ".join(f"{np.nanmean(np.abs(A['df40pj'][i] - A['df40'][i])) * 100:.1f}" for i in range(len(dets))) + " |")

out += ["", "## 3. Reconstruction-negative gain, A2 minus A1 (ViT-L/14, mean of 3 seeds; in brackets: number of seeds with the same sign)", "",
        "| set | " + " | ".join(V.values()) + " |", "|---|" + "---|" * len(V)]
for m in M:
    cells = []
    for v in V:
        a = np.array([auc(d, f"{v}_{m}") for d in A1]); b = np.array([auc(d, f"{v}_{m}") for d in A2]); dl = (b - a) * 100
        same = max((dl > 0).sum(), (dl < 0).sum())
        cells.append(f"{dl.mean():+.1f} ({same}/3)")
    out.append(f"| {m} | " + " | ".join(cells) + " |")

pr = pd.read_csv("outputs/E1_source_only/leak_probes.csv").set_index("set")
out += ["", "## 4. Source-only leak (all low-level features; frequency group in brackets) per variant", "",
        "| set | " + " | ".join(V.values()) + " |", "|---|" + "---|" * len(V)]
for m in M:
    out.append(f"| {m} | " + " | ".join(f"{pr.loc[f'{v}_{m}', 'all']:.2f} ({pr.loc[f'{v}_{m}', 'frequency']:.2f})" for v in V) + " |")
open("outputs/tables/counterfactual.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
