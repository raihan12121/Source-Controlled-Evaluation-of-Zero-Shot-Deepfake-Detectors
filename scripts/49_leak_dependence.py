"""WP4: how strongly does each detector's AUROC depend on a set's source leak, and do detectors differ in that?

Sets: 17 original evaluation sets (Celeb-DF, DFDCP, DFDC, DFD, WildDeepfake, 12 DF40). Leak = source-only AUROC of all
low-level features (leak_probes.csv). Detectors: the 9 of the audit (ViT-L/14 A1/A2 as 3-seed means).

(1) Per detector: OLS slope of AUROC on leak, with a bootstrap over sets (2000 draws).
(2) Two-way fixed effects: AUROC[d,s] = a_d + b_s + c_d * leak_s (c relative to the reference detector L14 A1).
    The set effect b_s absorbs everything common to a set (difficulty, family), so c_d measures whether detector d
    gains MORE than the reference on leakier sets. Bootstrap over sets for CIs.
(3) Within generator family: face-swap sets only (Celeb-DF, DFDCP, DFDC, DFD, DeepFaceLab, SimSwap) and synthesis /
    editing sets only, rank agreement between the cleaner and leakier halves.
Output: outputs/tables/leak_dependence.md
"""
import json
import os

import numpy as np
import pandas as pd

SETS = ["celebdf", "dfdcp", "dfdc", "dfd", "wild"] + [f"df40_{m}" for m in
        ["CollabDiff", "DiT", "MidJourney", "StyleGANXL", "deepfacelab", "heygen", "pixart", "sadtalker", "sd2.1", "simswap", "styleclip", "whichfaceisreal"]]
FAMILY = {"celebdf": "swap", "dfdcp": "swap", "dfdc": "swap", "dfd": "swap", "wild": "mixed", "df40_deepfacelab": "swap", "df40_simswap": "swap",
          "df40_heygen": "reenact", "df40_sadtalker": "reenact", "df40_CollabDiff": "edit", "df40_styleclip": "edit",
          "df40_DiT": "synth", "df40_StyleGANXL": "synth", "df40_sd2.1": "synth", "df40_MidJourney": "synth", "df40_pixart": "synth",
          "df40_whichfaceisreal": "synth"}
DET = {"L14 A1": ["outputs/E0/L14_paired_90ep_seed0", "outputs/E0/L14_A1_90ep_seed1", "outputs/E0/L14_A1_90ep_seed2"],
       "L14 A2 recon": ["outputs/E0/L14_recon_90ep_seed0", "outputs/E0/L14_A2_90ep_seed1", "outputs/E0/L14_A2_90ep_seed2"],
       "B16 A1": ["outputs/E0/B16_paired_90ep_seed0"], "Effort": ["outputs/E0/effort_ffpp"], "Forensics Adapter": ["outputs/E0/forada_ffpp"],
       "SBI": ["outputs/E0/sbi_ffc23"], "Xception": ["outputs/E0/xception_ffpp"], "UnivFD linear": ["outputs/E0/univfd_L14/linear"],
       "UnivFD kNN": ["outputs/E0/univfd_L14/knn"]}
dets = list(DET)
leak = pd.read_csv("outputs/E1_source_only/leak_probes.csv").set_index("set")["all"].reindex(SETS).to_numpy()
A = np.array([[np.mean([json.load(open(f"{d}/eval/{s}.json"))["video_auroc"] for d in dirs]) for s in SETS] for dirs in DET.values()])
rng = np.random.default_rng(0)
B = 2000


def slope(x, y):
    x = x - x.mean()
    return float((x * (y - y.mean())).sum() / (x * x).sum())


def fe_interaction(Am, lk):
    """Least squares for AUROC[d,s] = a_d + b_s + c_d * leak_s with c_0 = 0 (reference detector)."""
    D, S = Am.shape
    rows, yv = [], []
    for d in range(D):
        for s in range(S):
            r = np.zeros(D + S + (D - 1))
            r[d] = 1
            r[D + s] = 1
            if d > 0:
                r[D + S + d - 1] = lk[s]
            rows.append(r); yv.append(Am[d, s])
    X, yv = np.array(rows), np.array(yv)
    coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
    return coef[D + S:]


out = ["# Leak dependence of detector AUROC", "", f"17 original sets; leak = source-only AUROC (all low-level features), range {leak.min():.2f}-{leak.max():.2f}.", "",
       "## 1. Per-detector slope of AUROC on leak (AUROC points per +0.1 leak), bootstrap over sets", "", "| detector | slope | 95% CI |", "|---|---|---|"]
for i, d in enumerate(dets):
    s0 = slope(leak, A[i]) * 10
    bs = []
    for _ in range(B):
        idx = rng.integers(0, len(SETS), len(SETS))
        if np.ptp(leak[idx]) > 0:
            bs.append(slope(leak[idx], A[i, idx]) * 10)
    out.append(f"| {d} | {s0:+.2f} | [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] |")
c0 = fe_interaction(A, leak)
bsc = []
for _ in range(B):
    idx = rng.integers(0, len(SETS), len(SETS))
    if len(np.unique(idx)) > 3:
        bsc.append(fe_interaction(A[:, idx], leak[idx]))
bsc = np.array(bsc)
out += ["", "## 2. Two-way fixed effects: extra AUROC points per +0.1 leak relative to L14 A1 (set effects absorbed)", "",
        "| detector | interaction | 95% CI | CI excludes 0 |", "|---|---|---|---|"]
for k, d in enumerate(dets[1:]):
    lo, hi = np.percentile(bsc[:, k], [2.5, 97.5]) * 10
    out.append(f"| {d} | {c0[k] * 10:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {'yes' if lo > 0 or hi < 0 else 'no'} |")


def ranks(v):
    return pd.Series(v).rank(ascending=False).to_numpy()


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


out += ["", "## 3. Within-family rank agreement (cleaner half vs leakier half of each family)", "", "| family | sets (leak) | Spearman |", "|---|---|---|"]
for fam in ["swap", "synth"]:
    idx = [j for j, s in enumerate(SETS) if FAMILY[s] == fam]
    idx = sorted(idx, key=lambda j: leak[j])
    h = len(idx) // 2
    lo_i, hi_i = idx[:h], idx[h:]
    rho = spearman(A[:, lo_i].mean(1), A[:, hi_i].mean(1))
    desc = ", ".join(f"{SETS[j].replace('df40_', '')} {leak[j]:.2f}" for j in idx)
    out.append(f"| {fam} | {desc} | {rho:.2f} |")
open("outputs/tables/leak_dependence.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
