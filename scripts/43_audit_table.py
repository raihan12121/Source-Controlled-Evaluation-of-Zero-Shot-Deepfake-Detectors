"""Audit table: 9 detectors x 17 sets, grouped by source-only leakage, with threshold sensitivity and a set-bootstrap CI.

  python scripts/43_audit_table.py     -> outputs/tables/T_audit.md, T_audit.csv
"""
import csv
import json
import os

import numpy as np

SETS = ["celebdf", "dfdcp", "dfdc", "dfd", "wild", "df40_CollabDiff", "df40_DiT", "df40_MidJourney", "df40_StyleGANXL",
        "df40_deepfacelab", "df40_heygen", "df40_pixart", "df40_sadtalker", "df40_sd2.1", "df40_simswap", "df40_styleclip",
        "df40_whichfaceisreal"]
MODELS = {"GenD-recipe L/14 (ours, A1, 3 seeds)": ["outputs/E0/L14_paired_90ep_seed0", "outputs/E0/L14_A1_90ep_seed1", "outputs/E0/L14_A1_90ep_seed2"],
          "+ recon negatives L/14 (ours, A2, 3 seeds)": ["outputs/E0/L14_recon_90ep_seed0", "outputs/E0/L14_A2_90ep_seed1", "outputs/E0/L14_A2_90ep_seed2"],
          "GenD-recipe B/16 (ours, A1)": "outputs/E0/B16_paired_90ep_seed0", "Effort": "outputs/E0/effort_ffpp",
          "Forensics Adapter": "outputs/E0/forada_ffpp", "SBI": "outputs/E0/sbi_ffc23", "Xception": "outputs/E0/xception_ffpp",
          "UnivFD linear": "outputs/E0/univfd_L14/linear", "UnivFD kNN": "outputs/E0/univfd_L14/knn"}
src = {r["set"]: float(r["auroc_pixel"]) for r in csv.DictReader(open("outputs/E1_source_only/source_only.csv"))}
def _auc(d, s):
    ds = d if isinstance(d, list) else [d]
    return float(np.mean([json.load(open(f"{x}/eval/{s}.json"))["video_auroc"] for x in ds]))   # seed mean when several


A = np.array([[_auc(d, s) for s in SETS] for d in MODELS.values()])   # (models, sets)
so = np.array([src[s] for s in SETS])


def ranks(v):
    return np.argsort(np.argsort(-v)) + 1.0


def rho(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def group_rho(mask_clean, mask_leaky, rng=None):
    ci = np.flatnonzero(mask_clean); li = np.flatnonzero(mask_leaky)
    if rng is not None:
        ci, li = rng.choice(ci, len(ci)), rng.choice(li, len(li))
    return rho(A[:, ci].mean(1), A[:, li].mean(1))


out = ["# Audit: detector ranking on source-clean vs source-leaky sets\n",
       "Video AUROC; zero-shot, trained on FF++ c23 only. Source-only AUROC = what a gradient-boosted classifier on pixel statistics "
       "reaches without looking at the face (E1).\n", "| set | source-only | " + " | ".join(MODELS) + " |", "|---|---|" + "---|" * len(MODELS)]
for j, s in enumerate(SETS):
    out.append(f"| {s} | {so[j]:.2f} | " + " | ".join(f"{A[i, j]:.3f}" for i in range(len(MODELS))) + " |")
out += ["", "## Rank agreement between source-clean and source-leaky sets (Spearman over the 9 detectors' mean AUROC)", "",
        "| clean/leaky cut (source-only AUROC) | n clean | n leaky | Spearman | 95% set-bootstrap CI |", "|---|---|---|---|---|"]
rng = np.random.default_rng(0)
for thr in (0.6, 0.7, 0.85, 0.9):
    c, l = so < thr, so >= thr
    if c.sum() < 2:
        continue
    bs = [group_rho(c, l, rng) for _ in range(2000)]
    bs = [b for b in bs if not np.isnan(b)]
    out.append(f"| {thr} | {int(c.sum())} | {int(l.sum())} | {group_rho(c, l):.2f} | [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}] |")
c, l = so < 0.7, so >= 0.7
out += ["", "## Mean AUROC and rank at the 0.7 cut", "", "| detector | clean mean (rank) | leaky mean (rank) | rank change |", "|---|---|---|---|"]
mc, ml = A[:, c].mean(1), A[:, l].mean(1)
rc, rl = ranks(mc), ranks(ml)
for i, m in enumerate(MODELS):
    out.append(f"| {m} | {mc[i]:.3f} ({int(rc[i])}) | {ml[i]:.3f} ({int(rl[i])}) | {int(rc[i] - rl[i]):+d} |")
os.makedirs("outputs/tables", exist_ok=True)
open("outputs/tables/T_audit.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out[-22:]))
