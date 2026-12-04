"""Phase 3.1, all sets: split the official-geometry predictions (scripts/90) back into sets and compare with the harness.

1. Writes outputs/phase3/official_all/E0/<det>/eval/preds_<set>.csv in the layout of outputs/E0 (path = the paper's crop path),
   for the 30 test sets, the 21 Celeb-DF++ sets and 'celebdf_calib'. Celeb-DF itself takes the TRUE official crops from the raw
   videos (scripts/82, outputs/phase3/official/v1_native); celebdf_calib holds the same frames re-cut from our 224 crops.
   Also writes outputs/phase3/official_all/frames_subset.csv (the frames every Phase 3.1 re-analysis is restricted to).
2. Per set and external detector, on the same frames: video AUROC with the harness and with the official crop, and the
   difference with a paired video bootstrap (videos resampled within class, B = 1000).
3. Calibration of the our-crop approximation on Celeb-DF: harness vs true official vs official framing re-cut from our crops.

  python scripts/91_official_split_compare.py   -> outputs/tables/phase3/official_all.{md,csv}, official_calibration.md
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.chdir(ROOT)
OA = "outputs/phase3/official_all"
OUT = "outputs/tables/phase3"
DFB = ["ucf", "srm", "spsl", "f3net", "core", "recce", "effnb4", "capsule", "ffd", "cnnaug", "meso4", "meso4incep"]
DETS = ["sbi_ffc23", "effort_ffpp", "forada_ffpp", "xception_ffpp"] + [f"dfb_{d}" for d in DFB]
NAME = {"sbi_ffc23": "SBI", "effort_ffpp": "Effort", "forada_ffpp": "Forensics Adapter", "xception_ffpp": "Xception (DFB-ckpt)",
        **{f"dfb_{d}": f"DFB {d}" for d in DFB}}
B = 1000


def vauc(df, col):
    v = df.groupby("video_id").agg(y=("label", "first"), s=(col, "mean"))
    return v


def boot_diff(v, rng):
    y = v.y.to_numpy(); a = v.h.to_numpy(); b = v.o.to_numpy()
    i0, i1 = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    d = []
    for _ in range(B):
        ii = np.concatenate([rng.choice(i0, len(i0)), rng.choice(i1, len(i1))])
        d.append(roc_auc_score(y[ii], b[ii]) - roc_auc_score(y[ii], a[ii]))
    return 100 * np.percentile(d, [2.5, 97.5])


def main():
    mem = pd.read_csv(f"{OA}/membership.csv", dtype={"video_id": str})
    crops = pd.read_csv(f"{OA}/crops.csv", dtype={"video_id": str})
    pd.DataFrame({"path": mem.path.unique()}).to_csv(f"{OA}/frames_subset.csv", index=False)
    # Celeb-DF true official: map official crop path -> our path
    cal = {}
    for kind in ("dfb", "sbi"):
        m = pd.read_csv(f"outputs/phase3/official/manifests/eval_celebdf_{kind}.csv")
        cal[kind] = dict(zip(m.path, m.orig_path))
    rows, calib = [], []
    for det in DETS:
        kind = "sbi" if det == "sbi_ffc23" else "dfb"
        P = pd.read_csv(f"{OA}/scores/{det}/preds_all_{kind}.csv")
        P["orig"] = P.path                         # scripts/89 manifests carry the paper's crop path as `path`
        off = dict(zip(P.orig, P.score))
        T = pd.read_csv(f"outputs/phase3/official/v1_native/{det}/preds_celebdf_{kind}.csv")
        true_off = dict(zip(T.path.map(cal[kind]), T.score))
        od = f"{OA}/E0/{det}/eval"
        os.makedirs(od, exist_ok=True)
        for s, g in mem.groupby("set"):
            if s == "celebdf_calib":
                continue
            H = pd.read_csv(f"outputs/E0/{det}/eval/preds_{s}.csv", dtype={"video_id": str}).drop_duplicates("path")
            H = H[H.path.isin(g.path)]
            O = H.assign(score=H.path.map(off)).dropna(subset=["score"])
            O.to_csv(f"{od}/preds_{s}.csv", index=False)
            M = H.rename(columns={"score": "h"}).merge(O[["path", "score"]].rename(columns={"score": "o"}), on="path")
            v = M.groupby("video_id").agg(y=("label", "first"), h=("h", "mean"), o=("o", "mean"))
            lo, hi = boot_diff(v, np.random.default_rng(0))
            src = crops.set_index("orig_path").reindex(g.path)
            rows.append(dict(set=s, detector=NAME[det], frames=len(M), frames_missing=len(H) - len(O), videos=len(v),
                             source=src.source.mode().iloc[0], fallback_share=round(src.fallback.mean(), 4),
                             outside_real=round(src[f"outside_{kind}"][g.set_index("path").label.reindex(src.index).to_numpy() == 0].mean(), 3)
                             if f"outside_{kind}" in src else np.nan,
                             outside_fake=round(src[f"outside_{kind}"][g.set_index("path").label.reindex(src.index).to_numpy() == 1].mean(), 3)
                             if f"outside_{kind}" in src else np.nan,
                             harness=round(roc_auc_score(v.y, v.h), 4), official=round(roc_auc_score(v.y, v.o), 4),
                             diff=round(100 * (roc_auc_score(v.y, v.o) - roc_auc_score(v.y, v.h)), 2), lo=round(lo, 2), hi=round(hi, 2)))
        # Celeb-DF: full true-official predictions (all frames; scripts/73 --frames subset restricts them)
        H = pd.read_csv(f"outputs/E0/{det}/eval/preds_celebdf.csv", dtype={"video_id": str}).drop_duplicates("path")
        H.assign(score=H.path.map(true_off)).to_csv(f"{od}/preds_celebdf.csv", index=False)
        # calibration on the thinned Celeb-DF frames
        g = mem[mem.set == "celebdf_calib"]
        Hc = H[H.path.isin(g.path)].rename(columns={"score": "h"})
        Hc["true_official"] = Hc.path.map(true_off); Hc["from_our_crop"] = Hc.path.map(off)
        Hc = Hc.dropna()
        v = Hc.groupby("video_id").agg(y=("label", "first"), h=("h", "mean"), t=("true_official", "mean"), c=("from_our_crop", "mean"))
        calib.append(dict(detector=NAME[det], harness=round(roc_auc_score(v.y, v.h), 4), true_official=round(roc_auc_score(v.y, v.t), 4),
                          official_from_our_crop=round(roc_auc_score(v.y, v.c), 4),
                          gain_true=round(100 * (roc_auc_score(v.y, v.t) - roc_auc_score(v.y, v.h)), 2),
                          gain_approx=round(100 * (roc_auc_score(v.y, v.c) - roc_auc_score(v.y, v.h)), 2),
                          frame_corr_true_vs_approx=round(np.corrcoef(Hc.true_official, Hc.from_our_crop)[0, 1], 3)))
        print(calib[-1], flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(f"{OUT}/official_all.csv", index=False)
    C = pd.DataFrame(calib)
    C["share_of_true_gain"] = (C.gain_approx / C.gain_true).round(2)
    C.to_csv(f"{OUT}/official_calibration.csv", index=False)
    piv = R.pivot(index="set", columns="detector", values="diff").round(1)
    lines = ["# Phase 3.1, all sets: official-geometry crops vs the paper's harness (scripts/89-91)\n",
             "Video AUROC difference official - harness (points) on the same frames; per-cell 95% CIs in official_all.csv.\n",
             piv.to_markdown(), "",
             "## Mean over sets per detector\n",
             R.groupby("detector")[["harness", "official", "diff"]].mean().round(3).sort_values("diff").to_markdown(), "",
             "## Cells whose interval excludes 0\n",
             f"positive: {int((R.lo > 0).sum())}, negative: {int((R.hi < 0).sum())}, of {len(R)}", ""]
    open(f"{OUT}/official_all.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    open(f"{OUT}/official_calibration.md", "w", encoding="utf-8").write(
        "# Calibration: official framing re-cut from our 224 crops vs true official crops from the raw video (Celeb-DF, <= 8 frames per video)\n\n"
        + C.to_markdown(index=False) + "\n")
    print(C.to_string(index=False))
    print(R.groupby("detector")[["harness", "official", "diff"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
