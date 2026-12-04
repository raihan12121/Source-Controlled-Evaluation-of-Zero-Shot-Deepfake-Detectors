"""Phase 3.1: compare the external detectors on Celeb-DF under three preprocessings, and with the published numbers.

  harness     the paper's numbers: our crops (square, 1.3 x box, 224) upsampled to the detector's input size
              (outputs/E0/<det>/eval/celebdf.json)
  geom224     official crop geometry, shrunk to 224 and upsampled as in the harness (outputs/phase3/official/v2_geom224)
  official    official crop geometry at the official input size (outputs/phase3/official/v1_native)
All three use the same 16,095 frames of the same 515 videos. "official" is not fully official: insightface replaces dlib /
RetinaFace (scripts/82_official_crops.py).
Published numbers, copied from the files in this repository (not from the papers; to be checked against the papers before citing):
  DeepfakeBench detectors: external/DeepfakeBench/README.md, CDFv2 column, frame-level AUC, FF++ c23 training
                           (the README says these are from the DeepfakeBench paper, v1 benchmark)
  Forensics Adapter: external/ForensicsAdapter/README.md, frame-level CDF-v2 0.900
  SBI: external/SelfBlendedImages/README.md, FF-c23 model, CDF 92.87 % (video level, the SBI inference protocol)
  Effort: no Celeb-DF number in external/Effort-AIGI-Detection/README.md
Interval for the official - harness difference: paired bootstrap over videos (B = 2000; frames of a video stay together).

  python scripts/88_official_compare.py    -> outputs/tables/phase3/official_preprocessing.{md,csv}
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.chdir(ROOT)
sys.path.insert(0, "src")
OUT = "outputs/tables/phase3"
PUB = {"dfb_meso4": (0.6091, "frame"), "dfb_meso4incep": (0.6966, "frame"), "dfb_cnnaug": (0.7027, "frame"),
       "xception_ffpp": (0.7365, "frame"), "dfb_effnb4": (0.7487, "frame"), "dfb_capsule": (0.7472, "frame"),
       "dfb_ffd": (0.7435, "frame"), "dfb_core": (0.7428, "frame"), "dfb_recce": (0.7319, "frame"), "dfb_ucf": (0.7527, "frame"),
       "dfb_f3net": (0.7352, "frame"), "dfb_spsl": (0.7650, "frame"), "dfb_srm": (0.7552, "frame"),
       "forada_ffpp": (0.900, "frame"), "sbi_ffc23": (0.9287, "video"), "effort_ffpp": (np.nan, "-")}
OFF_SET = {"sbi_ffc23": "celebdf_sbi"}
B = 2000


def video_table(preds, key):
    p = pd.read_csv(preds, dtype={"video_id": str})
    p["key"] = p[key]
    return p


def main():
    man = pd.read_csv("outputs/phase3/official/manifests/eval_celebdf_dfb.csv", dtype={"video_id": str})
    orig_of = dict(zip(man.path, man.orig_path))
    man_s = pd.read_csv("outputs/phase3/official/manifests/eval_celebdf_sbi.csv", dtype={"video_id": str})
    orig_of.update(zip(man_s.path, man_s.orig_path))
    rows = []
    for det, (pub, unit) in PUB.items():
        s_off = OFF_SET.get(det, "celebdf_dfb")
        fh = f"outputs/E0/{det}/eval/preds_celebdf.csv"
        fo = f"outputs/phase3/official/v1_native/{det}/preds_{s_off}.csv"
        fg = f"outputs/phase3/official/v2_geom224/{det}/preds_{s_off}.csv"
        if not (os.path.exists(fh) and os.path.exists(fo)):
            print("missing", det); continue
        H = pd.read_csv(fh, dtype={"video_id": str}).drop_duplicates("path")
        O = pd.read_csv(fo, dtype={"video_id": str}); O["path"] = O.path.map(orig_of)
        G = pd.read_csv(fg, dtype={"video_id": str}) if os.path.exists(fg) else None
        if G is not None:
            G["path"] = G.path.map(orig_of)
        M = H[["path", "video_id", "label", "score"]].rename(columns={"score": "h"}).merge(O[["path", "score"]].rename(columns={"score": "o"}), on="path")
        if G is not None:
            M = M.merge(G[["path", "score"]].rename(columns={"score": "g"}), on="path")
        V = M.groupby("video_id").agg(label=("label", "first"), **{c: (c, "mean") for c in ("h", "o", "g") if c in M})
        r = dict(detector=det, published=pub, published_unit=unit, frames=len(M), videos=len(V))
        for c, nm in (("h", "harness"), ("g", "geom224"), ("o", "official")):
            if c in M:
                r[f"{nm}_frame"] = round(roc_auc_score(M.label, M[c]), 4)
                r[f"{nm}_video"] = round(roc_auc_score(V.label, V[c]), 4)
        # paired video bootstrap of official - harness (video level) and geom224 - harness
        rng = np.random.default_rng(0)
        idx = {0: np.flatnonzero(V.label.to_numpy() == 0), 1: np.flatnonzero(V.label.to_numpy() == 1)}
        dv = {"o": [], "g": []}
        y = V.label.to_numpy()
        for _ in range(B):
            ii = np.concatenate([rng.choice(idx[0], len(idx[0])), rng.choice(idx[1], len(idx[1]))])
            base = roc_auc_score(y[ii], V.h.to_numpy()[ii])
            for c in dv:
                if c in V:
                    dv[c].append(roc_auc_score(y[ii], V[c].to_numpy()[ii]) - base)
        for c, nm in (("o", "official"), ("g", "geom224")):
            if dv[c]:
                d = 100 * np.array(dv[c])
                r[f"{nm}_minus_harness_video"] = round(100 * (r[f"{nm}_video"] - r["harness_video"]), 1)
                r[f"{nm}_minus_harness_ci"] = f"[{np.percentile(d, 2.5):+.1f}, {np.percentile(d, 97.5):+.1f}]"
        pcol = "official_frame" if unit == "frame" else "official_video"
        hcol = "harness_frame" if unit == "frame" else "harness_video"
        if not np.isnan(pub):
            r["harness_minus_published"] = round(100 * (r[hcol] - pub), 1)
            r["official_minus_published"] = round(100 * (r[pcol] - pub), 1)
        rows.append(r)
        print(r, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(f"{OUT}/official_preprocessing.csv", index=False)
    show = ["detector", "published", "published_unit", "harness_frame", "geom224_frame", "official_frame", "harness_video", "geom224_video",
            "official_video", "official_minus_harness_video", "official_minus_harness_ci", "geom224_minus_harness_video",
            "geom224_minus_harness_ci", "harness_minus_published", "official_minus_published"]
    open(f"{OUT}/official_preprocessing.md", "w", encoding="utf-8").write(
        "# Phase 3.1: external detectors on Celeb-DF under the paper's and the official preprocessing (scripts/82, 83, 88)\n\n"
        + R[[c for c in show if c in R]].to_markdown(index=False) + "\n")
    print(R[[c for c in show if c in R]].to_string(index=False))


if __name__ == "__main__":
    main()
