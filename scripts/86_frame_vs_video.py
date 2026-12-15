"""Phase 3.2: where does the unit of analysis (frame vs video) change a result?

The paper's metric is video-level AUROC (mean crop score per video), except Sections 5.7 and 5.8, which use frame-level AUROC.
Video-level versions of those two sections are in outputs/tables/phase1/matched_ci.md (script 77) and celebdfpp_ci.md (script 78).
This script compares the two units on the main 30 sets x 24 detectors from the saved per-set results
(outputs/E0/<det>/eval/<set>.json, seeds averaged), and on Celeb-DF++ from the saved per-crop predictions.

  python scripts/86_frame_vs_video.py      -> outputs/tables/phase3/frame_vs_video.{md,csv}
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.chdir(ROOT)
OUT = "outputs/tables/phase3"
os.makedirs(OUT, exist_ok=True)
DF40 = ("CollabDiff DiT MidJourney StyleGANXL deepfacelab heygen pixart sadtalker sd2.1 simswap styleclip whichfaceisreal SiT StyleGAN3 "
        "e4e blendface facedancer fsgan inswap uniface fomm lia tpsm wav2lip").split()
SETS = ["celebdf", "dfdcp", "dfdc", "dfd", "wild", "deepspeak"] + [f"df40_{m}" for m in DF40]
IMAGE_SETS = {f"df40_{m}" for m in ("CollabDiff", "DiT", "MidJourney", "StyleGANXL", "pixart", "sd2.1", "styleclip", "whichfaceisreal",
                                    "SiT", "StyleGAN3", "e4e")}
E0 = "outputs/E0"
DFB = ["ucf", "srm", "spsl", "f3net", "core", "recce", "effnb4", "capsule", "ffd", "cnnaug", "meso4", "meso4incep"]
DET = {"L14 A1": [f"{E0}/L14_paired_90ep_seed0", f"{E0}/L14_A1_90ep_seed1", f"{E0}/L14_A1_90ep_seed2"],
       "L14 A2 recon": [f"{E0}/L14_recon_90ep_seed0", f"{E0}/L14_A2_90ep_seed1", f"{E0}/L14_A2_90ep_seed2"],
       "B16 A1 (90ep)": [f"{E0}/B16_paired_90ep_seed0"],
       "B16 A1 (12ep)": [f"outputs/E3_pilot/A1/seed{i}" for i in range(3)], "B16 A2 (12ep)": [f"outputs/E3_pilot/A2/seed{i}" for i in range(3)],
       "B16 A2f (12ep)": [f"outputs/E3_pilot/A2F/seed{i}" for i in range(3)],
       "Effort": [f"{E0}/effort_ffpp"], "Forensics Adapter": [f"{E0}/forada_ffpp"], "SBI": [f"{E0}/sbi_ffc23"],
       "Xception (DFB-ckpt)": [f"{E0}/xception_ffpp"], "UnivFD linear": [f"{E0}/univfd_L14/linear"], "UnivFD kNN": [f"{E0}/univfd_L14/knn"],
       **{f"DFB {d}": [f"{E0}/dfb_{d}"] for d in DFB}}


def main():
    rows = []
    for s in SETS:
        for d, dirs in DET.items():
            js = [json.load(open(f"{p}/eval/{s}.json")) for p in dirs if os.path.exists(f"{p}/eval/{s}.json")]
            if js:
                rows.append(dict(set=s, detector=d, image_set=s in IMAGE_SETS, frame=np.mean([j["frame_auroc"] for j in js]),
                                 video=np.mean([j["video_auroc"] for j in js])))
    R = pd.DataFrame(rows)
    R["diff_points"] = 100 * (R.video - R.frame)
    R.to_csv(f"{OUT}/frame_vs_video.csv", index=False)
    vid = R[~R.image_set]
    lines = ["# Phase 3.2: frame- vs video-level AUROC (scripts/86)\n",
             f"Main study, {R.set.nunique()} sets x {R.detector.nunique()} detectors ({len(R)} cells; {R[R.image_set].set.nunique()} image sets have "
             "one crop per 'video', so frame = video there).\n",
             "## Video sets: video minus frame AUROC (points)\n",
             f"- cells: {len(vid)}; mean {vid.diff_points.mean():+.2f}; median {vid.diff_points.median():+.2f}; "
             f"5th-95th percentile {np.percentile(vid.diff_points, 5):+.2f} to {np.percentile(vid.diff_points, 95):+.2f}; "
             f"min {vid.diff_points.min():+.2f}; max {vid.diff_points.max():+.2f}",
             f"- cells where video < frame: {(vid.diff_points < 0).sum()}", ""]
    # per set: does the detector ranking change?
    per = []
    for s, g in vid.groupby("set", sort=False):
        per.append(dict(set=s, mean_diff=round(g.diff_points.mean(), 2), spearman_frame_vs_video=round(spearmanr(g.frame, g.video).statistic, 3),
                        kendall=round(kendalltau(g.frame, g.video).statistic, 3),
                        best_frame=g.loc[g.frame.idxmax(), "detector"], best_video=g.loc[g.video.idxmax(), "detector"]))
    P = pd.DataFrame(per)
    lines += ["Per video set: detector ranking under the two units\n", P.to_markdown(index=False), ""]
    # mean over sets per detector
    M = R.groupby("detector")[["frame", "video"]].mean()
    lines += ["## Mean over all 30 sets per detector\n",
              f"Spearman of the detector means, frame vs video: {spearmanr(M.frame, M.video).statistic:.3f}; Kendall "
              f"{kendalltau(M.frame, M.video).statistic:.3f}.\n",
              (M.assign(diff_points=100 * (M.video - M.frame)).sort_values("video", ascending=False).round(3)).to_markdown(), ""]
    open(f"{OUT}/frame_vs_video.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
