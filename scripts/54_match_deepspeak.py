"""Goal 2: a source-matched DeepSpeak reference set, per generator.

For each of the six generators g we build two balanced evaluation sets (800 fake crops of g vs 800 real crops):
  dsraw_<g> : fakes of g + reals from the 640x480 recordings only (the 1280x720 recordings are a different camera/source
              population and are dropped), crops exactly as extracted
  dsm_<g>   : the same crops, both classes resampled to the common effective resolution side = min(median effective
              resolution of the reals, of g) (effective resolution = min(224, 1.3 x face size in the source frame)),
              then JPEG q75, then back to 224 px with the same call
Sampling is by crop with a fixed seed; frames of one video stay in one video_id (the group used by the probes).

  python scripts/54_match_deepspeak.py
Output: data/processed/deepspeak_m/..., data/manifests/eval_dsraw_<g>.csv, eval_dsm_<g>.csv, outputs/deepspeak_sets.txt
"""
import os

import cv2
import numpy as np
import pandas as pd

D = pd.read_csv("data/manifests/eval_deepspeak.csv", dtype={"video_id": str, "source_video_id": str})
D["eff"] = np.minimum(224.0, 1.3 * D.face_px)
real = D[(D.label == 0) & (D.orig_w == 640) & (D.orig_h == 480)]
rng = np.random.default_rng(0)
names = []


def sample(df, n):
    return df.iloc[rng.permutation(len(df))[:n]] if len(df) > n else df


def resample(img, side, jpeg):
    if side < 224:
        img = cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA)
    if jpeg:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1], cv2.IMREAD_COLOR)
    return cv2.resize(img, (224, 224), interpolation=cv2.INTER_CUBIC)


for g in sorted(D[D.label == 1].method.unique()):
    fk = D[D.method == g]
    n = min(800, len(fk))
    pair = pd.concat([sample(fk, n), sample(real, n)]).reset_index(drop=True)
    side = int(min(real.eff.median(), fk.eff.median()))
    raw = pair.assign(dataset=f"dsraw_{g}")
    raw.to_csv(f"data/manifests/eval_dsraw_{g}.csv", index=False)
    new_paths = []
    for p, lab, vid in zip(pair.path, pair.label, pair.video_id):
        out = f"data/processed/deepspeak_m/{g}/{'fake' if lab == 1 else 'real'}/{os.path.basename(p)}"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        cv2.imencode(".png", resample(cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR), side, True))[1].tofile(out)
        new_paths.append(out)
    pair.assign(path=new_paths, dataset=f"dsm_{g}").to_csv(f"data/manifests/eval_dsm_{g}.csv", index=False)
    names += [f"dsraw_{g}", f"dsm_{g}"]
    print(f"{g:13s} {n} fake + {n} real crops; common side {side}", flush=True)
open("outputs/deepspeak_sets.txt", "w").write(" ".join(names))
print("sets:", len(names))
