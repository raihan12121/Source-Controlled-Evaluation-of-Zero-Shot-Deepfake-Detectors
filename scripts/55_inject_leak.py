"""Goal 3 (causal test): inject a leak into CLEAN sets and measure how each detector reacts.

Clean sets (source-only AUROC below 0.65): Celeb-DF, DFDCP, DFD, DFDC. Per set a fixed video-level subsample (300 real and
300 fake videos, up to 8 evenly spaced frames each) is used for every variant, so variants differ only in the intervention:
  base        : the subsample unchanged
  real_down   : only REAL crops are shrunk to 112 px and enlarged back to 224 (adds a resolution/sharpness leak)
  fake_down   : only FAKE crops are shrunk to 112 px and enlarged back
  real_jpeg   : only REAL crops are JPEG-compressed at quality 40
  fake_jpeg   : only FAKE crops are JPEG-compressed at quality 40
If a detector's AUROC moves when only one class is degraded, its score depends on resolution/compression rather than on
the manipulation. Labels, videos and frames are identical across variants.

  python scripts/55_inject_leak.py
Output: data/processed/inject/..., data/manifests/eval_inj_<set>_<variant>.csv, outputs/inject_sets.txt
"""
import os

import cv2
import numpy as np
import pandas as pd

SETS = ["celebdf", "dfdcp", "dfd", "dfdc"]
rng = np.random.default_rng(0)


def degrade(img, kind):
    if kind == "down":
        return cv2.resize(cv2.resize(img, (112, 112), interpolation=cv2.INTER_AREA), (224, 224), interpolation=cv2.INTER_CUBIC)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 40])[1], cv2.IMREAD_COLOR)


names = []
for s in SETS:
    d = pd.read_csv(f"data/manifests/eval_{s}.csv", dtype={"video_id": str, "source_video_id": str})
    keep = []
    for lab in (0, 1):
        vids = d[d.label == lab].video_id.unique()
        for v in rng.permutation(vids)[:300]:
            g = d[d.video_id == v].sort_values("frame_idx")
            keep.append(g.iloc[np.unique(np.linspace(0, len(g) - 1, min(8, len(g))).round().astype(int))])
    sub = pd.concat(keep).reset_index(drop=True)
    variants = {"base": (None, None), "real_down": (0, "down"), "fake_down": (1, "down"), "real_jpeg": (0, "jpeg"), "fake_jpeg": (1, "jpeg")}
    for vn, (cls, kind) in variants.items():
        paths = []
        for p, lab in zip(sub.path, sub.label):
            out = f"data/processed/inject/{s}/{vn}/{'fake' if lab else 'real'}/{os.path.basename(os.path.dirname(p))}__{os.path.basename(p)}"
            if not os.path.exists(out):
                os.makedirs(os.path.dirname(out), exist_ok=True)
                img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
                if cls is not None and lab == cls:
                    img = degrade(img, kind)
                cv2.imencode(".png", img)[1].tofile(out)
            paths.append(out)
        sub.assign(path=paths, dataset=f"inj_{s}_{vn}").to_csv(f"data/manifests/eval_inj_{s}_{vn}.csv", index=False)
        names.append(f"inj_{s}_{vn}")
    print(f"{s}: {len(sub)} crops, {sub.video_id.nunique()} videos", flush=True)
open("outputs/inject_sets.txt", "w").write(" ".join(names))
print("sets:", len(names))
