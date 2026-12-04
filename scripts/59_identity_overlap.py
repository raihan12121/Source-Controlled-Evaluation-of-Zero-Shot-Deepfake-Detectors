"""Classic leakage audit: do the TEST sets contain people (or images) that the detector saw in FF++ training?

For a random sample of REAL crops of every test set (one crop per video, up to --n videos) we compute the ArcFace embedding (same
model and preprocessing as scripts/05_identity.py) and the highest cosine similarity to any FF++ TRAIN face (real, fake and
reconstruction crops: every identity the model could have seen). Cosine >= 0.45 is a strong same-person match, >= 0.35 a likely one,
< 0.25 different people (buffalo_l / ArcFace convention). Baselines: FF++ VALIDATION and TEST reals (the official split is meant to
contain no training identities) and FF++ train reals matched against train crops from OTHER videos (what a re-seen identity looks like).

  python scripts/59_identity_overlap.py [--n 150]
Output: outputs/tables/identity_overlap.csv, identity_overlap.md
"""
import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from insightface.app import FaceAnalysis

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=150)
a = ap.parse_args()
rng = np.random.default_rng(0)
z = np.load("data/identity_arcface512.npz", allow_pickle=True)
ok = z["ok"]
T = torch.from_numpy(z["emb"][ok].astype(np.float32)).cuda()
T = torch.nn.functional.normalize(T, dim=1)
tm = pd.read_csv("data/manifests/train_val.csv", dtype=str)
tpath = z["paths"][ok]
tsrc = tm.set_index("path").source_video_id.reindex(tpath).to_numpy()
app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"], providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(320, 320))


def embed(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    img = cv2.copyMakeBorder(img, 48, 48, 48, 48, cv2.BORDER_REPLICATE)
    f = app.get(img)
    if not f:
        return None
    f = max(f, key=lambda q: (q.bbox[2] - q.bbox[0]) * (q.bbox[3] - q.bbox[1]))
    return f.normed_embedding


def sample_real(df, n):
    r = df[df.label == "0"]
    vids = r.video_id.unique()
    pick = rng.permutation(vids)[:n]
    return [r[r.video_id == v].path.iloc[len(r[r.video_id == v]) // 2] for v in pick], [r[r.video_id == v].source_video_id.iloc[0] for v in pick]


rows = []
sets = {"ffpp_val (baseline)": None, "ffpp_test (baseline)": "ffpp_test", "celebdf": "celebdf", "dfdcp": "dfdcp", "dfdc": "dfdc", "dfd": "dfd",
        "wild": "wild", "deepspeak": "deepspeak", "df40 shared Celeb-DF reals": "df40_simswap", "df40 CollabDiff reals": "df40_CollabDiff",
        "df40 deepfacelab reals": "df40_deepfacelab", "df40 heygen reals": "df40_heygen", "df40 MidJourney reals": "df40_MidJourney"}
for name, key in sets.items():
    if key is None:
        v = tm[(tm.split == "val") & (tm.label == "0")]
        paths, srcs = sample_real(v, a.n)
        exclude_same = False
    elif key == "ffpp_train_other":
        continue
    else:
        d = pd.read_csv(f"data/manifests/eval_{key}.csv", dtype=str)
        paths, srcs = sample_real(d, a.n)
    sims = []
    for p in paths:
        e = embed(p)
        if e is None:
            continue
        s = (T @ torch.from_numpy(e).cuda()).max().item()
        sims.append(s)
    sims = np.array(sims)
    rows.append(dict(set=name, n=len(sims), max_cos_median=round(float(np.median(sims)), 3), p90=round(float(np.percentile(sims, 90)), 3),
                     share_ge_045=round(float((sims >= 0.45).mean()), 3), share_ge_035=round(float((sims >= 0.35).mean()), 3)))
    print(rows[-1], flush=True)
# reference: train reals vs train crops from OTHER source videos (an identity seen again in another clip)
tr = tm[(tm.split == "train") & (tm.label == "0") & (tm.category == "real")]
vids = rng.permutation(tr.video_id.unique())[:a.n]
sims = []
for v in vids:
    g = tr[tr.video_id == v]
    p = g.path.iloc[len(g) // 2]
    e = embed(p)
    if e is None:
        continue
    sc = (T @ torch.from_numpy(e).cuda()).cpu().numpy()
    sc[tsrc == g.source_video_id.iloc[0]] = -1            # exclude the same source video (its own frames and its fakes)
    sims.append(sc.max())
sims = np.array(sims)
rows.append(dict(set="FF++ train real vs other train videos (reference)", n=len(sims), max_cos_median=round(float(np.median(sims)), 3),
                 p90=round(float(np.percentile(sims, 90)), 3), share_ge_045=round(float((sims >= 0.45).mean()), 3),
                 share_ge_035=round(float((sims >= 0.35).mean()), 3)))
R = pd.DataFrame(rows)
os.makedirs("outputs/tables", exist_ok=True)
R.to_csv("outputs/tables/identity_overlap.csv", index=False)
open("outputs/tables/identity_overlap.md", "w", encoding="utf-8").write(R.to_markdown(index=False) if hasattr(R, "to_markdown") else R.to_string(index=False))
print(R.to_string(index=False))
