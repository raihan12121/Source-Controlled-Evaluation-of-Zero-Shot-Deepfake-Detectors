"""Phase 4 / E4 (paper/AUDIT_draft_v4.md, Section E): do detectors use what lies OUTSIDE the face?

Every detector is scored on the paper's stored 224 crops in three views (src/saneclip/data/dataset.py, SANECLIP_EVAL_VIEW):
  full          the crop as in the paper (existing predictions, same frames)
  border_const  the band outside the face detector box (outer 11.5% of the 1.3x-margin crop) set to the CLIP mean colour
  center        the face-box square (central 77%) resized back to 224: no context outside the box, magnified 1.3x
  (For the pre-cropped sets - DFDCP, WildDeepfake, DF40 - the crop came with the dataset and the box is only nominal.)
Same frames for every view: a pool of the 30 test sets with <= 4 frames per video (video sets) or <= 500 images per class (image
sets), seed 0. Harness unchanged otherwise (224 crop, each wrapper's own resize).

Steps (scripts/94_e4_run.sh runs them in order):
  python scripts/93_view_eval.py --step pool                 -> outputs/phase4/e4/manifests/eval_e4pool.csv
  SANECLIP_EVAL_VIEW=<view> python scripts/93_view_eval.py --step own    (paper's models: one checkpoint per variant, seed 0)
  SANECLIP_EVAL_VIEW=<view> python scripts/93_view_eval.py --step univfd (frozen CLIP L14 features + the scripts/71 probes)
  external detectors: their wrappers with SANECLIP_MANIFEST_DIR / SANECLIP_EVAL_OUT (scripts/94)
  python scripts/93_view_eval.py --step compare              -> outputs/tables/phase4/e4_views.{md,csv}
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(HERE, ".."))
sys.path.insert(0, "src")

E4 = "outputs/phase4/e4"
POOL = f"{E4}/pool.csv"                       # set, path, ... (a shared real crop appears once per set)
MAN = f"{E4}/manifests/eval_e4pool.csv"       # unique paths, scored once
OUT = "outputs/tables/phase4"
DF40 = ("CollabDiff DiT MidJourney StyleGANXL deepfacelab heygen pixart sadtalker sd2.1 simswap styleclip whichfaceisreal SiT StyleGAN3 "
        "e4e blendface facedancer fsgan inswap uniface fomm lia tpsm wav2lip").split()
SETS = ["celebdf", "dfdcp", "dfdc", "dfd", "wild", "deepspeak"] + [f"df40_{m}" for m in DF40]
E0 = "outputs/E0"
OWN = {"L14 A1": f"{E0}/L14_paired_90ep_seed0", "L14 A2 recon": f"{E0}/L14_recon_90ep_seed0", "B16 A1 (90ep)": f"{E0}/B16_paired_90ep_seed0",
       "B16 A1 (12ep)": "outputs/E3_pilot/A1/seed0", "B16 A2 (12ep)": "outputs/E3_pilot/A2/seed0", "B16 A2f (12ep)": "outputs/E3_pilot/A2F/seed0"}
EXT = {"Effort": "effort_ffpp", "Forensics Adapter": "forada_ffpp", "SBI": "sbi_ffc23", "Xception (DFB-ckpt)": "xception_ffpp",
       **{f"DFB {d}": f"dfb_{d}" for d in "ucf srm spsl f3net core recce effnb4 capsule ffd cnnaug meso4 meso4incep".split()}}
UNIVFD = {"UnivFD linear": "linear", "UnivFD kNN": "knn"}
VIEWS = ["border_const", "center"]


def pool():
    parts = []
    for s in SETS:
        d = pd.read_csv(f"data/manifests/eval_{s}.csv", dtype={"video_id": str, "source_video_id": str})
        per_vid = d.groupby("video_id").size()
        if per_vid.max() > 1:      # video set: <= 4 evenly spaced frames per video
            d = d.sort_values(["video_id", "frame_idx"])
            d = d.groupby("video_id", group_keys=False).apply(lambda g: g.iloc[np.unique(np.linspace(0, len(g) - 1, min(4, len(g))).round().astype(int))])
        else:                       # image set: <= 500 per class
            d = pd.concat([g.sample(min(len(g), 500), random_state=0) for _, g in d.groupby("label")])
        parts.append(d.assign(set=s))
    P = pd.concat(parts).reset_index(drop=True)
    os.makedirs(os.path.dirname(MAN), exist_ok=True)
    P.to_csv(POOL, index=False)
    P.drop_duplicates("path").drop(columns="set").to_csv(MAN, index=False)
    print(P.groupby("set").agg(frames=("path", "size"), videos=("video_id", "nunique")).to_string(), "\ntotal", len(P), "unique", P.path.nunique())


def own(root, man=MAN):
    from saneclip.engine import load_trainable, predict
    from saneclip.data.dataset import FaceDataset
    from saneclip.models import build_model
    dev = torch.device("cuda")
    df = pd.read_csv(man, dtype={"video_id": str})
    for name, d in OWN.items():
        out = f"{root}/{os.path.basename(d) if 'E0' in d else 'E3_' + d.split('/')[-2] + '_' + d.split('/')[-1]}"
        if os.path.exists(f"{out}/preds_{os.path.basename(man)[5:-4]}.csv"):
            print("skip", name); continue
        ck = torch.load(f"{d}/best.pt", map_location=dev, weights_only=False)
        m = build_model(ck["cfg"]); load_trainable(m, ck["state"])
        if m.eraser is not None:
            m.eraser.fitted = bool(ck.get("eraser_fitted", False))
        m.to(dev).eval()
        s = predict(m, FaceDataset(df, train=False, size=ck["cfg"]["data"]["size"]), dev, 64, 2)
        os.makedirs(out, exist_ok=True)
        df.assign(score=s)[["path", "video_id", "label", "score"]].to_csv(f"{out}/preds_{os.path.basename(man)[5:-4]}.csv", index=False)
        print(name, "done", flush=True)
        del m; torch.cuda.empty_cache()


def univfd(root, man=MAN):
    """Features of the viewed crops + the UnivFD probes fitted exactly as scripts/71 (cached FF++ train/val features)."""
    import importlib.util
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from saneclip.metrics import video_aggregate
    from saneclip.models import load_clip_visual
    spec = importlib.util.spec_from_file_location("ub", os.path.join(HERE, "10_univfd_baseline.py"))
    ub = importlib.util.module_from_spec(spec); spec.loader.exec_module(ub)
    F = "data/features/univfd_L14"
    tv = pd.read_csv("data/manifests/train_val.csv", dtype={"video_id": str, "source_video_id": str})
    tv = tv[tv.category != "recon"]
    tr_all, va = tv[tv.split == "train"], tv[tv.split == "val"]
    tr = pd.concat([g.sample(min(len(g), 20000), random_state=0) for _, g in tr_all.groupby("label")]).sort_index()
    va = va.sample(min(len(va), 12000), random_state=0).sort_index()
    Xtr, Xva = np.load(f"{F}/train_n40000.npy").astype(np.float32), np.load(f"{F}/val_12000.npy").astype(np.float32)
    ytr, yva = tr.label.to_numpy(), va.label.to_numpy()
    best_c, best = None, -1
    for c in (0.1, 1.0, 10.0, 100.0, 1000.0):
        sv = LogisticRegression(C=c, max_iter=2000).fit(Xtr, ytr).decision_function(Xva)
        _, vy, vs = video_aggregate(va.video_id.to_numpy(), yva, sv)
        a = roc_auc_score(vy, vs)
        if a > best:
            best_c, best = c, a
    clf = LogisticRegression(C=best_c, max_iter=2000).fit(Xtr, ytr)
    dev = torch.device("cuda")
    visual, _ = load_clip_visual("ViT-L-14", "openai")
    visual = visual.to(dev).eval()
    df = pd.read_csv(man, dtype={"video_id": str})
    X = ub.extract(visual, df, dev).astype(np.float32)
    bank = torch.from_numpy(Xtr); by = torch.from_numpy(ytr.astype(np.float32))
    kn = np.concatenate([by[(torch.from_numpy(X[i:i + 2048]) @ bank.T).topk(5, dim=1).indices].mean(1).numpy() for i in range(0, len(X), 2048)])
    for v, s in (("linear", 1 / (1 + np.exp(-clf.decision_function(X)))), ("knn", kn)):
        out = f"{root}/univfd_{v}"
        os.makedirs(out, exist_ok=True)
        df.assign(score=s)[["path", "video_id", "label", "score"]].to_csv(f"{out}/preds_{os.path.basename(man)[5:-4]}.csv", index=False)
    print("univfd done (C =", best_c, ")")


def full_preds(det_dir, sets, paths):
    rows = []
    for s in sets:
        f = f"{det_dir}/eval/preds_{s}.csv"
        p = pd.read_csv(f, dtype={"video_id": str}).drop_duplicates("path")
        rows.append(p[p.path.isin(paths)].assign(set=s))
    return pd.concat(rows)


def vauc(df):
    from sklearn.metrics import roc_auc_score
    v = df.groupby("video_id").agg(y=("label", "first"), s=("score", "mean"))
    return roc_auc_score(v.y, v.s) if v.y.nunique() == 2 else np.nan


def compare():
    P = pd.read_csv(POOL, dtype={"video_id": str, "source_video_id": str})
    paths = set(P.path)
    leak = pd.read_csv("outputs/tables/phase1/leak_probes_v2.csv").set_index("set")
    dets = {**{k: (v, f"{os.path.basename(v) if 'E0' in v else 'E3_' + v.split('/')[-2] + '_' + v.split('/')[-1]}") for k, v in OWN.items()},
            **{k: (f"{E0}/univfd_L14/{v}", f"univfd_{v}") for k, v in UNIVFD.items()},
            **{k: (f"{E0}/{v}", v) for k, v in EXT.items()}}
    rows = []
    for name, (full_dir, tag) in dets.items():
        Fu = full_preds(full_dir, SETS, paths)
        V = {"full": Fu}
        for view in VIEWS:
            f = f"{E4}/{view}/{tag}/preds_e4pool.csv"
            if not os.path.exists(f):
                continue
            d = pd.read_csv(f, dtype={"video_id": str}).drop_duplicates("path")
            # same frames and same video grouping as the full-crop baseline (the eval preds' own video_id; source_video_id
            # of a fake names its source real video, so it must not be used for grouping)
            V[view] = Fu[["set", "path", "video_id", "label"]].merge(d[["path", "score"]], on="path")
        for s in SETS:
            r = {"detector": name, "set": s, "leak_all": leak.loc[s, "all"], "leak_border": leak.loc[s, "border"]}
            for k, d in V.items():
                r[k] = vauc(d[d.set == s])
            rows.append(r)
    R = pd.DataFrame(rows)
    for view in VIEWS:
        if view in R:
            R[f"d_{view}"] = 100 * (R[view] - R.full)
    os.makedirs(OUT, exist_ok=True)
    R.to_csv(f"{OUT}/e4_views.csv", index=False)
    clean = R.leak_all < 0.7
    L = ["# Phase 4 / E4: detectors on border-masked and face-only crops (scripts/93_view_eval.py)\n",
         "Video AUROC on the E4 frame pool (<= 500 frames per class per set, drawn at random; the planned <= 4 frames per video was not applied because the eval manifests leave video_id empty for video sets, so video sets are scored per source video from the frames drawn). d_* = view - full, AUROC points.\n",
         "## Mean change per detector (30 sets; clean = leak v2 (all) < 0.70)\n",
         "| detector | full | border_const: mean d (clean / leaky) | center: mean d (clean / leaky) | corr(d_border, border-probe AUROC) |",
         "|---|---|---|---|---|"]
    for det, g in R.groupby("detector", sort=False):
        c = g.leak_all < 0.7
        cells = []
        for view in VIEWS:
            col = f"d_{view}"
            cells.append(f"{g[col].mean():+.1f} ({g[col][c].mean():+.1f} / {g[col][~c].mean():+.1f})" if col in g else "n/a")
        cr = g["d_border_const"].corr(g.leak_border) if "d_border_const" in g else np.nan
        L.append(f"| {det} | {g.full.mean():.3f} | {cells[0]} | {cells[1]} | {cr:+.2f} |")
    if "d_border_const" in R:
        L += ["", "## Per set, mean over detectors\n", "| set | leak all | leak border | full | d border_const | d center |", "|---|---|---|---|---|---|"]
        for s, g in R.groupby("set"):
            L.append(f"| {s} | {g.leak_all.iloc[0]:.3f} | {g.leak_border.iloc[0]:.3f} | {g.full.mean():.3f} | {g.d_border_const.mean():+.1f} | "
                     f"{g.d_center.mean() if 'd_center' in g else np.nan:+.1f} |")
    open(f"{OUT}/e4_views.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["pool", "own", "univfd", "compare"])
    a = ap.parse_args()
    view = os.environ.get("SANECLIP_EVAL_VIEW", "")
    if a.step in ("own", "univfd") and view not in VIEWS:
        sys.exit("set SANECLIP_EVAL_VIEW to one of " + ", ".join(VIEWS))
    {"pool": pool, "compare": compare}.get(a.step, lambda: None)() if a.step in ("pool", "compare") else (own if a.step == "own" else univfd)(f"{E4}/{view}")
