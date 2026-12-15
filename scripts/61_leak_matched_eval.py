"""Leak-controlled evaluation by propensity matching (the "proper fix" at evaluation time).

For every test set:
 1. sample crops (<= 300 videos per class, <= 8 frames per video; image sets: <= 2,500 crops per class) and compute the 46 low-level
    features of scripts/47_leak_probes.py;
 2. estimate, out of fold (5-fold, grouped by video), P(fake | colour, sharpness, frequency, compression features) with gradient boosting;
 3. match every fake crop to the nearest unused real crop on the logit of that propensity score (greedy, caliper = 0.2 x std of the logit);
 4. check the leak AFTER matching with a probe on features that were NOT used for matching (the border-only group, which the
    matching never saw) and with the all-feature probe;
 5. re-score every detector on the matched crops from its saved per-image predictions (frame-level AUROC) and compare with the
    same detector on the unmatched sample.
Sets that cannot be matched (propensity ~0 or ~1, no overlap) keep few or no pairs: that is reported, not hidden.

  python scripts/61_leak_matched_eval.py [--sets celebdf ...]      Output: outputs/tables/matched_eval_*.csv, outputs/matched_eval/<set>.csv
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

spec = importlib.util.spec_from_file_location("lp", os.path.join(os.path.dirname(os.path.abspath(__file__)), "47_leak_probes.py"))
lp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lp)

DF40 = ["CollabDiff", "DiT", "MidJourney", "StyleGANXL", "deepfacelab", "heygen", "pixart", "sadtalker", "sd2.1", "simswap", "styleclip",
        "whichfaceisreal", "SiT", "StyleGAN3", "e4e", "blendface", "facedancer", "fsgan", "inswap", "uniface", "fomm", "lia", "tpsm", "wav2lip"]
SETS = ["celebdf", "dfdcp", "dfdc", "dfd", "wild", "deepspeak"] + [f"df40_{m}" for m in DF40]
E0 = "outputs/E0"
DFB = ["ucf", "srm", "spsl", "f3net", "core", "recce", "effnb4", "capsule", "ffd", "cnnaug", "meso4", "meso4incep"]
DET = {"L14 A1": [f"{E0}/L14_paired_90ep_seed0", f"{E0}/L14_A1_90ep_seed1", f"{E0}/L14_A1_90ep_seed2"],
       "L14 A2 recon": [f"{E0}/L14_recon_90ep_seed0", f"{E0}/L14_A2_90ep_seed1", f"{E0}/L14_A2_90ep_seed2"],
       "B16 A1 (90ep)": [f"{E0}/B16_paired_90ep_seed0"],
       "B16 A1 (12ep)": [f"outputs/E3_pilot/A1/seed{i}" for i in range(3)], "B16 A2 (12ep)": [f"outputs/E3_pilot/A2/seed{i}" for i in range(3)],
       "B16 A2f (12ep)": [f"outputs/E3_pilot/A2F/seed{i}" for i in range(3)],
       "Effort": [f"{E0}/effort_ffpp"], "Forensics Adapter": [f"{E0}/forada_ffpp"], "SBI": [f"{E0}/sbi_ffc23"], "Xception (DFB-ckpt)": [f"{E0}/xception_ffpp"],
       **{f"DFB {d}": [f"{E0}/dfb_{d}"] for d in DFB}}
MATCH_COLS = slice(0, 38)          # colour, sharpness, frequency, compression
BORDER = slice(38, 46)             # held out from matching: independent leak check
rng = np.random.default_rng(0)
os.makedirs("outputs/matched_eval", exist_ok=True)
os.makedirs("outputs/cache", exist_ok=True)


def sample_crops(s):
    ref = pd.read_csv(f"{DET['L14 A1'][0]}/eval/preds_{s}.csv", dtype={"video_id": str})
    parts = []
    for lab in (0, 1):
        g = ref[ref.label == lab]
        vids = g.video_id.unique()
        if len(vids) > 300 and g.groupby("video_id").size().max() > 1:
            keep = rng.permutation(vids)[:300]
            sub = g[g.video_id.isin(keep)].sort_values("path")
            chunks = []
            for _, x in sub.groupby("video_id"):
                chunks.append(x.iloc[np.unique(np.linspace(0, len(x) - 1, min(8, len(x))).round().astype(int))])
            sub = pd.concat(chunks)
        else:
            sub = g.iloc[rng.permutation(len(g))[:2500]]
        parts.append(sub)
    return pd.concat(parts).reset_index(drop=True)[["path", "video_id", "label"]]


def features(df, s):
    f = f"outputs/cache/feats_{s}.npz"
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        if list(z["paths"]) == list(df.path):
            return z["X"]
    with ThreadPoolExecutor(6) as ex:
        X = np.stack(list(ex.map(lp.feats, df.path, chunksize=32)))
    np.savez_compressed(f, paths=df.path.to_numpy(), X=X)
    return X


def propensity(X, y, g):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        p[te] = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return np.clip(p, 1e-4, 1 - 1e-4)


def match(logit, y):
    cal = 0.2 * logit.std()
    fk, rl = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    order = np.argsort(logit[rl]); rs = logit[rl][order]; used = np.zeros(len(rl), bool)
    pairs = []
    for i in rng.permutation(fk):
        j = np.searchsorted(rs, logit[i])
        best, bd = None, cal
        for k in range(max(0, j - 40), min(len(rs), j + 40)):          # nearest unused real within the caliper
            if not used[k] and abs(rs[k] - logit[i]) <= bd:
                best, bd = k, abs(rs[k] - logit[i])
        if best is not None:
            used[best] = True
            pairs.append((rl[order[best]], i))
    return pairs


def probe(X, y, g, cols):
    return lp.cv_auroc(X[:, cols], y, g) if len(np.unique(y)) == 2 and len(np.unique(g)) >= 5 else float("nan")


def auroc(d, mask, s, df):
    out = {}
    for name, dirs in DET.items():
        vals = []
        for d_ in dirs:
            p = pd.read_csv(f"{d_}/eval/preds_{s}.csv", dtype={"video_id": str}).drop_duplicates("path").set_index("path").score
            sc = p.reindex(df.path[mask]).to_numpy()
            y = df.label[mask].to_numpy()
            vals.append(roc_auc_score(y, sc) if len(np.unique(y)) == 2 and not np.isnan(sc).any() else np.nan)
        out[name] = float(np.nanmean(vals))
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--sets", nargs="*", default=SETS)
a = ap.parse_args()
rows, aur = [], []
for s in a.sets:
    df = sample_crops(s)
    X = features(df, s)
    y, g = df.label.to_numpy().astype(int), df.video_id.to_numpy()
    p = propensity(X[:, MATCH_COLS], y, g)
    logit = np.log(p / (1 - p))
    pairs = match(logit, y)
    idx = np.array([i for pr in pairs for i in pr]) if pairs else np.array([], int)
    mm = np.zeros(len(df), bool)
    mm[idx] = True
    n_pairs = len(pairs)
    pre_all, pre_border = probe(X, y, g, slice(0, 46)), probe(X, y, g, BORDER)
    if n_pairs >= 150:
        Xm, ym, gm = X[mm], y[mm], g[mm]
        post_all, post_border, post_match = probe(Xm, ym, gm, slice(0, 46)), probe(Xm, ym, gm, BORDER), probe(Xm, ym, gm, MATCH_COLS)
    else:
        post_all = post_border = post_match = float("nan")
    df.assign(matched=mm).to_csv(f"outputs/matched_eval/{s}.csv", index=False)
    rows.append(dict(set=s, crops=len(df), pairs=n_pairs, kept_share=round(2 * n_pairs / len(df), 3), leak_all_before=round(pre_all, 3),
                     leak_border_before=round(pre_border, 3), leak_all_after=round(post_all, 3), leak_border_after=round(post_border, 3),
                     leak_matchcols_after=round(post_match, 3)))
    print(rows[-1], flush=True)
    if n_pairs >= 150:
        full, mat = auroc(None, np.ones(len(df), bool), s, df), auroc(None, mm, s, df)
        for d in DET:
            aur.append(dict(set=s, detector=d, auroc_sample=full[d], auroc_matched=mat[d], pairs=n_pairs))
pd.DataFrame(rows).to_csv("outputs/tables/matched_eval_leak.csv", index=False)
if aur:
    pd.DataFrame(aur).to_csv("outputs/tables/matched_eval_auroc.csv", index=False)
print("done")
