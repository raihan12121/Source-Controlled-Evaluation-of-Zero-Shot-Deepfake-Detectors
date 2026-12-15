"""Audit of draft v5 (paper/AUDIT_draft_v5.md, A4): intervals for the statistic that is reported.

scripts/72 and scripts/92 report the probe AUROC as the mean over 5 repeats of the pooled out-of-fold AUROC, but their 95%
interval is a group bootstrap of a different statistic: the AUROC of the repeat-AVERAGED prediction. Averaging the 5
predictions smooths them, so that AUROC is slightly higher, and some estimates fell outside their own interval
(e.g. DFDC 0.677 [0.68, 0.72]).

This script recomputes the out-of-fold predictions exactly as 72 / 92 do (same samples, folds, seeds and classifier; checked
against the stored estimate) and bootstraps the reported statistic itself: in every resample of CV groups, the AUROC of each
of the 5 repeats is computed on the resampled rows and the 5 values are averaged. Percentile interval, B = 500, seed 0.

  py -3.11 scripts/106_ci_same_statistic.py
Outputs: outputs/tables/phase8/ci_same_statistic_probe.csv   (leak_probes_v2 sets: 30 test sets, FF++, Celeb-DF++)
         outputs/tables/phase8/ci_same_statistic_control.csv (E1 real-vs-real controls)
Feature cache for the control crops: outputs/cache_v2/e1/.
"""
import importlib.util
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(HERE, ".."))
sys.path.insert(0, "src")
from saneclip.provenance import load  # noqa: E402

spec = importlib.util.spec_from_file_location("lp", os.path.join(HERE, "47_leak_probes.py"))
lp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lp)

OUT = "outputs/tables/phase8"
B, REPEATS = 500, 5
I_SETS = {"df40_pixart": None, "df40_sd2.1": None, "df40_e4e": "jpg", "df40_heygen": None, "df40_MidJourney": None,
          "df40_CollabDiff": None, "df40_styleclip": "jpg", "df40_whichfaceisreal": None}   # as scripts/92 I_SETS


def oof(X, y, g, seed):
    p = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
        p[te] = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def probe(X, y, g, rng):
    ps = [oof(X, y, g, r) for r in range(REPEATS)]
    est = float(np.mean([roc_auc_score(y, p) for p in ps]))
    old_hi = float(roc_auc_score(y, np.mean(ps, 0)))          # the statistic the old interval was centred on
    ug, inv = np.unique(g, return_inverse=True)
    rows = [np.flatnonzero(inv == i) for i in range(len(ug))]
    bs = []
    for _ in range(B):
        idx = np.concatenate([rows[i] for i in rng.integers(0, len(ug), len(ug))])
        if len(np.unique(y[idx])) == 2:
            bs.append(np.mean([roc_auc_score(y[idx], p[idx]) for p in ps]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, float(lo), float(hi), old_hi


def sample(d, n, seed=0):   # as scripts/72
    return pd.concat([g.sample(min(len(g), n), random_state=seed) for _, g in d.groupby("label")]).reset_index(drop=True)


def feats_cached(paths, tag, workers=6):
    os.makedirs("outputs/cache_v2/e1", exist_ok=True)
    f = f"outputs/cache_v2/e1/feats_{tag}.npz"
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        if list(z["paths"]) == list(paths):
            return z["X"]
    with ThreadPoolExecutor(workers) as ex:
        X = np.stack(list(ex.map(lp.feats, paths, chunksize=32)))
    np.savez(f, paths=np.array(paths, dtype=object), X=X)
    return X


def run_probe_sets():
    L2 = pd.read_csv("outputs/tables/phase1/leak_probes_v2.csv").set_index("set")
    rng = np.random.default_rng(0)
    res = []
    for s in L2.index:
        d = sample(load(s), 2000 if s != "deepspeak" else 3000)
        z = np.load(f"outputs/cache_v2/feats_{s}.npz", allow_pickle=True)
        if list(z["paths"]) != list(d.path):
            d = sample(load(s), int(L2.loc[s, ["n_real", "n_fake"]].max()))
            if list(z["paths"]) != list(d.path):
                print("SKIP (sample differs from cache):", s, flush=True)
                continue
        y, g = d.label.to_numpy().astype(int), d.cv_group.to_numpy()
        est, lo, hi, old_c = probe(z["X"], y, g, rng)
        r = dict(set=s, est=round(est, 4), stored_est=L2.loc[s, "all"], lo=round(lo, 4), hi=round(hi, 4),
                 old_lo=L2.loc[s, "all_lo"], old_hi=L2.loc[s, "all_hi"], avgpred_auc=round(old_c, 4))
        print(r, flush=True)
        res.append(r)
        pd.DataFrame(res).to_csv(f"{OUT}/ci_same_statistic_probe.csv", index=False)


def run_controls():
    E1 = pd.read_csv("outputs/tables/phase4/e1_real_control.csv").set_index("set")
    rng = np.random.default_rng(0)
    res = []
    for tag in E1.index:
        if tag.startswith("df40_"):
            base = tag.split("_q")[0]
            man = pd.read_csv(f"data/manifests/eval_{base}.csv", dtype={"video_id": str})
            reals = man[man.label == 0]
            reals = reals.sample(min(len(reals), 2000), random_state=0)
            D = pd.DataFrame(dict(orig=reals.path.to_numpy(),
                                  proc=[f"data/processed_phase4/e1/{tag}/{os.path.basename(p)}" for p in reals.path],
                                  video_id=reals.video_id.to_numpy()))
        else:
            D = pd.read_csv(f"outputs/phase4/e1/crops_{tag}.csv", dtype={"video_id": str})
        D = D.sample(min(len(D), 2000), random_state=0).reset_index(drop=True)   # as scripts/92 compare()
        X = np.vstack([feats_cached(D.orig.tolist(), f"{tag}_orig"), feats_cached(D.proc.tolist(), f"{tag}_proc")])
        y = np.r_[np.zeros(len(D)), np.ones(len(D))].astype(int)
        g = np.r_[D.video_id, D.video_id]
        est, lo, hi, old_c = probe(X, y, g, rng)
        r = dict(set=tag, est=round(est, 4), stored_est=round(E1.loc[tag, "control_all"], 4), lo=round(lo, 4), hi=round(hi, 4),
                 old_lo=round(E1.loc[tag, "control_all_lo"], 4), old_hi=round(E1.loc[tag, "control_all_hi"], 4),
                 avgpred_auc=round(old_c, 4))
        print(r, flush=True)
        res.append(r)
        pd.DataFrame(res).to_csv(f"{OUT}/ci_same_statistic_control.csv", index=False)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("probe", "both"):
        run_probe_sets()
    if which in ("control", "both"):
        run_controls()
