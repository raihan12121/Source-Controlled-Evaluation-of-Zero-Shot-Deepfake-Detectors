"""Phase 1.2 (paper/AUDIT_draft_v4.md): source-only probes with uncertainty, grouped by true source.

Differences from scripts/47_leak_probes.py (whose output is kept unchanged):
  * folds are grouped by `cv_group` from src/saneclip/provenance.py (Celeb-DF identity where readable, else source video), so
    frames of one Celeb-DF video or person never sit in both training and test folds (in 47 the shared Celeb-DF reals of the
    synthesis/editing sets were one group per frame);
  * stratified group folds, repeated R times with different random fold assignments: report the mean pooled out-of-fold AUROC,
    its SD over repeats (split noise), the mean per-fold AUROC (immune to between-fold calibration shifts), and a 95% interval
    from a bootstrap over CV groups of the repeat-averaged out-of-fold scores (sampling noise);
  * a permutation null for the all-feature probe (labels permuted over evaluation units, same grouped CV): 95th percentile and
    the permutation p-value;
  * two extra columns without the on-disk file size (feature 37), which a detector never sees: `compression_px`, `all_px`.
Same 46 features and classifier as 47 (feature code imported from it). Features are cached in outputs/cache_v2/.

  python scripts/72_leak_probes_v2.py [--sets ...] [--n 2000] [--repeats 5] [--perms 50] [--boot 500]
Output: outputs/tables/phase1/leak_probes_v2.csv
"""
import argparse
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
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from saneclip.provenance import load  # noqa: E402

spec = importlib.util.spec_from_file_location("lp", os.path.join(HERE, "47_leak_probes.py"))
lp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lp)

DF40 = ("CollabDiff DiT MidJourney StyleGANXL deepfacelab heygen pixart sadtalker sd2.1 simswap styleclip whichfaceisreal SiT StyleGAN3 "
        "e4e blendface facedancer fsgan inswap uniface fomm lia tpsm wav2lip").split()
SETS = ["ffpp_test", "ffpp_faceshifter", "celebdf", "dfdcp", "dfdc", "dfd", "wild", "deepspeak"] + [f"df40_{m}" for m in DF40]
GROUPS = dict(lp.GROUPS)
ALL = list(range(46))
NOSIZE = [i for i in ALL if i != 37]
COLS = {**{g: list(range(46))[sl] for g, sl in GROUPS.items()}, "all": ALL, "compression_px": [35, 36], "all_px": NOSIZE}
OUT = "outputs/tables/phase1/leak_probes_v2.csv"


def sample(d, n, seed=0):
    return pd.concat([g.sample(min(len(g), n), random_state=seed) for _, g in d.groupby("label")]).reset_index(drop=True)


def features(s, d, workers):
    os.makedirs("outputs/cache_v2", exist_ok=True)
    f = f"outputs/cache_v2/feats_{s}.npz"
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        if list(z["paths"]) == list(d.path):
            return z["X"]
    with ThreadPoolExecutor(workers) as ex:
        X = np.stack(list(ex.map(lp.feats, d.path, chunksize=32)))
    np.savez(f, paths=d.path.to_numpy(), X=X)
    return X


def oof(X, y, g, seed):
    p, folds = np.zeros(len(y)), np.zeros(len(y), int)
    for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g)):
        p[te] = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        folds[te] = k
    return p, folds


def fold_auc(y, p, folds):
    v = [roc_auc_score(y[folds == k], p[folds == k]) for k in np.unique(folds) if len(np.unique(y[folds == k])) == 2]
    return float(np.mean(v))


def group_boot_ci(y, p, g, B, rng):
    ug, inv = np.unique(g, return_inverse=True)
    rows = [np.flatnonzero(inv == i) for i in range(len(ug))]
    out = []
    for _ in range(B):
        idx = np.concatenate([rows[i] for i in rng.integers(0, len(ug), len(ug))])
        if len(np.unique(y[idx])) == 2:
            out.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=SETS)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--perms", type=int, default=50)
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    old = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
    rng = np.random.default_rng(0)
    for s in a.sets:
        d = sample(load(s), a.n)
        X = features(s, d, a.workers)
        y, g = d.label.to_numpy().astype(int), d.cv_group.to_numpy()
        r = {"set": s, "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()), "cv_groups": len(np.unique(g)),
             "provenance_known": round(float(d.provenance_known.mean()), 3)}
        for name, cols in COLS.items():
            ps, pooled, perfold = [], [], []
            for rep in range(a.repeats):
                p, folds = oof(X[:, cols], y, g, rep)
                ps.append(p); pooled.append(roc_auc_score(y, p)); perfold.append(fold_auc(y, p, folds))
            pm = np.mean(ps, 0)
            lo, hi = group_boot_ci(y, pm, g, a.boot, rng)
            r.update({f"{name}": round(float(np.mean(pooled)), 4), f"{name}_sd": round(float(np.std(pooled)), 4),
                      f"{name}_perfold": round(float(np.mean(perfold)), 4), f"{name}_lo": round(lo, 4), f"{name}_hi": round(hi, 4)})
        # permutation null for the all-feature probe: permute labels over evaluation units (one label per unit)
        units = d.eval_unit.to_numpy()
        uu, inv = np.unique(units, return_inverse=True)
        ulab = np.zeros(len(uu), int); ulab[inv] = y
        null = []
        for k in range(a.perms):
            yp = rng.permutation(ulab)[inv]
            if len(np.unique(yp)) < 2:
                continue
            p, _ = oof(X, yp, g, 100 + k)
            null.append(roc_auc_score(yp, p))
        r["all_null95"] = round(float(np.percentile(null, 95)), 4) if null else np.nan
        r["all_perm_p"] = round((1 + sum(v >= r["all"] for v in null)) / (1 + len(null)), 4) if null else np.nan
        print({k: r[k] for k in ("set", "cv_groups", "all", "all_sd", "all_lo", "all_hi", "all_perfold", "border", "all_px", "all_null95")}, flush=True)
        new = pd.DataFrame([r])
        old = pd.concat([old[old.set != s] if len(old) else old, new])
        old.to_csv(OUT, index=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
