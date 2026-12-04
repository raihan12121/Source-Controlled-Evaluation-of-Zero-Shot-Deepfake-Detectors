"""Phase 3.5 follow-up: is "no leak after matching" (Section 5.7) a property of the matched data or of the probe?

Script 61 matches on an out-of-fold gradient-boosting propensity score and then checks the matched sample with the same kind of
model (HistGradientBoosting, GroupKFold by video). Script 84 found that many features stay unbalanced after matching
(|SMD| up to 0.4 on Celeb-DF). Here every matched sample of the paper (>= 150 pairs) is re-probed with
  HGB      the paper's probe (as in scripts/47 cv_auroc), and
  logreg   standardised logistic regression (a different model family, not used for matching),
on the 38 matching features, the 8 held-out border features and all 46, GroupKFold(5) by video, pooled out-of-fold AUROC and the
mean per-fold AUROC; plus a label-permutation null for logreg on all 46 (labels shuffled at the video level, 100 times).

  python scripts/87_matching_probe_check.py   -> outputs/tables/phase3/matching_probe_check.{csv,md}
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.chdir(ROOT)
OUT = "outputs/tables/phase3"
GROUPS = {"match38": list(range(38)), "border8": list(range(38, 46)), "all46": list(range(46))}
NPERM = 100


def cv(model, X, y, g):
    p = np.zeros(len(y)); f = []
    for tr, te in GroupKFold(5).split(X, y, g):
        p[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        if len(np.unique(y[te])) == 2:
            f.append(roc_auc_score(y[te], p[te]))
    return roc_auc_score(y, p), float(np.mean(f))


MODELS = {"HGB": lambda: HistGradientBoostingClassifier(max_iter=150, random_state=0),
          "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))}


def main():
    rows = []
    for f in sorted(os.listdir("outputs/matched_eval")):
        s = f[:-4]
        df = pd.read_csv(f"outputs/matched_eval/{f}", dtype={"video_id": str})
        m = df.matched.to_numpy().astype(bool)
        if m.sum() < 300:
            continue
        X = np.load(f"outputs/cache/feats_{s}.npz", allow_pickle=True)["X"][m]
        y, g = df.label.to_numpy()[m].astype(int), df.video_id.to_numpy()[m]
        r = dict(set=s, pairs=int(m.sum() // 2))
        for mn, mod in MODELS.items():
            for gn, cols in GROUPS.items():
                a, fm = cv(mod, X[:, cols], y, g)
                r[f"{mn}_{gn}"] = round(a, 3); r[f"{mn}_{gn}_foldmean"] = round(fm, 3)
        # permutation null for logreg/all46: permute labels between videos (keeps the video structure)
        rng = np.random.default_rng(0)
        vids = pd.Series(y, index=g).groupby(level=0).first()
        null = []
        for _ in range(NPERM):
            lab = dict(zip(vids.index, rng.permutation(vids.to_numpy())))
            yp = np.array([lab[v] for v in g])
            if len(np.unique(yp)) == 2:
                null.append(cv(MODELS["logreg"], X, yp, g)[0])
        null = np.array(null)
        r["logreg_all46_null_p95"] = round(float(np.percentile(null, 95)), 3)
        r["logreg_all46_perm_p"] = round(float((1 + (null >= r["logreg_all46"]).sum()) / (1 + len(null))), 3)
        rows.append(r)
        print(r, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(f"{OUT}/matching_probe_check.csv", index=False)
    show = ["set", "pairs", "HGB_all46", "logreg_all46", "logreg_all46_null_p95", "logreg_all46_perm_p", "HGB_match38", "logreg_match38",
            "HGB_border8", "logreg_border8"]
    open(f"{OUT}/matching_probe_check.md", "w", encoding="utf-8").write(
        "# Post-matching probes: paper's HGB vs logistic regression (scripts/87)\n\n" + R[show].to_markdown(index=False) + "\n")
    print(R[show].to_string(index=False))


if __name__ == "__main__":
    main()
