"""Phase 4 / E2 (paper/AUDIT_draft_v4.md, Section E): source-held-out versions of the analyses that were not yet source-held-out.

Phase 1 already made the leak probes identity-grouped (scripts/72, `cv_group`), and every set-level analysis reports leave-one-
cluster-out (LOCO) ranges and an estimate without the celebdf_pool cluster (scripts/73, 76, 77, 78). One trained component was still
split by VIDEO only: the propensity model and the before/after probes of the matched re-scoring (scripts/61; also 84 and 87). In the
DF40 image sets a "video" is a single image, and in the Celeb-DF pool one person appears in many videos, so a person can sit in
both training and test folds. This script reruns scripts/61 unchanged except that every grouped split uses `cv_group` (Celeb-DF
identity where readable, else source video; src/saneclip/provenance.py), and adds the logistic-regression probe of scripts/87.

  python scripts/98_source_heldout.py     -> outputs/tables/phase4/e2_matched_identity.{md,csv}, e2_matched_auroc.csv
Compared with the video-grouped originals: outputs/tables/matched_eval_leak.csv, matched_eval_auroc.csv, phase3/matching_probe_check.csv.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(HERE, ".."))
sys.path.insert(0, "src")
from saneclip.provenance import load  # noqa: E402

src = open(os.path.join(HERE, "61_leak_matched_eval.py"), encoding="utf-8").read()
NS = {"__file__": os.path.join(HERE, "61_leak_matched_eval.py"), "__name__": "m61"}
exec(compile(src.split("ap = argparse.ArgumentParser()")[0], "61_leak_matched_eval.py", "exec"), NS)   # functions and constants only
OUT = "outputs/tables/phase4"


def logreg_probe(X, y, g):
    if len(np.unique(g)) < 5:
        return np.nan
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        p[te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, p)


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs("outputs/phase4/e2_matched", exist_ok=True)
    old = pd.read_csv("outputs/tables/matched_eval_leak.csv").set_index("set")
    rows, aur = [], []
    for s in NS["SETS"]:
        df = NS["sample_crops"](s)
        X = NS["features"](df, s)
        y = df.label.to_numpy().astype(int)
        cvg = load(s).drop_duplicates("path").set_index("path").cv_group
        g = cvg.reindex(df.path).fillna(df.set_index("path").video_id).to_numpy()
        p = NS["propensity"](X[:, NS["MATCH_COLS"]], y, g)
        logit = np.log(p / (1 - p))
        pairs = NS["match"](logit, y)
        idx = np.array([i for pr in pairs for i in pr]) if pairs else np.array([], int)
        mm = np.zeros(len(df), bool); mm[idx] = True
        r = dict(set=s, crops=len(df), video_groups=df.video_id.nunique(), identity_groups=len(np.unique(g)),
                 propensity_auroc=roc_auc_score(y, p), pairs=len(pairs), kept_share=2 * len(pairs) / len(df),
                 leak_all_before=NS["probe"](X, y, g, slice(0, 46)), leak_border_before=NS["probe"](X, y, g, NS["BORDER"]))
        if len(pairs) >= 150:
            Xm, ym, gm = X[mm], y[mm], g[mm]
            r.update(leak_all_after=NS["probe"](Xm, ym, gm, slice(0, 46)), leak_border_after=NS["probe"](Xm, ym, gm, NS["BORDER"]),
                     logreg_all_after=logreg_probe(Xm, ym, gm))
            full, mat = NS["auroc"](None, np.ones(len(df), bool), s, df), NS["auroc"](None, mm, s, df)
            for d in NS["DET"]:
                aur.append(dict(set=s, detector=d, auroc_sample=full[d], auroc_matched=mat[d], pairs=len(pairs)))
        for k in ("pairs", "kept_share", "leak_all_before", "leak_border_before", "leak_all_after", "leak_border_after"):
            r[f"video_{k}"] = old.loc[s, k] if s in old.index and k in old else np.nan
        rows.append(r)
        df.assign(matched=mm).to_csv(f"outputs/phase4/e2_matched/{s}.csv", index=False)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(f"{OUT}/e2_matched_identity.csv", index=False)
    A = pd.DataFrame(aur)
    A.to_csv(f"{OUT}/e2_matched_auroc.csv", index=False)
    write_md(R, A)


def write_md(R, A):
    O = pd.read_csv("outputs/tables/matched_eval_auroc.csv")
    P = pd.read_csv("outputs/tables/phase3/matching_probe_check.csv").set_index("set") if os.path.exists("outputs/tables/phase3/matching_probe_check.csv") else None
    L = ["# Phase 4 / E2: matched re-scoring with identity-grouped (source-held-out) folds (scripts/98_source_heldout.py)\n",
         "Same as scripts/61 except every grouped split uses `cv_group`. 'video' columns = the original video-grouped run.\n",
         "| set | identity / video groups | pairs (video) | leak all before (video) | leak all after (video) | border after (video) | logreg after (video, phase 3) |",
         "|---|---|---|---|---|---|---|"]
    for r in R.itertuples():
        lv = P.loc[r.set, "logreg_all46"] if P is not None and r.set in P.index else np.nan
        L.append(f"| {r.set} | {r.identity_groups} / {r.video_groups} | {r.pairs} ({r.video_pairs:.0f}) | {r.leak_all_before:.3f} ({r.video_leak_all_before:.3f}) | "
                 f"{getattr(r, 'leak_all_after', np.nan):.3f} ({r.video_leak_all_after:.3f}) | {getattr(r, 'leak_border_after', np.nan):.3f} ({r.video_leak_border_after:.3f}) | "
                 f"{getattr(r, 'logreg_all_after', np.nan):.3f} ({lv:.3f}) |")
    if len(A):
        A = A.assign(change=100 * (A.auroc_matched - A.auroc_sample))
        O = O.assign(change=100 * (O.auroc_matched - O.auroc_sample))
        J = A.merge(O[["set", "detector", "change"]], on=["set", "detector"], suffixes=("", "_video"))
        L += ["", "## Detector AUROC change from matching (frame level, points)\n",
              f"Cells: {len(J)}. Mean |change|: identity-grouped {J.change.abs().mean():.2f}, video-grouped {J.change_video.abs().mean():.2f}. "
              f"Correlation of the two changes: {J.change.corr(J.change_video):.3f}.\n",
              "| detector | mean change, identity-grouped | mean change, video-grouped |", "|---|---|---|"]
        for d, g in J.groupby("detector", sort=False):
            L.append(f"| {d} | {g.change.mean():+.2f} | {g.change_video.mean():+.2f} |")
        from scipy.stats import kendalltau
        ta = J.groupby("detector").apply(lambda g: g.change.mean())
        L.append(f"\nDetector ranking on matched samples (mean matched AUROC): Kendall tau identity vs video grouping = "
                 f"{kendalltau(A.groupby('detector').auroc_matched.mean(), O[O.set.isin(A.set)].groupby('detector').auroc_matched.mean())[0]:.3f}.")
    open(f"{OUT}/e2_matched_identity.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
