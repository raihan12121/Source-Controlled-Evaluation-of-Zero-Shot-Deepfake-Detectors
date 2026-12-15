"""Phase 3.5 (audit item D3): diagnostics for the propensity matching of Section 5.7 (scripts/61_leak_matched_eval.py).

Uses the matched samples the paper used (outputs/matched_eval/<set>.csv, column `matched`) and the cached 46 low-level features
(outputs/cache/feats_<set>.npz). The propensity model is refitted exactly as in script 61 (deterministic: GroupKFold(5),
HistGradientBoosting random_state 0), and the check below asserts that the refit reproduces the saved matching's caliper.

Per set it reports
  * kept share of fakes and of reals, and the number of distinct videos kept per class (effective sample at the unit that
    is actually independent; pairs are crops, 8 per video);
  * standardised mean differences (SMD, pooled SD of the unmatched sample) of all 46 features before and after matching:
    max and mean |SMD| over the 38 matching features and over the 8 held-out border features, and how many exceed 0.1;
  * propensity overlap: share of fakes whose logit lies inside the range of the real logits, SMD and variance ratio of the
    logit before and after;
  * how much the "independent" border check depends on the matched features: the cross-validated R^2 of each border feature
    predicted from the 38 matching features (ridge), averaged;
  * caliper sensitivity: re-matching with caliper 0.1, 0.2 and 0.5 SD of the logit (seed fixed per set; 0.2 is the paper's
    rule but a fresh random order, so it differs slightly from the saved matching): pairs, kept share, post-match border and
    all-feature probes, and the mean (over the 22 detectors of Section 5.7) frame-level AUROC change matched - unmatched.
Overlap plots: outputs/phase3/matching/overlap_<set>.png and one grid, overlap_all.png.

  python scripts/84_matching_diagnostics.py      -> outputs/tables/phase3/matching_diagnostics.{md,csv}, matching_caliper.csv,
                                                   matching_smd.csv
"""
import importlib.util
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold, cross_val_predict  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.chdir(ROOT)
spec = importlib.util.spec_from_file_location("lp", "scripts/47_leak_probes.py")
lp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lp)

E0 = "outputs/E0"
DFB = ["ucf", "srm", "spsl", "f3net", "core", "recce", "effnb4", "capsule", "ffd", "cnnaug", "meso4", "meso4incep"]
DET = {"L14 A1": [f"{E0}/L14_paired_90ep_seed0", f"{E0}/L14_A1_90ep_seed1", f"{E0}/L14_A1_90ep_seed2"],
       "L14 A2 recon": [f"{E0}/L14_recon_90ep_seed0", f"{E0}/L14_A2_90ep_seed1", f"{E0}/L14_A2_90ep_seed2"],
       "B16 A1 (90ep)": [f"{E0}/B16_paired_90ep_seed0"],
       "B16 A1 (12ep)": [f"outputs/E3_pilot/A1/seed{i}" for i in range(3)], "B16 A2 (12ep)": [f"outputs/E3_pilot/A2/seed{i}" for i in range(3)],
       "B16 A2f (12ep)": [f"outputs/E3_pilot/A2F/seed{i}" for i in range(3)],
       "Effort": [f"{E0}/effort_ffpp"], "Forensics Adapter": [f"{E0}/forada_ffpp"], "SBI": [f"{E0}/sbi_ffc23"],
       "Xception (DFB-ckpt)": [f"{E0}/xception_ffpp"], **{f"DFB {d}": [f"{E0}/dfb_{d}"] for d in DFB}}
MATCH, BORDER, ALL = slice(0, 38), slice(38, 46), slice(0, 46)
OUT_T, OUT_P = "outputs/tables/phase3", "outputs/phase3/matching"
os.makedirs(OUT_T, exist_ok=True)
os.makedirs(OUT_P, exist_ok=True)


def propensity(X, y, g):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        p[te] = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return np.clip(p, 1e-4, 1 - 1e-4)


def match(logit, y, cal_sd, rng):
    cal = cal_sd * logit.std()
    fk, rl = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    order = np.argsort(logit[rl]); rs = logit[rl][order]; used = np.zeros(len(rl), bool)
    pairs = []
    for i in rng.permutation(fk):
        j = np.searchsorted(rs, logit[i])
        best, bd = None, cal
        for k in range(max(0, j - 40), min(len(rs), j + 40)):
            if not used[k] and abs(rs[k] - logit[i]) <= bd:
                best, bd = k, abs(rs[k] - logit[i])
        if best is not None:
            used[best] = True
            pairs.append((rl[order[best]], i))
    m = np.zeros(len(y), bool)
    if pairs:
        m[np.array([i for p in pairs for i in p])] = True
    return m, len(pairs)


def smd(X, y, mask, sd):
    a, b = X[mask & (y == 1)], X[mask & (y == 0)]
    return (a.mean(0) - b.mean(0)) / sd


def probe(X, y, g, cols):
    return lp.cv_auroc(X[:, cols], y, g) if len(np.unique(y)) == 2 and len(np.unique(g)) >= 5 else float("nan")


def det_scores(s, paths):
    out = {}
    for name, dirs in DET.items():
        cols = []
        for d in dirs:
            p = pd.read_csv(f"{d}/eval/preds_{s}.csv", dtype={"video_id": str}).drop_duplicates("path").set_index("path").score
            cols.append(p.reindex(paths).to_numpy())
        out[name] = cols
    return out


def mean_change(sc, y, mask):
    ch = []
    for cols in sc.values():
        a = [roc_auc_score(y[mask], c[mask]) - roc_auc_score(y, c) for c in cols if not np.isnan(c).any()]
        if a:
            ch.append(np.mean(a))
    return 100 * float(np.mean(ch)) if ch else float("nan")


def main():
    sets = sorted(f[:-4] for f in os.listdir("outputs/matched_eval") if f.endswith(".csv"))
    paper = pd.read_csv("outputs/tables/matched_eval_leak.csv").set_index("set")
    rows, cal_rows, smd_rows, plots = [], [], [], []
    for s in sets:
        df = pd.read_csv(f"outputs/matched_eval/{s}.csv", dtype={"video_id": str})
        z = np.load(f"outputs/cache/feats_{s}.npz", allow_pickle=True)
        assert list(z["paths"]) == list(df.path), s
        X, y, g = z["X"], df.label.to_numpy().astype(int), df.video_id.to_numpy()
        mm = df.matched.to_numpy().astype(bool)
        p = propensity(X[:, MATCH], y, g)
        lg = np.log(p / (1 - p))
        sd = np.sqrt((X[y == 1].var(0) + X[y == 0].var(0)) / 2) + 1e-12
        sd_l = np.sqrt((lg[y == 1].var() + lg[y == 0].var()) / 2)
        n_f, n_r = (y == 1).sum(), (y == 0).sum()
        pairs = mm.sum() // 2
        # refit check: every saved pair must lie inside the 0.2-SD caliper of the refitted logit (pairs are not stored, so
        # check the sorted matched logits per class, which greedy nearest-neighbour matching keeps close)
        within = np.nan
        if pairs:
            lf, lr = np.sort(lg[mm & (y == 1)]), np.sort(lg[mm & (y == 0)])
            within = float(np.mean(np.abs(lf - lr) <= 0.2 * lg.std() + 1e-9))
        sb, sa = smd(X, y, np.ones(len(y), bool), sd), (smd(X, y, mm, sd) if pairs else np.full(46, np.nan))
        for j in range(46):
            smd_rows.append(dict(set=s, feature=j, group="border" if j >= 38 else "matching", smd_before=sb[j], smd_after=sa[j]))
        lr_ = lg[y == 0]
        overlap = float(np.mean((lg[y == 1] >= lr_.min()) & (lg[y == 1] <= lr_.max())))
        r2 = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 3, 12)), X[:, MATCH], X[:, BORDER], groups=g, cv=GroupKFold(5))
        r2 = float(np.mean([1 - ((X[:, 38 + k] - r2[:, k]) ** 2).sum() / ((X[:, 38 + k] - X[:, 38 + k].mean()) ** 2).sum() for k in range(8)]))
        lv = lambda m, c: (lg[m & (y == c)])  # noqa: E731
        rows.append(dict(
            set=s, crops=len(df), fakes=int(n_f), reals=int(n_r), pairs=int(pairs),
            kept_fake=round(pairs / n_f, 3), kept_real=round(pairs / n_r, 3),
            videos_fake=f"{g[mm & (y == 1)].size and len(set(g[mm & (y == 1)]))}/{len(set(g[y == 1]))}",
            videos_real=f"{g[mm & (y == 0)].size and len(set(g[mm & (y == 0)]))}/{len(set(g[y == 0]))}",
            max_smd_match_before=round(np.abs(sb[MATCH]).max(), 2), max_smd_match_after=round(np.nanmax(np.abs(sa[MATCH])), 2) if pairs else np.nan,
            n_smd_match_gt01_after=int((np.abs(sa[MATCH]) > 0.1).sum()) if pairs else np.nan,
            mean_smd_match_before=round(np.abs(sb[MATCH]).mean(), 3), mean_smd_match_after=round(np.nanmean(np.abs(sa[MATCH])), 3) if pairs else np.nan,
            max_smd_border_before=round(np.abs(sb[BORDER]).max(), 2), max_smd_border_after=round(np.nanmax(np.abs(sa[BORDER])), 2) if pairs else np.nan,
            logit_smd_before=round((lv(np.ones(len(y), bool), 1).mean() - lv(np.ones(len(y), bool), 0).mean()) / sd_l, 2),
            logit_smd_after=round((lv(mm, 1).mean() - lv(mm, 0).mean()) / sd_l, 3) if pairs else np.nan,
            logit_var_ratio_after=round(lv(mm, 1).var() / lv(mm, 0).var(), 2) if pairs > 1 else np.nan,
            fake_logit_in_real_range=round(overlap, 3), border_r2_from_matchfeats=round(r2, 2), refit_within_caliper=within,
            paper_pairs=int(paper.loc[s, "pairs"]) if s in paper.index else np.nan))
        print(rows[-1], flush=True)
        # overlap plot
        fig, ax = plt.subplots(1, 2, figsize=(8, 2.6), sharex=True)
        bins = np.linspace(lg.min(), lg.max(), 40)
        for k, (m, t) in enumerate(((np.ones(len(y), bool), "before"), (mm, "after (paper's matching)"))):
            ax[k].hist(lg[m & (y == 0)], bins, alpha=.6, label="real", color="#3a6ea5")
            ax[k].hist(lg[m & (y == 1)], bins, alpha=.6, label="fake", color="#c0504d")
            ax[k].set_title(f"{s}: {t}", fontsize=8)
        ax[0].legend(fontsize=7); ax[0].set_xlabel("propensity logit", fontsize=7)
        fig.tight_layout(); fig.savefig(f"{OUT_P}/overlap_{s}.png", dpi=110); plt.close(fig)
        plots.append((s, lg, y, mm))
        # caliper sensitivity
        sc = det_scores(s, df.path)
        for cal in (0.1, 0.2, 0.5):
            m, n = match(lg, y, cal, np.random.default_rng(sum(map(ord, s))))
            ok = n >= 150
            cal_rows.append(dict(set=s, caliper_sd=cal, pairs=n, kept_fake=round(n / n_f, 3),
                                 border_after=round(probe(X[m], y[m], g[m], BORDER), 3) if ok else np.nan,
                                 all_after=round(probe(X[m], y[m], g[m], ALL), 3) if ok else np.nan,
                                 mean_det_change=round(mean_change(sc, y, m), 2) if ok else np.nan))
            print("   ", cal_rows[-1], flush=True)
        if pairs >= 150:
            cal_rows.append(dict(set=s, caliper_sd="0.2 (paper)", pairs=int(pairs), kept_fake=round(pairs / n_f, 3),
                                 border_after=paper.loc[s, "leak_border_after"], all_after=paper.loc[s, "leak_all_after"],
                                 mean_det_change=round(mean_change(sc, y, mm), 2)))
    R = pd.DataFrame(rows)
    C = pd.DataFrame(cal_rows)
    R.to_csv(f"{OUT_T}/matching_diagnostics.csv", index=False)
    C.to_csv(f"{OUT_T}/matching_caliper.csv", index=False)
    pd.DataFrame(smd_rows).to_csv(f"{OUT_T}/matching_smd.csv", index=False)
    # grid plot
    n = len(plots); cols = 5; rws = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rws, cols, figsize=(3.2 * cols, 2.2 * rws))
    for a, (s, lg, y, mm) in zip(axs.ravel(), plots):
        bins = np.linspace(lg.min(), lg.max(), 30)
        a.hist(lg[y == 0], bins, alpha=.5, color="#3a6ea5"); a.hist(lg[y == 1], bins, alpha=.5, color="#c0504d")
        a.hist(lg[mm & (y == 1)], bins, histtype="step", color="k", lw=1)
        a.set_title(f"{s} (kept {mm[y == 1].mean():.0%} of fakes)", fontsize=7); a.tick_params(labelsize=6)
    for a in axs.ravel()[n:]:
        a.axis("off")
    fig.suptitle("Propensity logit: real (blue), fake (red), matched fakes (black outline)", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{OUT_P}/overlap_all.png", dpi=110); plt.close(fig)
    with open(f"{OUT_T}/matching_diagnostics.md", "w") as f:
        f.write("# Matching diagnostics (Phase 3.5, scripts/84)\n\n" + R.to_markdown(index=False) + "\n\n## Caliper sensitivity\n\n"
                + C.to_markdown(index=False) + "\n")
    print("done")


if __name__ == "__main__":
    main()
