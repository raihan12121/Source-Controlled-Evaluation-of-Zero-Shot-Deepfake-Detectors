"""Phase 4 / E5 (paper/AUDIT_draft_v4.md, Section E): is there a separability effect WITHIN a method family?

The paper's leak-dependence model mixes families: leaky sets are mostly reenactment/synthesis, clean sets mostly face-swap (audit C4).
Here the relation AUROC ~ leak is fitted inside one family at a time:
  face-swap   11 of the 30 test sets + the 7 Celeb-DF++ face-swaps            (18 sets)
  reenact     6 DF40 reenactment/talking sets + the 14 Celeb-DF++ ones           (20 sets)
and on Celeb-DF++ alone, where every set has the SAME real videos, so leak differences come only from the fakes.
Per detector: OLS slope of logit(video AUROC) on leak (per +0.1 leak); the mean slope over detectors (common effect) and each
detector's deviation from it (detector x separability interaction). Leak = the grouped probe (v2, scripts/72 and 78); v1 as a check.
Leak values are held fixed in every bootstrap (their own uncertainty is not propagated).

Intervals:
  Celeb-DF++ only  (a) identity groups resampled jointly across the sets (generators fixed), B = 1000;
                   (b) additionally the sets resampled within the family (generators random), B = 1000.
  all sets in a family: sets resampled (B = 2000) and the range when one source cluster is left out (LOCO). Sets of one cluster are
                   not independent (shared reals), so the set bootstrap is optimistic; LOCO shows the dependence on the dominant cluster.
For the Celeb-DF++ part a detector's video score is the mean over its seeds (models with three seeds).

  python scripts/97_within_family.py     -> outputs/tables/phase4/e5_within_family.{md,csv}
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(HERE, ".."))
sys.path.insert(0, "src")
from saneclip.provenance import load  # noqa: E402

OUT = "outputs/tables/phase4"
PH1 = "outputs/tables/phase1"
E0 = "outputs/E0"
DFB = ["ucf", "srm", "spsl", "f3net", "core", "recce", "effnb4", "capsule", "ffd", "cnnaug", "meso4", "meso4incep"]
DET = {"L14 A1": [f"{E0}/L14_paired_90ep_seed0", f"{E0}/L14_A1_90ep_seed1", f"{E0}/L14_A1_90ep_seed2"],
       "L14 A2 recon": [f"{E0}/L14_recon_90ep_seed0", f"{E0}/L14_A2_90ep_seed1", f"{E0}/L14_A2_90ep_seed2"],
       "B16 A1 (90ep)": [f"{E0}/B16_paired_90ep_seed0"],
       "B16 A1 (12ep)": [f"outputs/E3_pilot/A1/seed{i}" for i in range(3)], "B16 A2 (12ep)": [f"outputs/E3_pilot/A2/seed{i}" for i in range(3)],
       "B16 A2f (12ep)": [f"outputs/E3_pilot/A2F/seed{i}" for i in range(3)],
       "Effort": [f"{E0}/effort_ffpp"], "Forensics Adapter": [f"{E0}/forada_ffpp"], "SBI": [f"{E0}/sbi_ffc23"], "Xception (DFB-ckpt)": [f"{E0}/xception_ffpp"],
       "UnivFD linear": [f"{E0}/univfd_L14/linear"], "UnivFD kNN": [f"{E0}/univfd_L14/knn"],
       **{f"DFB {d}": [f"{E0}/dfb_{d}"] for d in DFB}}
DETS = list(DET)
FAM8 = ["L14 A1", "Effort", "Forensics Adapter", "UnivFD linear", "SBI", "Xception (DFB-ckpt)", "DFB ucf", "DFB f3net"]
FAMILY = {"face-swap": "face-swap", "reenact": "reenact", "reenact/talk": "reenact"}
rng = np.random.default_rng(0)


def logit(a):
    a = np.clip(a, 1e-3, 1 - 1e-3)
    return np.log(a / (1 - a))


def slopes(A, leak):
    """A: sets x detectors AUROC; returns per-detector OLS slope of logit AUROC on leak, per +0.1."""
    x = leak - leak.mean()
    Y = logit(A)
    return 0.1 * (x @ (Y - Y.mean(0))) / (x @ x)


def summarize(b, B):
    """b: detectors slopes (point); B: bootstrap draws x detectors."""
    out = {"mean": b.mean(), "mean_ci": np.percentile(B.mean(1), [2.5, 97.5]),
           "fam8": b[[DETS.index(d) for d in FAM8]].mean(),
           "fam8_ci": np.percentile(B[:, [DETS.index(d) for d in FAM8]].mean(1), [2.5, 97.5])}
    dev = b - b.mean()
    devB = B - B.mean(1, keepdims=True)
    lo, hi = np.percentile(devB, [2.5, 97.5], axis=0)
    out["dev"], out["dev_lo"], out["dev_hi"] = dev, lo, hi
    out["n_dev_excl0"] = int(((lo > 0) | (hi < 0)).sum())
    out["sd"], out["sd_ci"] = b.std(), np.percentile(B.std(1), [2.5, 97.5])
    return out


# ---------------------------------------------------------------- Celeb-DF++ per video
def cdfpp_tables():
    S = pd.read_csv(f"{PH1}/celebdfpp_ci_sets.csv")
    S["fam"] = S.family.map(FAMILY)
    V = {}
    for s in S.set:
        prov = load(s).drop_duplicates("video_id").set_index("video_id").cv_group
        T = None
        for d in DETS:
            sc = []
            for p in DET[d]:
                q = pd.read_csv(f"{p}/eval/preds_{s}.csv", dtype={"video_id": str}).groupby("video_id").agg(y=("label", "first"), s=("score", "mean"))
                sc.append(q.s.rename(d))
            col = pd.concat(sc, axis=1).mean(1).rename(d)
            T = pd.concat([q.y, col], axis=1) if T is None else T.join(col)
        T["group"] = prov.reindex(T.index).fillna(pd.Series(T.index, index=T.index)).to_numpy()
        V[s] = T
    return S, V


def fast_auc(y, X):
    """AUROC of every column of X (ties get average ranks), as roc_auc_score."""
    from scipy.stats import rankdata
    r = rankdata(X, axis=0)
    n1 = int(y.sum()); n0 = len(y) - n1
    return (r[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n0 * n1)


ARR = {}


def auc_matrix(V, sets, idx=None):
    A = np.zeros((len(sets), len(DETS)))
    for i, s in enumerate(sets):
        if s not in ARR:
            ARR[s] = (V[s].y.to_numpy().astype(int), V[s][DETS].to_numpy())
        y, X = ARR[s]
        if idx is not None:
            y, X = y[idx[s]], X[idx[s]]
        A[i] = fast_auc(y, X)
    return A


def cdfpp_analysis(S, V, fam, leakcol, Bn=1000):
    sets = S[S.fam == fam].set.tolist()
    leak = S.set_index("set").loc[sets, leakcol].to_numpy()
    A = auc_matrix(V, sets)
    b = slopes(A, leak)
    groups = sorted(set().union(*[set(V[s].group) for s in sets]))
    rows_of = {s: {g: np.flatnonzero(V[s].group.to_numpy() == g) for g in groups} for s in sets}
    Bf, Br = [], []
    for k in range(Bn):
        gs = rng.choice(groups, len(groups))
        idx = {s: np.concatenate([rows_of[s][g] for g in gs if len(rows_of[s][g])] or [np.array([], int)]) for s in sets}
        if any(np.unique(V[s].y.to_numpy()[idx[s]]).size < 2 for s in sets):
            continue
        Ab = auc_matrix(V, sets, idx)
        Bf.append(slopes(Ab, leak))
        ss = rng.integers(0, len(sets), len(sets))
        if np.unique(leak[ss]).size > 1:
            Br.append(slopes(Ab[ss], leak[ss]))
    return sets, leak, A, b, summarize(b, np.array(Bf)), summarize(b, np.array(Br))


# ---------------------------------------------------------------- all sets in a family
def family_tables(S, V):
    M = pd.read_csv(f"{PH1}/auroc_matrix_v1.csv", index_col=0)
    l2 = pd.read_csv(f"{PH1}/leak_probes_v2.csv").set_index("set")["all"]
    main = pd.DataFrame({"set": M.index, "fam": M.family.map(lambda f: "face-swap" if f == "face-swap" else ("reenact" if f == "reenact" else f)),
                         "cluster": M.cluster, "leak_v1": M.leak, "leak_v2": l2.reindex(M.index).to_numpy()})
    A_main = M[DETS]
    cd = S.assign(cluster="celebdf_pool")[["set", "fam", "cluster", "leak_v1", "leak_v2"]]
    A_cd = pd.DataFrame(auc_matrix(V, S.set.tolist()), index=S.set, columns=DETS)
    return pd.concat([main, cd]).reset_index(drop=True), pd.concat([A_main, A_cd])


def family_analysis(T, A, fam, leakcol, Bn=2000):
    t = T[T.fam == fam]
    sets, leak, Am = t.set.tolist(), t[leakcol].to_numpy(), A.loc[t.set].to_numpy()
    b = slopes(Am, leak)
    Bs = []
    for _ in range(Bn):
        ss = rng.integers(0, len(sets), len(sets))
        if np.unique(leak[ss]).size > 1:
            Bs.append(slopes(Am[ss], leak[ss]))
    loco = {}
    for c in t.cluster.unique():
        keep = (t.cluster != c).to_numpy()
        if keep.sum() >= 3 and np.unique(leak[keep]).size > 1:
            loco[c] = slopes(Am[keep], leak[keep]).mean()
    return t, b, summarize(b, np.array(Bs)), loco


def main():
    os.makedirs(OUT, exist_ok=True)
    S, V = cdfpp_tables()
    T, A = family_tables(S, V)
    L = ["# Phase 4 / E5: separability effect within method families (scripts/97_within_family.py)\n",
         "Slope = change of logit(video AUROC) per +0.1 leak, OLS over the sets of one family, per detector. 'mean' = average over the 24 "
         "detectors (the common effect of separability); 'fam8' = average over the one-per-family pool; 'deviation' = a detector's slope "
         "minus the mean (detector x separability interaction). Leak values are held fixed.\n"]
    rows = []
    for leakcol in ("leak_v2", "leak_v1"):
        L.append(f"## Leak = {leakcol.replace('_', ' ')}\n")
        L.append("### Celeb-DF++ only (same real videos in every set)\n")
        L.append("| family | sets | leak range | mean slope [identity CI] [+ generators CI] | fam8 slope [id] [+gen] | SD of slopes [id] | detectors whose deviation excludes 0 (id / +gen) |")
        L.append("|---|---|---|---|---|---|---|")
        for fam in ("face-swap", "reenact"):
            sets, leak, Am, b, sf, sr = cdfpp_analysis(S, V, fam, leakcol)
            L.append(f"| {fam} | {len(sets)} | {leak.min():.2f}-{leak.max():.2f} | {sf['mean']:+.3f} [{sf['mean_ci'][0]:+.3f}, {sf['mean_ci'][1]:+.3f}] "
                     f"[{sr['mean_ci'][0]:+.3f}, {sr['mean_ci'][1]:+.3f}] | {sf['fam8']:+.3f} [{sf['fam8_ci'][0]:+.3f}, {sf['fam8_ci'][1]:+.3f}] "
                     f"[{sr['fam8_ci'][0]:+.3f}, {sr['fam8_ci'][1]:+.3f}] | {sf['sd']:.3f} [{sf['sd_ci'][0]:.3f}, {sf['sd_ci'][1]:.3f}] | "
                     f"{sf['n_dev_excl0']} / {sr['n_dev_excl0']} of 24 |")
            for j, d in enumerate(DETS):
                rows.append(dict(leak=leakcol, pool="celebdfpp", family=fam, detector=d, slope=b[j], dev=sf["dev"][j],
                                 dev_lo_id=sf["dev_lo"][j], dev_hi_id=sf["dev_hi"][j], dev_lo_gen=sr["dev_lo"][j], dev_hi_gen=sr["dev_hi"][j],
                                 spearman=pd.Series(leak).corr(pd.Series(Am[:, j]), method="spearman")))
        L.append("\n### All sets of the family (30 test sets + Celeb-DF++)\n")
        L.append("| family | sets (clusters) | leak range | mean slope [set CI] | LOCO range of mean | fam8 slope [set CI] | detectors whose deviation excludes 0 |")
        L.append("|---|---|---|---|---|---|---|")
        for fam in ("face-swap", "reenact"):
            t, b, sb, loco = family_analysis(T, A, fam, leakcol)
            lr = f"{min(loco.values()):+.3f} to {max(loco.values()):+.3f}" if loco else "-"
            L.append(f"| {fam} | {len(t)} ({t.cluster.nunique()}) | {t[leakcol].min():.2f}-{t[leakcol].max():.2f} | {sb['mean']:+.3f} "
                     f"[{sb['mean_ci'][0]:+.3f}, {sb['mean_ci'][1]:+.3f}] | {lr} | {sb['fam8']:+.3f} [{sb['fam8_ci'][0]:+.3f}, {sb['fam8_ci'][1]:+.3f}] | "
                     f"{sb['n_dev_excl0']} of 24 |")
            for j, d in enumerate(DETS):
                rows.append(dict(leak=leakcol, pool="all", family=fam, detector=d, slope=b[j], dev=sb["dev"][j],
                                 dev_lo_set=sb["dev_lo"][j], dev_hi_set=sb["dev_hi"][j],
                                 spearman=pd.Series(t[leakcol].to_numpy()).corr(pd.Series(A.loc[t.set].to_numpy()[:, j]), method="spearman")))
        L.append("")
    R = pd.DataFrame(rows)
    R.to_csv(f"{OUT}/e5_within_family.csv", index=False)
    L.append("## Per-detector slopes, leak v2 (Celeb-DF++ only | all sets)\n")
    L.append("| detector | face-swap cdf++ | reenact cdf++ | face-swap all | reenact all |")
    L.append("|---|---|---|---|---|")
    r2 = R[R.leak == "leak_v2"]
    for d in DETS:
        c = [r2[(r2.detector == d) & (r2.pool == p) & (r2.family == f)].slope.iloc[0] for p in ("celebdfpp", "all") for f in ("face-swap", "reenact")]
        L.append(f"| {d} | " + " | ".join(f"{v:+.3f}" for v in c) + " |")
    open(f"{OUT}/e5_within_family.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
