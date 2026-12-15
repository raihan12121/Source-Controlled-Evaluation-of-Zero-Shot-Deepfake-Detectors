"""Phase 1.3-1.6 (paper/AUDIT_draft_v4.md): one inference method for every cross-set statistic of the paper.

Replaces the set-level bootstrap (52, 56) and the cluster-only bootstrap (62) with a TWO-STAGE bootstrap:
  stage 1  resample the 11 real-image source clusters with replacement (as in 62);
  stage 2  inside every drawn copy of a set, resample its independent source units (`boot_unit`, src/saneclip/provenance.py:
           Celeb-DF video for shared reals and for DF40 fakes made from a Celeb-DF video, else the source video) and recompute
           every detector's AUROC from the saved per-crop predictions (mean score per `eval_unit`, as in the paper; seeds averaged
           at the AUROC level, as in 52).
So intervals include test-sample noise and source-cluster noise. Added to every statistic:
  * leave-one-cluster-out (LOCO) range and the estimate without the dominant `celebdf_pool` cluster (19 of 30 sets);
  * BCa intervals (acceleration from the leave-one-cluster-out jackknife), because the percentile intervals of a correlation
    are biased towards 0 when one cluster holds 63% of the sets; p-values from inverting the BCa interval (1/B floor) and Holm / Benjamini-Hochberg / Benjamini-Yekutieli adjustment per family of tests;
  * no interval for groups with fewer than 5 clusters (reported as per-set values instead);
  * leak-dependence model on the logit-AUROC scale, with and without family x detector effects; inference from the two-stage
    bootstrap and from CR2 (Bell-McCaffrey) cluster-robust standard errors with G-1 degrees of freedom.

  python scripts/73_hier_bootstrap.py [--leak v1|v2] [--cut 0.7] [--B 2000]
    --leak v1: Table 1 values (outputs/E1_source_only/leak_probes.csv); v2: outputs/tables/phase1/leak_probes_v2.csv
Output: outputs/tables/phase1/hier_<leak>.md and per-set CSVs in outputs/tables/phase1/
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, norm, rankdata, t as tdist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from saneclip.provenance import load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--leak", default="v1", choices=["v1", "v2"])
ap.add_argument("--cut", type=float, default=0.7)
ap.add_argument("--B", type=int, default=2000)
# Phase 3.1 (all sets): --preds official replaces the 16 external detectors' predictions by those on official-geometry crops
# (scripts/89-91); --frames subset restricts every set to the frames that were re-cropped (<= 8 per video in DFD, DFDC, DFDCP
# and Celeb-DF). Non-default runs write to outputs/tables/phase3/hier_<frames>_<preds>/, never over the Phase 1 tables.
ap.add_argument("--preds", default="harness", choices=["harness", "official"])
ap.add_argument("--frames", default="all", choices=["all", "subset"])
ap.add_argument("--outd", default="", help="write every output here instead (e.g. a larger-B rerun); never over Phase 1")
a = ap.parse_args()
PH1 = "outputs/tables/phase1"
OUTD = PH1 if (a.preds, a.frames) == ("harness", "all") else f"outputs/tables/phase3/hier_{a.frames}_{a.preds}"
OUTD = a.outd or OUTD
os.makedirs(OUTD, exist_ok=True)

DF40 = ("CollabDiff DiT MidJourney StyleGANXL deepfacelab heygen pixart sadtalker sd2.1 simswap styleclip whichfaceisreal SiT StyleGAN3 "
        "e4e blendface facedancer fsgan inswap uniface fomm lia tpsm wav2lip").split()
SETS = ["celebdf", "dfdcp", "dfdc", "dfd", "wild", "deepspeak"] + [f"df40_{m}" for m in DF40]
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
if a.preds == "official":
    for d in DET:
        if not d.startswith(("L14", "B16", "UnivFD")):
            DET[d] = [f"outputs/phase3/official_all/E0/{os.path.basename(p)}" for p in DET[d]]
FRAMES = set(pd.read_csv("outputs/phase3/official_all/frames_subset.csv").path) if a.frames == "subset" else None
OURS = [d for d in DETS if d.startswith(("L14", "B16"))]
# detector pools chosen WITHOUT looking at the test sets
POOL_INDEP = ["L14 A1"] + [d for d in DETS if d not in OURS]              # one model of ours + all external detectors (19)
POOL_TOP9_OLD = ["L14 A1", "L14 A2 recon", "B16 A1 (90ep)", "B16 A1 (12ep)", "B16 A2 (12ep)", "B16 A2f (12ep)", "Effort",
                 "Forensics Adapter", "UnivFD linear"]                      # the paper's selection (mean AUROC >= .74), for comparison
# Phase 3.4: one detector per method family, fixed before the test sets were looked at. CLIP models and SBI are their own families
# (UnivFD: the official linear head; ours: the paper's main model L14 A1). The three DeepfakeBench families (naive / spatial /
# frequency, DeepfakeBench taxonomy) are represented by their member with the highest FF++ in-domain TEST video AUROC
# (outputs/E0/*/eval/ffpp_test.json; FF++ is not one of the 30 test sets): Xception 0.984, UCF 0.988, F3Net 0.9885.
FAMILY_FIXED = ["L14 A1", "Effort", "Forensics Adapter", "UnivFD linear", "SBI"]
FAMILY_CHOICES = {"naive": ["Xception (DFB-ckpt)", "DFB effnb4", "DFB cnnaug", "DFB meso4", "DFB meso4incep"],
                  "spatial": ["DFB ucf", "DFB recce", "DFB core", "DFB ffd", "DFB capsule"],
                  "frequency": ["DFB f3net", "DFB srm", "DFB spsl"]}
POOL_FAM8 = FAMILY_FIXED + ["Xception (DFB-ckpt)", "DFB ucf", "DFB f3net"]
FAM8_COMBOS = [FAMILY_FIXED + list(c) for c in itertools.product(*FAMILY_CHOICES.values())]   # 75 choices
H2H = ["L14 A1", "L14 A2 recon", "Effort", "Forensics Adapter", "UnivFD linear", "SBI", "B16 A1 (90ep)", "DFB srm", "DFB ucf"]
CLUSTER = {s: s for s in SETS}
for m in ["DiT", "SiT", "StyleGAN3", "StyleGANXL", "blendface", "e4e", "facedancer", "fomm", "fsgan", "inswap", "lia", "pixart", "sadtalker",
          "sd2.1", "simswap", "tpsm", "uniface", "wav2lip"]:
    CLUSTER[f"df40_{m}"] = "celebdf_pool"
CLUSTER["celebdf"] = "celebdf_pool"
CLUSTER["df40_CollabDiff"] = CLUSTER["df40_styleclip"] = "celeba_like"
FAM = {"celebdf": "face-swap", "dfdcp": "face-swap", "dfdc": "face-swap", "dfd": "face-swap", "wild": "wild", "deepspeak": "wild"}
for m, f in {"deepfacelab": "face-swap", "simswap": "face-swap", "blendface": "face-swap", "facedancer": "face-swap", "fsgan": "face-swap",
             "inswap": "face-swap", "uniface": "face-swap", "heygen": "reenact", "sadtalker": "reenact", "fomm": "reenact", "lia": "reenact",
             "tpsm": "reenact", "wav2lip": "reenact", "CollabDiff": "editing", "styleclip": "editing", "e4e": "editing"}.items():
    FAM[f"df40_{m}"] = f
for s in SETS:
    FAM.setdefault(s, "synthesis")

if a.leak == "v1":
    LEAK = pd.read_csv("outputs/E1_source_only/leak_probes.csv").set_index("set")["all"].reindex(SETS)
else:
    LEAK = pd.read_csv(f"{PH1}/leak_probes_v2.csv").set_index("set")["all"].reindex(SETS)
assert LEAK.notna().all(), "leak missing for some sets"

# ---------------------------------------------------------------- data: per set, eval-unit score matrix over all detector-seed columns
COLS = [(d, p) for d in DETS for p in DET[d]]
DCOL = {d: [i for i, (dd, _) in enumerate(COLS) if dd == d] for d in DETS}
DATA = {}
for s in SETS:
    man = load(s)
    if FRAMES is not None:
        man = man[man.path.isin(FRAMES)].reset_index(drop=True)
    unit = man.drop_duplicates("eval_unit").set_index("eval_unit")
    S = []
    for d, p in COLS:
        x = pd.read_csv(f"{p}/eval/preds_{s}.csv", usecols=["path", "score"]).drop_duplicates("path").set_index("path").score
        sc = pd.Series(x.reindex(man.path).to_numpy(), index=man.eval_unit.to_numpy())
        assert sc.notna().all(), (s, d, p)
        S.append(sc.groupby(level=0).mean())
    S = pd.concat(S, axis=1)
    y = unit.label.reindex(S.index).to_numpy().astype(int)
    bu = unit.boot_unit.reindex(S.index).to_numpy()
    ub, binv = np.unique(bu, return_inverse=True)
    DATA[s] = dict(S=S.to_numpy(np.float64), y=y, binv=binv, nb=len(ub))
print("loaded", len(SETS), "sets,", len(COLS), "score columns", flush=True)


def auc_cols(S, y, idx=None):
    if idx is not None:
        S, y = S[idx], y[idx]
    r = rankdata(S, axis=0)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def det_auc(cols_auc):
    return np.array([cols_auc[DCOL[d]].mean() for d in DETS])


def set_auc(s, rng=None):
    D = DATA[s]
    if rng is None:
        return det_auc(auc_cols(D["S"], D["y"]))
    while True:
        cnt = np.bincount(rng.integers(0, D["nb"], D["nb"]), minlength=D["nb"])
        idx = np.repeat(np.arange(len(D["y"])), cnt[D["binv"]])
        if 0 < D["y"][idx].sum() < len(idx):
            return det_auc(auc_cols(D["S"], D["y"], idx))


A0 = np.stack([set_auc(s) for s in SETS])                       # sets x detectors, point estimates
pd.DataFrame(A0, index=SETS, columns=DETS).assign(leak=LEAK.values, cluster=[CLUSTER[s] for s in SETS], family=[FAM[s] for s in SETS]) \
    .to_csv(f"{OUTD}/auroc_matrix_{a.leak}.csv")
CLUSTERS = sorted(set(CLUSTER.values()))
MEMBERS = {c: [i for i, s in enumerate(SETS) if CLUSTER[s] == c] for c in CLUSTERS}
leak = LEAK.to_numpy(); fam = np.array([FAM[s] for s in SETS]); clean = leak < a.cut


# ---------------------------------------------------------------- statistics on a list of (set index, AUROC row) entries
def spearman(x, y):
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def stats(E):
    """E: list of (set index, AUROC vector over DETS). Returns dict name -> value."""
    si = np.array([e[0] for e in E]); M = np.stack([e[1] for e in E])
    c, l = clean[si], ~clean[si]
    out = {}
    if c.sum() and l.sum():
        mc, ml = M[c].mean(0), M[l].mean(0)
        for name, pool in (("all 24", DETS), ("independent 19", POOL_INDEP), ("paper top 9", POOL_TOP9_OLD),
                           ("one per family 8", POOL_FAM8)):
            ix = [DETS.index(d) for d in pool]
            out[f"rho|{name}"] = spearman(mc[ix], ml[ix])
        ix = [DETS.index(d) for d in POOL_FAM8]
        out["rho|one per family 8, Kendall tau-b"] = float(kendalltau(mc[ix], ml[ix]).statistic)
        rr = np.array([spearman(mc[[DETS.index(d) for d in pool]], ml[[DETS.index(d) for d in pool]]) for pool in FAM8_COMBOS])
        out["rho|one per family 8, all 75 member choices: median"] = float(np.median(rr))
        out["rho|one per family 8, all 75 member choices: min"] = float(rr.min())
        out["rho|one per family 8, all 75 member choices: max"] = float(rr.max())
        for x, y in itertools.combinations(H2H, 2):
            i, j = DETS.index(x), DETS.index(y)
            d = (M[:, i] - M[:, j]) * 100
            out[f"h2h|{x}|{y}|clean"] = d[c].mean(); out[f"h2h|{x}|{y}|leaky"] = d[l].mean(); out[f"h2h|{x}|{y}|dd"] = d[c].mean() - d[l].mean()
    dA = (M[:, DETS.index("L14 A2 recon")] - M[:, DETS.index("L14 A1")]) * 100
    for f in ["editing", "synthesis", "face-swap", "reenact", "wild"]:
        mk = fam[si] == f
        if mk.any():
            out[f"fam|{f}"] = dA[mk].mean()
    if c.sum() and l.sum():
        out["fam|clean sets"] = dA[c].mean(); out["fam|leaky sets"] = dA[l].mean()
    for k, v in fe_model(si, M, family=False).items():
        out[f"fe|{k}"] = v
    for k, v in fe_model(si, M, family=True).items():
        out[f"fefam|{k}"] = v
    return out


def design(si, family):
    """Rows = (entry, detector). Columns: detector FE, entry (set) FE, [family x detector FE], detector x leak (ref L14 A1)."""
    n, D = len(si), len(DETS)
    ref = DETS.index("L14 A1"); others = [d for d in range(D) if d != ref]
    fams = sorted(set(fam[si])) if family else []
    famcols = [(f, d) for f in fams[1:] for d in others] if family else []
    X = np.zeros((n * D, D + n + len(famcols) + len(others)))
    k = 0
    for e in range(n):
        for d in range(D):
            X[k, d] = 1; X[k, D + e] = 1
            if family and fam[si[e]] != fams[0] and d != ref:
                X[k, D + n + famcols.index((fam[si[e]], d))] = 1
            if d != ref:
                X[k, D + n + len(famcols) + others.index(d)] = leak[si[e]]
            k += 1
    return X, others, D + n + len(famcols)


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def fe_model(si, M, family):
    X, others, off = design(si, family)
    yv = logit(M).reshape(-1)
    coef = np.linalg.lstsq(X, yv, rcond=None)[0]
    return {DETS[d]: coef[off + i] * 0.1 for i, d in enumerate(others)}       # logit units per +0.1 leak


def cr2(family):
    """CR2 (Bell-McCaffrey) cluster-robust SEs for the leak interactions, clusters = source clusters, df = G - 1."""
    si = np.arange(len(SETS)); X, others, off = design(si, family)
    yv = logit(A0).reshape(-1)
    XtXi = np.linalg.pinv(X.T @ X)
    beta = XtXi @ X.T @ yv; e = yv - X @ beta
    g = np.repeat([CLUSTER[s] for s in SETS], len(DETS))
    meat = np.zeros((X.shape[1], X.shape[1]))
    for c in CLUSTERS:
        ix = np.flatnonzero(g == c); Xg = X[ix]
        Hgg = Xg @ XtXi @ Xg.T
        w, V = np.linalg.eigh(np.eye(len(ix)) - Hgg)
        Ag = V @ np.diag(np.where(w > 1e-8, 1 / np.sqrt(np.clip(w, 1e-8, None)), 0.0)) @ V.T
        u = Xg.T @ (Ag @ e[ix]); meat += np.outer(u, u)
    Vb = XtXi @ meat @ XtXi
    se = np.sqrt(np.diag(Vb))[off:off + len(others)]
    est = beta[off:off + len(others)]
    df = len(CLUSTERS) - 1; q = tdist.ppf(0.975, df)
    return {DETS[d]: (est[i] * 0.1, (est[i] - q * se[i]) * 0.1, (est[i] + q * se[i]) * 0.1, 2 * tdist.sf(abs(est[i] / se[i]), df))
            for i, d in enumerate(others)}


est = stats([(i, A0[i]) for i in range(len(SETS))])

# ---------------------------------------------------------------- two-stage bootstrap
rng = np.random.default_rng(0)
boot = []
for b in range(a.B):
    E = []
    for c in rng.choice(CLUSTERS, len(CLUSTERS)):
        for i in MEMBERS[c]:
            E.append((i, set_auc(SETS[i], rng)))
    boot.append(stats(E))
    if (b + 1) % 200 == 0:
        print("bootstrap", b + 1, flush=True)
BT = pd.DataFrame(boot)

# within-set only bootstrap (per-set CIs, and family effects for groups with < 5 clusters)
rng2 = np.random.default_rng(1)
WB = np.stack([np.stack([set_auc(s, rng2) for s in SETS]) for _ in range(1000)])        # 1000 x sets x detectors
lo, hi = np.percentile(WB, [2.5, 97.5], axis=0)
rows = []
for i, s in enumerate(SETS):
    for j, d in enumerate(DETS):
        rows.append(dict(set=s, detector=d, auroc=A0[i, j], lo=lo[i, j], hi=hi[i, j]))
pd.DataFrame(rows).to_csv(f"{OUTD}/per_set_auroc_ci.csv", index=False)
dA_w = (WB[:, :, DETS.index("L14 A2 recon")] - WB[:, :, DETS.index("L14 A1")]) * 100

# ---------------------------------------------------------------- LOCO
loco = {}
for c in CLUSTERS:
    loco[c] = stats([(i, A0[i]) for i in range(len(SETS)) if CLUSTER[SETS[i]] != c])
LO = pd.DataFrame(loco).T


def bca(v, e, jack):
    """BCa interval and the p-value from inverting it. Bias from the bootstrap distribution, acceleration from the
    leave-one-cluster-out jackknife (Efron 1987). Falls back to percentile if the jackknife is degenerate."""
    B = len(v)
    q0 = np.clip(((v < e).sum() + 0.5 * (v == e).sum()) / B, 1 / B, 1 - 1 / B)
    z0 = norm.ppf(q0)
    j = np.asarray(jack, float); j = j[~np.isnan(j)]
    d = j.mean() - j if len(j) > 2 else np.zeros(1)
    acc = (d ** 3).sum() / (6 * ((d ** 2).sum()) ** 1.5) if (d ** 2).sum() > 0 else 0.0

    def pct(alpha):
        z = norm.ppf(alpha)
        return norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z)))
    lo, hi = np.percentile(v, [100 * pct(0.025), 100 * pct(0.975)])
    qz = np.clip((v <= 0).mean(), 1 / B, 1 - 1 / B)
    w = norm.ppf(qz) - z0
    za = w / (1 + acc * w) - z0
    p = float(np.clip(2 * min(norm.cdf(za), norm.sf(za)), 1 / B, 1))
    return lo, hi, p


def summary(key):
    v = BT[key].dropna().to_numpy()
    jack = LO[key].to_numpy() if key in LO else []
    l, h, p = bca(v, est.get(key, np.nan), jack)
    lv = LO[key].dropna() if key in LO else pd.Series(dtype=float)
    return est.get(key, np.nan), l, h, p, (lv.min() if len(lv) else np.nan), (lv.max() if len(lv) else np.nan), \
        (LO.loc["celebdf_pool", key] if key in LO and "celebdf_pool" in LO.index else np.nan), len(v)


def adjust(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    holm = np.empty(m); holm[o] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    bh = np.empty(m); r = p[o] * m / np.arange(1, m + 1); bh[o] = np.minimum(1, np.minimum.accumulate(r[::-1])[::-1])
    cm = (1 / np.arange(1, m + 1)).sum(); by = np.minimum(1, bh * cm)
    return holm, bh, by


def ncl(mask):
    return len({CLUSTER[SETS[i]] for i in np.flatnonzero(mask)})


F = lambda x, k=2: "n/a" if pd.isna(x) else f"{x:+.{k}f}"      # noqa: E731
md = [f"# Phase 1 re-analysis: two-stage bootstrap (leak {a.leak}, cut {a.cut}, B = {a.B})", "",
      f"Sets: {len(SETS)}; clusters: {len(CLUSTERS)} ({'; '.join(f'{c} {len(m)}' for c, m in MEMBERS.items())}).",
      f"Clean sets (leak < {a.cut}): {', '.join(s for s, c in zip(SETS, clean) if c)} ({clean.sum()} sets, {ncl(clean)} clusters); "
      f"leaky: {(~clean).sum()} sets, {ncl(~clean)} clusters.",
      "Interval = two-stage bootstrap, BCa 95% (bias from the bootstrap, acceleration from the leave-one-cluster-out jackknife); p = two-sided p from inverting the BCa interval (floor 1/B); LOCO = range of the estimate when one "
      "cluster is left out; 'w/o pool' = estimate without the celebdf_pool cluster (19 sets).", ""]

md += ["## 1. Rank agreement between clean and leaky sets (Spearman of detector mean AUROC)", "",
       "| detector pool | estimate | 95% CI | LOCO range | w/o celebdf_pool |", "|---|---|---|---|---|"]
for name in ("all 24", "independent 19", "paper top 9", "one per family 8", "one per family 8, Kendall tau-b",
             "one per family 8, all 75 member choices: median", "one per family 8, all 75 member choices: min",
             "one per family 8, all 75 member choices: max"):
    e, l, h, p, lmin, lmax, wp, n = summary(f"rho|{name}")
    md.append(f"| {name} | {e:.2f} | [{l:.2f}, {h:.2f}] | {lmin:.2f} to {lmax:.2f} | {F(wp)} |")

md += ["", "## 2. Head-to-head: clean minus leaky difference of (A - B), AUROC points; 36 pairs, multiplicity-adjusted", "",
       "| A | B | clean | leaky | clean - leaky [95% CI] | p | Holm | BH | BY | LOCO range | flip |", "|---|---|---|---|---|---|---|---|---|---|---|"]
H = []
for x, y in itertools.combinations(H2H, 2):
    k = f"h2h|{x}|{y}|dd"
    e, l, h, p, lmin, lmax, _, _ = summary(k)
    H.append([x, y, est[f"h2h|{x}|{y}|clean"], est[f"h2h|{x}|{y}|leaky"], e, l, h, p, lmin, lmax])
H = pd.DataFrame(H, columns="a b clean leaky dd lo hi p lmin lmax".split())
H["holm"], H["bh"], H["by"] = adjust(H.p)
H["flip"] = np.sign(H.clean) != np.sign(H.leaky)
H.to_csv(f"{OUTD}/head_to_head_{a.leak}.csv", index=False)
for _, r in H.sort_values("p").iterrows():
    md.append(f"| {r.a} | {r.b} | {r.clean:+.1f} | {r.leaky:+.1f} | {r.dd:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}] | {r.p:.3f} | {r.holm:.3f} | {r.bh:.3f} | "
              f"{r.by:.3f} | {r.lmin:+.1f} to {r.lmax:+.1f} | {'FLIP' if r.flip else ''} |")
md.append(f"\n{int(H.flip.sum())} of 36 flip sign; unadjusted p < .05: {int((H.p < .05).sum())}; Holm < .05: {int((H.holm < .05).sum())}; "
          f"BH < .05: {int((H.bh < .05).sum())}; BY < .05: {int((H.by < .05).sum())}; flip and Holm < .05: {int((H.flip & (H.holm < .05)).sum())}.")

md += ["", "## 3. Reconstruction negatives, ViT-L/14 A2 minus A1 (AUROC points)", "",
       "Two-stage interval only where the group spans at least 5 clusters; otherwise per-set values with within-set 95% CIs.", "",
       "| group | sets | clusters | mean | 95% CI (two-stage) | p | LOCO range |", "|---|---|---|---|---|---|---|"]
for f in ["editing", "synthesis", "face-swap", "reenact", "wild", "clean sets", "leaky sets"]:
    mk = clean if f == "clean sets" else (~clean if f == "leaky sets" else fam == f)
    e, l, h, p, lmin, lmax, _, _ = summary(f"fam|{f}")
    if ncl(mk) >= 5:
        md.append(f"| {f} | {mk.sum()} | {ncl(mk)} | {e:+.1f} | [{l:+.1f}, {h:+.1f}] | {p:.3f} | {lmin:+.1f} to {lmax:+.1f} |")
    else:
        md.append(f"| {f} | {mk.sum()} | {ncl(mk)} | {e:+.1f} | not estimable (< 5 clusters) | - | {lmin:+.1f} to {lmax:+.1f} |")
md += ["", "Per set (within-set 95% CI; seeds with the same sign as the mean):", "", "| set | family | leak | A2 - A1 | 95% CI | seeds same sign |", "|---|---|---|---|---|---|"]
seed_sign = {}
for i, s in enumerate(SETS):
    D = DATA[s]; ca = auc_cols(D["S"], D["y"])
    a1 = ca[DCOL["L14 A1"]]; a2 = ca[DCOL["L14 A2 recon"]]
    diff = (a2 - a1) * 100; m = diff.mean()
    seed_sign[s] = int((np.sign(diff) == np.sign(m)).sum())
for i in np.argsort([FAM[s] + f"{leak[k]:.3f}" for k, s in enumerate(SETS)]):
    s = SETS[i]; l, h = np.percentile(dA_w[:, i], [2.5, 97.5])
    md.append(f"| {s} | {FAM[s]} | {leak[i]:.2f} | {(A0[i, DETS.index('L14 A2 recon')] - A0[i, DETS.index('L14 A1')]) * 100:+.1f} | [{l:+.1f}, {h:+.1f}] | {seed_sign[s]}/3 |")

for tag, title in (("fe", "without family effects"), ("fefam", "with family x detector effects (leak effect identified within families)")):
    md += ["", f"## 4{'a' if tag == 'fe' else 'b'}. Leak dependence, logit-AUROC per +0.1 leak relative to L14 A1, {title}", "",
           "| detector | estimate | two-stage 95% CI | p | CR2 95% CI (df 10) | CR2 p | Holm (two-stage) | BH | LOCO range |", "|---|---|---|---|---|---|---|---|---|"]
    C = cr2(tag == "fefam")
    rows = []
    for d in DETS:
        if d == "L14 A1":
            continue
        e, l, h, p, lmin, lmax, _, _ = summary(f"{tag}|{d}")
        rows.append([d, e, l, h, p, *C[d][1:], lmin, lmax])
    R = pd.DataFrame(rows, columns="d e l h p cl ch cp lmin lmax".split())
    R["holm"], R["bh"], _ = adjust(R.p)
    R.to_csv(f"{OUTD}/leak_dependence_{tag}_{a.leak}.csv", index=False)
    for _, r in R.sort_values("p").iterrows():
        md.append(f"| {r.d} | {r.e:+.3f} | [{r.l:+.3f}, {r.h:+.3f}] | {r.p:.3f} | [{r.cl:+.3f}, {r.ch:+.3f}] | {r.cp:.3f} | {r.holm:.3f} | {r.bh:.3f} | "
                  f"{r.lmin:+.3f} to {r.lmax:+.3f} |")
    md.append(f"\nHolm < .05: {int((R.holm < .05).sum())} of {len(R)}; BH < .05: {int((R.bh < .05).sum())}; CR2 p < .05: {int((R.cp < .05).sum())}.")

open(f"{OUTD}/hier_{a.leak}.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
