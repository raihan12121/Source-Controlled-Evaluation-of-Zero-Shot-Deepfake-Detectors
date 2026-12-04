"""Phase 1 (open item of paper/PHASE1_RESULTS.md 7): intervals for the leak-controlled (propensity-matched) re-scoring, Section 5.7.

Input: the matched samples written by scripts/61_leak_matched_eval.py (outputs/matched_eval/<set>.csv, kept unchanged) and the saved
per-crop predictions. The 21 leak-controlled sets are those of the paper (both leaks <= 0.65 after matching,
outputs/tables/matched_eval_leak.csv).
What is added:
  * frame-level AUROC (as in the paper, checked against outputs/tables/matched_eval_auroc.csv) AND video-level AUROC (mean crop score
    per video inside the sample / inside the matched subset), the unit used everywhere else in the paper;
  * a two-stage bootstrap as in scripts/73_hier_bootstrap.py: stage 1 resamples the 11 real-image source clusters, stage 2
    resamples the source units (`boot_unit`, src/saneclip/provenance.py) inside every drawn copy of a set; the unmatched and
    matched AUROC of a set use the same draw, so their difference is paired. The matching itself is held fixed in the bootstrap;
  * matching noise: the propensity model and the greedy matching are re-run with 5 other seeds on the cached features of 61, and
    the point estimates are reported for each (range);
  * BCa intervals with leave-one-cluster-out acceleration and p-values from inverting them (code from 73).
Clean / leaky labels: leak < 0.70 with Table 1 probes (v1), the grouped probes (v2), and the probe of 61 on the matched-evaluation
sample before matching (m61): the last is the split the paper used in Section 5.7 (it reproduces 0.94 / 0.93 and the pair values).
Detector pools: the paper's 22 (no UnivFD, which had no saved predictions then) and all 24.

  python scripts/77_matched_ci.py [--B 2000] [--R 1000] [--match-seeds 5]
Output: outputs/tables/phase1/matched_ci.md, matched_ci_stats.csv, matched_ci_perset.csv, matched_ci_seeds.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from saneclip.provenance import load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=2000)
ap.add_argument("--R", type=int, default=1000, help="within-set replicates per set (stage 2 draws from these)")
ap.add_argument("--match-seeds", type=int, default=5)
a = ap.parse_args()
OUTD = "outputs/tables/phase1"
os.makedirs(OUTD, exist_ok=True)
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
P22 = [d for d in DETS if not d.startswith("UnivFD")]
H2H = [("Forensics Adapter", "Effort"), ("L14 A1", "L14 A2 recon"), ("SBI", "DFB srm"), ("Forensics Adapter", "L14 A1"), ("Effort", "L14 A1")]
COLS = [(d, p) for d in DETS for p in DET[d]]
DCOL = {d: [i for i, (dd, _) in enumerate(COLS) if dd == d] for d in DETS}

LK = pd.read_csv("outputs/tables/matched_eval_leak.csv").set_index("set")
SETS = list(LK.index[(LK.leak_all_after <= 0.65) & (LK.leak_border_after <= 0.65)])
assert len(SETS) == 21, SETS
CLUSTER = {s: s for s in SETS}
for m in ["DiT", "SiT", "StyleGAN3", "StyleGANXL", "blendface", "e4e", "facedancer", "fomm", "fsgan", "inswap", "lia", "pixart", "sadtalker",
          "sd2.1", "simswap", "tpsm", "uniface", "wav2lip"]:
    CLUSTER[f"df40_{m}"] = "celebdf_pool"
CLUSTER["celebdf"] = "celebdf_pool"
CLUSTER = {s: CLUSTER[s] for s in SETS}
CLUSTERS = sorted(set(CLUSTER.values()))
MEMBERS = {c: [i for i, s in enumerate(SETS) if CLUSTER[s] == c] for c in CLUSTERS}
LEAK = {"v1": pd.read_csv("outputs/E1_source_only/leak_probes.csv").set_index("set")["all"].reindex(SETS).to_numpy(),
        "v2": pd.read_csv(f"{OUTD}/leak_probes_v2.csv").set_index("set")["all"].reindex(SETS).to_numpy(),
        # the split the paper's Section 5.7 actually used (reproduces its 0.94 / 0.93 and pair values): the all-feature probe of 61 on
        # the matched-evaluation sample before matching (`leak_all_before`), not Table 1
        "m61": LK.leak_all_before.reindex(SETS).to_numpy()}
CLEAN = {k: v < 0.70 for k, v in LEAK.items()}
print("sets", len(SETS), "clusters", len(CLUSTERS), "| clean", {k: list(np.array(SETS)[v]) for k, v in CLEAN.items()}, flush=True)


# ---------------------------------------------------------------- matching (copied from 61, with an explicit seed)
def propensity(X, y, g, seed):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        p[te] = HistGradientBoostingClassifier(max_iter=150, random_state=seed).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return np.clip(p, 1e-4, 1 - 1e-4)


def match(logit, y, rng):
    cal = 0.2 * logit.std()
    fk, rl = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    order = np.argsort(logit[rl]); rs = logit[rl][order]; used = np.zeros(len(rl), bool)
    m = np.zeros(len(y), bool)
    for i in rng.permutation(fk):
        j = np.searchsorted(rs, logit[i])
        best, bd = None, cal
        for k in range(max(0, j - 40), min(len(rs), j + 40)):
            if not used[k] and abs(rs[k] - logit[i]) <= bd:
                best, bd = k, abs(rs[k] - logit[i])
        if best is not None:
            used[best] = True
            m[rl[order[best]]] = m[i] = True
    return m


# ---------------------------------------------------------------- data
DATA = {}
for s in SETS:
    df = pd.read_csv(f"outputs/matched_eval/{s}.csv", dtype={"video_id": str})
    man = load(s).drop_duplicates("path").set_index("path")
    df["boot_unit"] = man.boot_unit.reindex(df.path).to_numpy()
    df["eval_unit"] = man.eval_unit.reindex(df.path).to_numpy()
    assert df.boot_unit.notna().all() and (df.eval_unit.astype(str) == df.video_id.astype(str)).all(), s
    S = []
    for d, p in COLS:
        x = pd.read_csv(f"{p}/eval/preds_{s}.csv", usecols=["path", "score"]).drop_duplicates("path").set_index("path").score
        v = x.reindex(df.path).to_numpy()
        assert not np.isnan(v).any(), (s, d, p)
        S.append(v)
    S = np.stack(S, 1).astype(np.float64)
    y = df.label.to_numpy().astype(int)
    ub, binv = np.unique(df.boot_unit.to_numpy(), return_inverse=True)
    uv, vinv = np.unique(df.eval_unit.astype(str).to_numpy(), return_inverse=True)
    masks = {"paper": df.matched.to_numpy().astype(bool)}
    z = np.load(f"outputs/cache/feats_{s}.npz", allow_pickle=True)
    assert list(z["paths"]) == list(df.path), s
    X = z["X"][:, 0:38]
    for k in range(1, a.match_seeds + 1):
        p = propensity(X, y, df.video_id.to_numpy(), k)
        masks[f"seed{k}"] = match(np.log(p / (1 - p)), y, np.random.default_rng(k))
    DATA[s] = dict(S=S, y=y, binv=binv, nb=len(ub), vinv=vinv, nv=len(uv), masks=masks)
    print(s, "crops", len(y), "units", len(ub), "pairs", int(masks["paper"].sum() / 2),
          "| re-matched pairs", [int(m.sum() / 2) for k, m in masks.items() if k != "paper"], flush=True)


def auc_w(S, y, w):
    """AUROC of every column, rows weighted by integer multiplicities w (rows with w = 0 dropped)."""
    keep = w > 0
    S, y, w = S[keep], y[keep], w[keep]
    idx = np.repeat(np.arange(len(y)), w)
    S, y = S[idx], y[idx]
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.full(S.shape[1], np.nan)
    r = rankdata(S, axis=0)
    return (r[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def video_level(S, y, vinv, nv, w):
    """Mean crop score per video over the rows with w > 0 (each crop once), video weight = its unit multiplicity."""
    keep = w > 0
    cnt = np.bincount(vinv[keep], minlength=nv)
    Sv = np.zeros((nv, S.shape[1]))
    np.add.at(Sv, vinv[keep], S[keep])
    has = cnt > 0
    Sv = Sv[has] / cnt[has, None]
    yv = np.zeros(nv, int); yv[vinv] = y
    wv = np.zeros(nv, int); wv[vinv[keep]] = w[keep]           # all crops of a video share a unit, so one weight per video
    return Sv, yv[has], wv[has]


def det(c):
    return np.array([np.nanmean(c[DCOL[d]]) for d in DETS])


def set_aurocs(s, mask_key="paper", wunit=None):
    """-> 4 x dets: frame unmatched, frame matched, video unmatched, video matched."""
    D = DATA[s]
    w = np.ones(len(D["y"]), int) if wunit is None else wunit[D["binv"]]
    m = D["masks"][mask_key]
    out = [det(auc_w(D["S"], D["y"], w)), det(auc_w(D["S"], D["y"], w * m))]
    for wm in (w, w * m):
        Sv, yv, wv = video_level(D["S"], D["y"], D["vinv"], D["nv"], wm)
        out.append(det(auc_w(Sv, yv, wv)))
    return np.stack(out)


A0 = np.stack([set_aurocs(s) for s in SETS])                     # sets x 4 x dets
old = pd.read_csv("outputs/tables/matched_eval_auroc.csv").set_index(["set", "detector"])
chk = [(abs(A0[i, 0, j] - old.loc[(s, d), "auroc_sample"]), abs(A0[i, 1, j] - old.loc[(s, d), "auroc_matched"]))
       for i, s in enumerate(SETS) for j, d in enumerate(DETS) if (s, d) in old.index]
print("max |frame AUROC - matched_eval_auroc.csv|:", np.max(chk), flush=True)
assert np.max(chk) < 1e-4

# within-set replicates (stage 2), same unit draw for unmatched and matched
rng = np.random.default_rng(0)
REP = {}
for s in SETS:
    D = DATA[s]; R = []
    for _ in range(a.R):
        while True:
            wu = np.bincount(rng.integers(0, D["nb"], D["nb"]), minlength=D["nb"])
            w = wu[D["binv"]]; m = D["masks"]["paper"]
            if all(0 < (w * mm)[D["y"] == 1].sum() and 0 < (w * mm)[D["y"] == 0].sum() for mm in (np.ones_like(m), m)):
                break
        R.append(set_aurocs(s, wunit=wu))
    REP[s] = np.stack(R)
    print("replicates", s, flush=True)


# ---------------------------------------------------------------- statistics
def spearman(x, y):
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


LV = {0: "frame", 2: "video"}
TOP9 = {}
for lk in LEAK:
    cm = A0[CLEAN[lk], 0, :].mean(0)
    TOP9[lk] = [DETS[j] for j in np.argsort(-cm) if DETS[j] in P22][:9]       # fixed from point estimates, not re-chosen per draw


def stats(si, M):
    """si: set indices (with repeats), M: len(si) x 4 x dets."""
    r = {}
    for off, lv in LV.items():
        U, Mt = M[:, off, :], M[:, off + 1, :]
        ch = (Mt - U).mean(0) * 100
        for j, d in enumerate(DETS):
            r[f"{lv}|change|{d}"] = ch[j]
        r[f"{lv}|change|mean22"] = ch[[DETS.index(d) for d in P22]].mean()
        r[f"{lv}|change|max_abs22"] = np.abs(ch[[DETS.index(d) for d in P22]]).max()
        for lk in LEAK:
            c = CLEAN[lk][si]
            if c.sum() == 0 or (~c).sum() == 0:
                continue
            for pool_name, pool in (("all22", P22), ("all24", DETS), ("top9", TOP9[lk])):
                jj = [DETS.index(d) for d in pool]
                for tag, X in (("unmatched", U), ("matched", Mt)):
                    r[f"{lv}|{lk}|rho_{pool_name}|{tag}"] = spearman(X[c][:, jj].mean(0), X[~c][:, jj].mean(0))
            for x, y_ in H2H:
                jx, jy = DETS.index(x), DETS.index(y_)
                for tag, X in (("unmatched", U), ("matched", Mt)):
                    for grp, gm in (("leaky", ~c), ("clean", c)):
                        r[f"{lv}|{lk}|{x} - {y_}|{grp}|{tag}"] = (X[gm, jx] - X[gm, jy]).mean() * 100
                r[f"{lv}|{lk}|{x} - {y_}|leaky|shift"] = r[f"{lv}|{lk}|{x} - {y_}|leaky|matched"] - r[f"{lv}|{lk}|{x} - {y_}|leaky|unmatched"]
    return r


idx_all = np.arange(len(SETS))
EST = stats(idx_all, A0)
rng2 = np.random.default_rng(1)
BT = []
for b in range(a.B):
    cl = rng2.choice(CLUSTERS, len(CLUSTERS))
    si = np.concatenate([MEMBERS[c] for c in cl])
    M = np.stack([REP[SETS[i]][rng2.integers(0, a.R)] for i in si])
    BT.append(stats(si, M))
BT = pd.DataFrame(BT)
LO = pd.DataFrame({c: stats(np.array([i for i in idx_all if CLUSTER[SETS[i]] != c]), A0[[i for i in idx_all if CLUSTER[SETS[i]] != c]])
                   for c in CLUSTERS}).T
# within-set only (sets fixed): the same statistics with stage 2 only
BW = pd.DataFrame([stats(idx_all, np.stack([REP[s][k] for s in SETS])) for k in range(a.R)])
# matching noise
SEEDS = {k: stats(idx_all, np.stack([set_aurocs(s, k) for s in SETS])) for k in DATA[SETS[0]]["masks"]}
pd.DataFrame(SEEDS).to_csv(f"{OUTD}/matched_ci_seeds.csv")


def bca(v, e, jack):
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


rows = []
for k, e in EST.items():
    v = BT[k].dropna().to_numpy() if k in BT else np.array([])
    lo, hi, p = bca(v, e, LO[k].to_numpy() if k in LO else []) if len(v) > 100 else (np.nan, np.nan, np.nan)
    wv = BW[k].dropna().to_numpy()
    sv = [SEEDS[s_].get(k, np.nan) for s_ in SEEDS if s_ != "paper"]
    rows.append(dict(stat=k, est=e, lo=lo, hi=hi, p=p, within_lo=np.percentile(wv, 2.5), within_hi=np.percentile(wv, 97.5),
                     loco_min=LO[k].min() if k in LO else np.nan, loco_max=LO[k].max() if k in LO else np.nan,
                     seeds_min=np.nanmin(sv), seeds_max=np.nanmax(sv), n_boot=len(v)))
T = pd.DataFrame(rows).set_index("stat")
T.to_csv(f"{OUTD}/matched_ci_stats.csv")

# per-set changes (within-set interval)
PS = []
for i, s in enumerate(SETS):
    for j, d in enumerate(DETS):
        for off, lv in LV.items():
            v = (REP[s][:, off + 1, j] - REP[s][:, off, j]) * 100
            PS.append(dict(set=s, detector=d, level=lv, unmatched=A0[i, off, j], matched=A0[i, off + 1, j],
                           change=(A0[i, off + 1, j] - A0[i, off, j]) * 100, lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5)))
PS = pd.DataFrame(PS)
PS.to_csv(f"{OUTD}/matched_ci_perset.csv", index=False)

F = lambda x, k=1: "n/a" if pd.isna(x) else f"{x:+.{k}f}"  # noqa: E731


def line(k, k2=1):
    r = T.loc[k]
    return (f"{F(r.est, k2)} [{F(r.lo, k2)}, {F(r.hi, k2)}] | within-set [{F(r.within_lo, k2)}, {F(r.within_hi, k2)}] | "
            f"LOCO {F(r.loco_min, k2)} to {F(r.loco_max, k2)} | other matchings {F(r.seeds_min, k2)} to {F(r.seeds_max, k2)}")


md = [f"# Leak-controlled re-scoring (Section 5.7) with intervals (B = {a.B}, R = {a.R}, {a.match_seeds} extra matchings)", "",
      f"21 leak-controlled sets in {len(CLUSTERS)} source clusters. Clean (leak < 0.70): " + "; ".join(
          f"{k} {int(c.sum())} sets ({', '.join(np.array(SETS)[c])})" for k, c in CLEAN.items())
      + ". v1 = Table 1 probe, v2 = grouped probe (72), m61 = probe of 61 on this sample before matching (the paper's split).",
      "Interval = two-stage BCa (clusters, then source units within set; matching held fixed). 'within-set' = stage 2 only "
      "(sets fixed). 'other matchings' = range of the point estimate over 5 re-run matchings (no bootstrap). Changes in AUROC points.", ""]
for lv in ("frame", "video"):
    md += [f"## {lv}-level AUROC", "", "**Mean change matched minus unmatched (22 detectors of the paper):**", "",
           f"- mean over detectors: {line(f'{lv}|change|mean22', 2)}",
           f"- largest |change| of any detector: {line(f'{lv}|change|max_abs22', 2)}", "",
           "| detector | change [95% CI] | within-set | LOCO | other matchings |", "|---|---|---|---|---|"]
    for d in DETS:
        md.append(f"| {d} | " + line(f"{lv}|change|{d}", 2).replace(" | within-set ", " | ").replace(" | LOCO ", " | ").replace(" | other matchings ", " | ") + " |")
    for lk in LEAK:
        md += ["", f"**Rank agreement clean vs leaky ({lk} labels), Spearman:**", ""]
        for pool in ("all22", "all24", "top9"):
            for tag in ("unmatched", "matched"):
                k = f"{lv}|{lk}|rho_{pool}|{tag}"
                if k in T.index:
                    md.append(f"- {pool}, {tag}: {line(k, 2)}")
        md += ["", f"**Head-to-head on leaky sets ({lk} labels), AUROC points:**", ""]
        for x, y_ in H2H:
            for tag in ("unmatched", "matched", "shift"):
                k = f"{lv}|{lk}|{x} - {y_}|leaky|{tag}"
                if k in T.index:
                    md.append(f"- {x} - {y_}, {tag}: {line(k)}")
    md.append("")
pp = PS[PS.detector.isin(P22)].assign(excl=lambda x: (x.lo > 0) | (x.hi < 0))
for lv in ("frame", "video"):
    q = pp[pp.level == lv]
    md.append(f"Per-set changes ({lv}): {int(q.excl.sum())} of {len(q)} set x detector cells have a within-set interval excluding 0; "
              f"largest |change| {q.change.abs().max():.1f} ({q.loc[q.change.abs().idxmax(), 'detector']}, {q.loc[q.change.abs().idxmax(), 'set']}).")
md.append("Top-9 pools (fixed from clean-set unmatched frame AUROC): " + "; ".join(f"{k} {v}" for k, v in TOP9.items()) + ".")
open(f"{OUTD}/matched_ci.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
