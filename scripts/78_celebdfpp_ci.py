"""Phase 1 (open item of paper/PHASE1_RESULTS.md 7): Celeb-DF++ (Section 5.8) with grouped probes and intervals.

Re-analysis of scripts/64_celebdfpp_analysis.py (its output is kept). Changes:
  * clean / leaky from the grouped probes of scripts/72_leak_probes_v2.py (v2) next to the paper's (v1, 47), each with its 95%
    interval, so sets whose label depends on sampling noise are visible;
  * video-level AUROC (mean crop score per video, as in the rest of the paper) next to the paper's frame-level AUROC (checked
    against outputs/tables/celebdfpp_auroc.csv);
  * intervals. All 21 sets share the same 173 real videos, so a set-level or cluster bootstrap is not possible. Instead the
    Celeb-DF identities (`cv_group`, src/saneclip/provenance.py; Celeb-DF YouTube-real videos are their own group) are resampled
    ONCE per draw and the same draw is applied to every set, so reals and the fakes made from the same person move together and
    the shared reals are not counted as independent across sets.
      "generators fixed":      identities only; inference is about these 21 generators.
      "generators resampled":  in addition, the generators are resampled with replacement inside the clean and inside the leaky
                               group (9-12 sets each), i.e. treating them as a sample of methods of their kind.
    BCa intervals are not used here (no cluster jackknife); percentile intervals, two-sided bootstrap p (floor 1/B), Holm over the
    36 head-to-head pairs.
  * the family split (face-swap against reenactment / talking-face) is reported with the same statistics, because in Celeb-DF++
    the leak split and the family split almost coincide.

  python scripts/78_celebdfpp_ci.py [--B 2000]
Output: outputs/tables/phase1/celebdfpp_ci.md, celebdfpp_ci_stats.csv, celebdfpp_ci_sets.csv
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from saneclip.provenance import load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=2000)
# Phase 3.1 (all sets): --preds official uses the external detectors' predictions on official-geometry crops (scripts/89-91);
# frames where the official cut found no face are dropped for every detector. Writes to outputs/tables/phase3/celebdfpp_official/.
ap.add_argument("--preds", default="harness", choices=["harness", "official"])
a = ap.parse_args()
PH1 = "outputs/tables/phase1"
OUTD = PH1 if a.preds == "harness" else "outputs/tables/phase3/celebdfpp_official"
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
P22 = [d for d in DETS if not d.startswith("UnivFD")]
# Phase 3.4: the same pre-specified one-per-family pool as scripts/73 (selection on FF++ in-domain test AUROC, not on any test set)
FAM8 = ["L14 A1", "Effort", "Forensics Adapter", "UnivFD linear", "SBI", "Xception (DFB-ckpt)", "DFB ucf", "DFB f3net"]
H2H = ["L14 A1", "L14 A2 recon", "Effort", "Forensics Adapter", "UnivFD linear", "SBI", "B16 A1 (90ep)", "DFB srm", "DFB ucf"]
PAIRS = list(itertools.combinations(H2H, 2))
PAPER_PAIRS = [("SBI", "DFB srm"), ("Forensics Adapter", "L14 A1"), ("L14 A1", "L14 A2 recon"), ("Forensics Adapter", "Effort"), ("Effort", "L14 A1")]
COLS = [(d, p) for d in DETS for p in DET[d]]
DCOL = {d: [i for i, (dd, _) in enumerate(COLS) if dd == d] for d in DETS}
SETS = sorted(s for s in open("outputs/celebdfpp_sets.txt").read().split() if s != "celebdfpp")
assert len(SETS) == 21
FAMILY = np.array(["face-swap" if "FaceSwap" in load(s).query("label == 1").source_video_id.iloc[0] else "reenact/talk" for s in SETS])

v1 = pd.read_csv("outputs/E1_source_only/leak_probes.csv").set_index("set")
v2 = pd.read_csv(f"{PH1}/leak_probes_v2.csv").set_index("set")
missing = [s for s in SETS if s not in v2.index]
assert not missing, f"run scripts/72_leak_probes_v2.py on {missing} first"
LEAK = {"v1": v1["all"].reindex(SETS).to_numpy(), "v2": v2["all"].reindex(SETS).to_numpy()}
SPLITS = {"leak v1": LEAK["v1"] < 0.70, "leak v2": LEAK["v2"] < 0.70, "family": FAMILY == "face-swap"}   # True = 'clean' side

# ---------------------------------------------------------------- data: one global identity index shared by all sets
DATA, ALLG = {}, set()
for s in SETS:
    man = load(s)
    ALLG |= set(man.cv_group)
GIDX = {g: i for i, g in enumerate(sorted(ALLG))}
NG = len(GIDX)
for s in SETS:
    man = load(s).drop_duplicates("path").reset_index(drop=True)
    if a.preds == "official":
        ok = set(pd.read_csv(f"outputs/phase3/official_all/E0/sbi_ffc23/eval/preds_{s}.csv").path) &              set(pd.read_csv(f"outputs/phase3/official_all/E0/dfb_ucf/eval/preds_{s}.csv").path)
        man = man[man.path.isin(ok)].reset_index(drop=True)
    S = []
    for d, p in COLS:
        x = pd.read_csv(f"{p}/eval/preds_{s}.csv", usecols=["path", "score"]).drop_duplicates("path").set_index("path").score
        v = x.reindex(man.path).to_numpy()
        assert not np.isnan(v).any(), (s, d, p)
        S.append(v)
    S = np.stack(S, 1).astype(np.float64)
    fg = man.cv_group.map(GIDX).to_numpy()
    Sv = pd.DataFrame(S).groupby(man.eval_unit.to_numpy()).mean()
    u = man.drop_duplicates("eval_unit").set_index("eval_unit").reindex(Sv.index)
    DATA[s] = dict(frame=(S, man.label.to_numpy().astype(int), fg),
                   video=(Sv.to_numpy(), u.label.to_numpy().astype(int), u.cv_group.map(GIDX).to_numpy()))
print("sets", len(SETS), "identity groups", NG, "| reals per set", int((DATA[SETS[0]]['video'][1] == 0).sum()), flush=True)


def auc_w(S, y, w):
    keep = w > 0
    idx = np.repeat(np.flatnonzero(keep), w[keep])
    S, y = S[idx], y[idx]
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.full(S.shape[1], np.nan)
    r = rankdata(S, axis=0)
    return (r[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def matrix(level, gw):
    """sets x detectors AUROC for identity weights gw (len NG)."""
    out = np.empty((len(SETS), len(DETS)))
    for i, s in enumerate(SETS):
        S, y, g = DATA[s][level]
        c = auc_w(S, y, gw[g])
        out[i] = [np.nanmean(c[DCOL[d]]) for d in DETS]
    return out


ONE = np.ones(NG, int)
A0 = {lv: matrix(lv, ONE) for lv in ("frame", "video")}
old = pd.read_csv("outputs/tables/celebdfpp_auroc.csv", index_col=0)
chk = max(abs(A0["frame"][i, j] - old.loc[s, d]) for i, s in enumerate(SETS) for j, d in enumerate(DETS) if d in old.columns)
print("max |frame AUROC - celebdfpp_auroc.csv| =", chk, flush=True)
assert chk < 1e-4 or a.preds == "official"
TOP9 = {lv: [d for d in np.array(DETS)[np.argsort(-A0[lv][SPLITS["leak v1"]].mean(0))] if d in P22][:9] for lv in A0}


def spearman(x, y):
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def stats(M, sel):
    """M: sets x dets for the drawn sets; sel: dict split -> boolean 'clean' mask for those sets."""
    r = {}
    for sp, c in sel.items():
        if c.sum() == 0 or (~c).sum() == 0:
            continue
        cm, lm = M[c].mean(0), M[~c].mean(0)
        for j, d in enumerate(DETS):
            r[f"{sp}|clean|{d}"], r[f"{sp}|leaky|{d}"], r[f"{sp}|gap|{d}"] = cm[j], lm[j], (lm[j] - cm[j]) * 100
        for pool, P in (("all22", P22), ("all24", DETS), ("top9", None), ("fam8", FAM8)):
            jj = [DETS.index(d) for d in (P if P is not None else TOP9_CUR)]
            r[f"{sp}|rho|{pool}"] = spearman(cm[jj], lm[jj])
        for x, y_ in PAIRS + [p for p in PAPER_PAIRS if p not in PAIRS and p[::-1] not in PAIRS]:
            jx, jy = DETS.index(x), DETS.index(y_)
            dc, dl = (cm[jx] - cm[jy]) * 100, (lm[jx] - lm[jy]) * 100
            r[f"{sp}|pair|{x} - {y_}|clean"], r[f"{sp}|pair|{x} - {y_}|leaky"], r[f"{sp}|pair|{x} - {y_}|dd"] = dc, dl, dl - dc
    return r


rng = np.random.default_rng(0)
ROWS = []
for lv in ("frame", "video"):
    TOP9_CUR = TOP9[lv]
    est = stats(A0[lv], SPLITS)
    fixed, resamp = [], []
    for b in range(a.B):
        gw = np.bincount(rng.integers(0, NG, NG), minlength=NG)
        M = matrix(lv, gw)
        fixed.append(stats(M, SPLITS))
        rr = {}
        for sp, c in SPLITS.items():                               # resample generators within each side of this split
            si = np.concatenate([rng.choice(np.flatnonzero(c), c.sum()), rng.choice(np.flatnonzero(~c), (~c).sum())])
            rr.update(stats(M[si], {sp: c[si]}))
        resamp.append(rr)
        if (b + 1) % 500 == 0:
            print(lv, "boot", b + 1, flush=True)
    BF, BR = pd.DataFrame(fixed), pd.DataFrame(resamp)
    for k, e in est.items():
        f, g = BF[k].dropna().to_numpy(), BR[k].dropna().to_numpy()
        pf = float(np.clip(2 * min((f <= 0).mean(), (f >= 0).mean()), 1 / a.B, 1))
        pr = float(np.clip(2 * min((g <= 0).mean(), (g >= 0).mean()), 1 / a.B, 1))
        ROWS.append(dict(level=lv, stat=k, est=e, fixed_lo=np.percentile(f, 2.5), fixed_hi=np.percentile(f, 97.5), fixed_p=pf,
                         resamp_lo=np.percentile(g, 2.5), resamp_hi=np.percentile(g, 97.5), resamp_p=pr))
T = pd.DataFrame(ROWS)
for lv in ("frame", "video"):                                       # Holm over the 36 pairs, per split, for dd
    for sp in SPLITS:
        for col in ("fixed_p", "resamp_p"):
            m = (T.level == lv) & T.stat.str.startswith(f"{sp}|pair|") & T.stat.str.endswith("|dd") & \
                T.stat.map(lambda k: tuple(k.split("|")[2].split(" - ")) in PAIRS)
            p = T.loc[m, col].to_numpy(); o = np.argsort(p); n = len(p)
            h = np.empty(n); h[o] = np.minimum(1, np.maximum.accumulate((n - np.arange(n)) * p[o]))
            T.loc[m, col.replace("_p", "_holm")] = h
os.makedirs(OUTD, exist_ok=True)
T.to_csv(f"{OUTD}/celebdfpp_ci_stats.csv", index=False)
SETT = pd.DataFrame({"set": SETS, "family": FAMILY, "leak_v1": LEAK["v1"], "leak_v2": LEAK["v2"],
                     "v2_lo": v2["all_lo"].reindex(SETS).to_numpy(), "v2_hi": v2["all_hi"].reindex(SETS).to_numpy(),
                     "v2_perm_p": v2["all_perm_p"].reindex(SETS).to_numpy(), "v2_border": v2["border"].reindex(SETS).to_numpy(),
                     "v2_all_px": v2["all_px"].reindex(SETS).to_numpy(), "cv_groups": v2["cv_groups"].reindex(SETS).to_numpy(),
                     "clean_v1": SPLITS["leak v1"], "clean_v2": SPLITS["leak v2"]})
SETT.to_csv(f"{OUTD}/celebdfpp_ci_sets.csv", index=False)

# ---------------------------------------------------------------- report
G = T.set_index(["level", "stat"])
F = lambda x, k=1: "n/a" if pd.isna(x) else (f"{x:.{k}f}" if k >= 3 else f"{x:+.{k}f}")  # noqa: E731


def ln(lv, k, k2=1, scale=1):
    r = G.loc[(lv, k)]
    return (f"{F(r.est * scale, k2)} [{F(r.fixed_lo * scale, k2)}, {F(r.fixed_hi * scale, k2)}] / "
            f"[{F(r.resamp_lo * scale, k2)}, {F(r.resamp_hi * scale, k2)}]")


md = [f"# Celeb-DF++ (Section 5.8) with grouped probes and intervals (B = {a.B})", "",
      f"21 sets share {int((DATA[SETS[0]]['video'][1] == 0).sum())} real videos; {NG} identity groups over all sets. "
      "Intervals: 95% percentile, first [generators fixed: identities resampled jointly across sets] / second [generators also "
      "resampled within each side of the split]. AUROC points unless stated.", "",
      "## Leak per set", "", "| set | family | leak v1 | leak v2 [95% CI] | v2 perm p | clean v1 | clean v2 |", "|---|---|---|---|---|---|---|"]
for _, r in SETT.sort_values("leak_v2").iterrows():
    md.append(f"| {r.set.replace('celebdfpp_', '')} | {r.family} | {r.leak_v1:.3f} | {r.leak_v2:.3f} [{r.v2_lo:.3f}, {r.v2_hi:.3f}] | "
              f"{r.v2_perm_p:.3g} | {'clean' if r.clean_v1 else 'leaky'} | {'clean' if r.clean_v2 else 'leaky'} |")
strad = SETT[(SETT.v2_lo < 0.70) & (SETT.v2_hi >= 0.70)]
md += ["", f"Clean sets: v1 {int(SPLITS['leak v1'].sum())}, v2 {int(SPLITS['leak v2'].sum())}; label changes v1 -> v2: "
       + (", ".join(f"{r.set.replace('celebdfpp_', '')} ({'clean' if r.clean_v1 else 'leaky'} -> {'clean' if r.clean_v2 else 'leaky'})"
                    for _, r in SETT[SETT.clean_v1 != SETT.clean_v2].iterrows()) or "none")
       + f". v2 intervals that contain 0.70: {', '.join(strad.set.str.replace('celebdfpp_', '')) or 'none'}.",
       f"Agreement of the leak split with the family split (face-swap = clean): v1 {int((SPLITS['leak v1'] == SPLITS['family']).sum())} / 21, "
       f"v2 {int((SPLITS['leak v2'] == SPLITS['family']).sum())} / 21.", ""]
for lv in ("frame", "video"):
    md += [f"## {lv}-level AUROC", ""]
    for sp in SPLITS:
        md += [f"### split: {sp} (clean side = {'face-swap' if sp == 'family' else 'leak < 0.70'})", "",
               "| detector | clean mean | leaky mean | gap (leaky - clean) |", "|---|---|---|---|"]
        order = np.argsort(-A0[lv][SPLITS[sp]].mean(0))
        for j in order:
            d = DETS[j]
            md.append(f"| {d} | {ln(lv, f'{sp}|clean|{d}', 3)} | {ln(lv, f'{sp}|leaky|{d}', 3)} | {ln(lv, f'{sp}|gap|{d}')} |")
        md += ["", "Rank agreement clean vs leaky (Spearman): " + "; ".join(f"{p} {ln(lv, f'{sp}|rho|{p}', 2)}" for p in ("all22", "all24", "top9", "fam8")), "",
               "Paper's pairs (clean / leaky / leaky minus clean): "]
        for x, y_ in PAPER_PAIRS:
            k = f"{sp}|pair|{x} - {y_}"
            if f"{k}|dd" not in G.loc[lv].index:
                k = f"{sp}|pair|{y_} - {x}"; x, y_ = y_, x
            md.append(f"- {x} - {y_}: clean {ln(lv, k + '|clean')}, leaky {ln(lv, k + '|leaky')}, difference {ln(lv, k + '|dd')}")
        q = T[(T.level == lv) & T.stat.str.startswith(f"{sp}|pair|") & T.stat.str.endswith("|dd") & T.fixed_holm.notna()]
        sf, sr = q[q.fixed_holm < 0.05], q[q.resamp_holm < 0.05]
        md += ["", f"Of the 36 head-to-head pairs, Holm < 0.05 for the leaky-minus-clean difference: generators fixed {len(sf)} "
               f"({', '.join(sf.stat.str.split('|').str[2]) or 'none'}); generators resampled {len(sr)} "
               f"({', '.join(sr.stat.str.split('|').str[2]) or 'none'}).", ""]
md.append(f"Top-9 pools (fixed from v1-clean means): frame {TOP9['frame']}; video {TOP9['video']}.")
open(f"{OUTD}/celebdfpp_ci.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md[:60]))
