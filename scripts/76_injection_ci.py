"""Phase 1 (paper/AUDIT_draft_v4.md, open item of PHASE1_RESULTS.md 7): source-grouped intervals for the injection test (Section 5.6).

Point estimates are those of scripts/57_injection_analysis.py (video AUROC = mean crop score per video, seeds averaged at the AUROC
level); they are recomputed here from the saved per-crop predictions and checked against outputs/tables/injection_auroc.csv.
Interval: inside each of the four sets, resample the independent source units with replacement (`cv_group` of
src/saneclip/provenance.py: Celeb-DF / DFD identity where it can be read, else the source video, so a real video and the fakes
made from it move together). The same draw is used for all five variants and all detectors, so variant differences are paired.
The four sets are held FIXED: the intervals are conditional on these four sets (an interval over n = 4 sets is not meaningful).
p-values: two-sided bootstrap p (2 x the smaller tail share around 0, floor 1/B); Holm and Benjamini-Hochberg over the 48
detector x intervention responses.

  python scripts/76_injection_ci.py [--B 2000]
Output: outputs/tables/phase1/injection_ci.md, injection_ci.csv, injection_ci_perset.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from saneclip.provenance import annotate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=2000)
a = ap.parse_args()
OUTD = "outputs/tables/phase1"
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
SETS = ["celebdf", "dfdcp", "dfd", "dfdc"]
VARS = ["base", "real_down", "fake_down", "real_jpeg", "fake_jpeg"]
COLS = [(d, p) for d in DETS for p in DET[d]]
DCOL = {d: [i for i, (dd, _) in enumerate(COLS) if dd == d] for d in DETS}


def auc_cols(S, y, w):
    """Weighted AUROC of every column of S (weights = bootstrap multiplicities of the rows), ties counted 1/2."""
    out = np.empty(S.shape[1])
    f, r = y == 1, y == 0
    wf, wr = w[f], w[r]
    for j in range(S.shape[1]):
        sf, sr = S[f, j], S[r, j]
        o = np.argsort(sr); srs = sr[o]; cw = np.concatenate([[0], np.cumsum(wr[o])])
        lo = np.searchsorted(srs, sf, "left"); hi = np.searchsorted(srs, sf, "right")
        out[j] = (wf * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum() / (wf.sum() * wr.sum())
    return out


DATA = {}
for s in SETS:
    base_units = None
    for v in VARS:
        man = pd.read_csv(f"data/manifests/eval_inj_{s}_{v}.csv", dtype={"video_id": str, "source_video_id": str, "label": int})
        man = annotate(s, man)                       # provenance read with the parent set's rules (paths are copies)
        unit = man.drop_duplicates("eval_unit").set_index("eval_unit")
        S = []
        for d, p in COLS:
            x = pd.read_csv(f"{p}/eval/preds_inj_{s}_{v}.csv", usecols=["path", "score"]).drop_duplicates("path").set_index("path").score
            sc = pd.Series(x.reindex(man.path).to_numpy(), index=man.eval_unit.to_numpy())
            assert sc.notna().all(), (s, v, d, p)
            S.append(sc.groupby(level=0).mean())
        S = pd.concat(S, axis=1).sort_index()
        if base_units is None:
            base_units = S.index
            y = unit.label.reindex(S.index).to_numpy().astype(int)
            g = unit.cv_group.reindex(S.index).to_numpy()
            ug, ginv = np.unique(g, return_inverse=True)
            DATA[s] = dict(y=y, ginv=ginv, ng=len(ug), S={})
        assert S.index.equals(base_units), (s, v)   # the variants must hold the same videos
        DATA[s]["S"][v] = S.to_numpy(np.float64)
    print(s, "videos", len(base_units), "groups", DATA[s]["ng"], flush=True)


def all_auc(w_by_set):
    """-> array sets x variants x detectors."""
    out = np.empty((len(SETS), len(VARS), len(DETS)))
    for i, s in enumerate(SETS):
        D = DATA[s]; w = w_by_set[i]
        for k, v in enumerate(VARS):
            c = auc_cols(D["S"][v], D["y"], w)
            out[i, k] = [c[DCOL[d]].mean() for d in DETS]
    return out


A0 = all_auc([np.ones(len(DATA[s]["y"])) for s in SETS])
old = pd.read_csv("outputs/tables/injection_auroc.csv").set_index(["detector", "set", "variant"]).auroc
CHK = pd.DataFrame([dict(detector=d, set=s, variant=v, recomputed=A0[i, k, j], stored=old.get((d, s, v), np.nan))
                    for i, s in enumerate(SETS) for k, v in enumerate(VARS) for j, d in enumerate(DETS)])
CHK["diff"] = CHK.recomputed - CHK.stored
os.makedirs(OUTD, exist_ok=True)
CHK.to_csv(f"{OUTD}/injection_ci_check.csv", index=False)
knn = CHK.detector == "UnivFD kNN"
print("max |diff| UnivFD kNN (regenerated preds, CPU tie-breaking; scripts/71):", CHK[knn]["diff"].abs().max(),
      "| other detectors (scores stored at reduced precision):", CHK[~knn]["diff"].abs().max(), flush=True)
assert CHK[~knn]["diff"].abs().max() < 1e-4 and CHK[knn]["diff"].abs().max() < 2e-3

rng = np.random.default_rng(0)
BOOT = []
for b in range(a.B):
    ws = []
    for s in SETS:
        D = DATA[s]
        while True:
            cnt = np.bincount(rng.integers(0, D["ng"], D["ng"]), minlength=D["ng"])
            w = cnt[D["ginv"]].astype(float)
            if (w[D["y"] == 1].sum() > 0) and (w[D["y"] == 0].sum() > 0):
                break
        ws.append(w)
    BOOT.append(all_auc(ws))
    if (b + 1) % 250 == 0:
        print("boot", b + 1, flush=True)
BOOT = np.stack(BOOT)                                     # B x sets x variants x detectors
VI = {v: k for k, v in enumerate(VARS)}


def responses(A):
    """A: (..., sets, variants, dets) -> dict of (..., dets) statistics in AUROC points (mean over the four sets)."""
    ch = {v: (A[..., VI[v], :] - A[..., VI["base"], :]).mean(-2) * 100 for v in VARS[1:]}
    return {**{f"chg_{v}": ch[v] for v in VARS[1:]}, "base": A[..., VI["base"], :].mean(-2),
            "resp_res": (ch["fake_down"] - ch["real_down"]) / 2, "resp_jpeg": (ch["fake_jpeg"] - ch["real_jpeg"]) / 2}


def pval(v):
    B = len(v)
    return float(np.clip(2 * min((v <= 0).mean(), (v >= 0).mean()), 1 / B, 1))


E, BT = responses(A0), responses(BOOT)
rows = []
for j, d in enumerate(DETS):
    r = {"detector": d, "base": E["base"][j]}
    for k in ["chg_real_down", "chg_fake_down", "chg_real_jpeg", "chg_fake_jpeg", "resp_res", "resp_jpeg"]:
        v = BT[k][:, j]
        r[k] = E[k][j]; r[k + "_lo"], r[k + "_hi"] = np.percentile(v, [2.5, 97.5])
        if k.startswith("resp"):
            r[k + "_p"] = pval(v)
    rows.append(r)
T = pd.DataFrame(rows)


def adjust(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    holm = np.empty(m); holm[o] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    bh = np.empty(m); r = p[o] * m / np.arange(1, m + 1); bh[o] = np.minimum(1, np.minimum.accumulate(r[::-1])[::-1])
    return holm, bh


ps = np.concatenate([T.resp_res_p, T.resp_jpeg_p])
holm, bh = adjust(ps)
n = len(T)
T["resp_res_holm"], T["resp_jpeg_holm"] = holm[:n], holm[n:]
T["resp_res_bh"], T["resp_jpeg_bh"] = bh[:n], bh[n:]

# per-set responses with within-set intervals
PS = []
for i, s in enumerate(SETS):
    for j, d in enumerate(DETS):
        for kind, (f, r_) in {"resolution": ("fake_down", "real_down"), "JPEG": ("fake_jpeg", "real_jpeg")}.items():
            est = (A0[i, VI[f], j] - A0[i, VI[r_], j]) / 2 * 100
            v = (BOOT[:, i, VI[f], j] - BOOT[:, i, VI[r_], j]) / 2 * 100
            lo, hi = np.percentile(v, [2.5, 97.5])
            PS.append(dict(detector=d, set=s, intervention=kind, response=est, lo=lo, hi=hi))
PS = pd.DataFrame(PS)
os.makedirs(OUTD, exist_ok=True)
T.to_csv(f"{OUTD}/injection_ci.csv", index=False)
PS.to_csv(f"{OUTD}/injection_ci_perset.csv", index=False)

# summary claims of Section 5.6
strong = T.base >= 0.74
mabs_j = np.abs(BT["resp_jpeg"][:, strong.to_numpy()]).mean(1); mabs_r = np.abs(BT["resp_res"][:, strong.to_numpy()]).mean(1)
e_j, e_r = np.abs(T.resp_jpeg[strong]).mean(), np.abs(T.resp_res[strong]).mean()
F = lambda x: f"{x:+.1f}"  # noqa: E731
md = [f"# Injection test (Section 5.6) with source-grouped intervals (B = {a.B})", "",
      "Video AUROC; point estimates identical to outputs/tables/injection.md (checked to 1e-6). Interval: within-set bootstrap of "
      "identities / source videos, the same draw for every variant and detector; the four sets are held fixed. Response = "
      "(fake_x - real_x) / 2 in AUROC points, mean over the four sets; positive = lower quality read as 'fake'. "
      "p: two-sided bootstrap; Holm and BH over the 48 responses.", "",
      "| detector | base | response to downsizing [95% CI] | Holm p | response to JPEG [95% CI] | Holm p |", "|---|---|---|---|---|---|"]
for _, r in T.iterrows():
    md.append(f"| {r.detector} | {r.base:.3f} | {F(r.resp_res)} [{F(r.resp_res_lo)}, {F(r.resp_res_hi)}] | {r.resp_res_holm:.3g} | "
              f"{F(r.resp_jpeg)} [{F(r.resp_jpeg_lo)}, {F(r.resp_jpeg_hi)}] | {r.resp_jpeg_holm:.3g} |")
sig_j = T[T.resp_jpeg_holm < 0.05]; sig_r = T[T.resp_res_holm < 0.05]
md += ["", f"Responses with Holm p < 0.05: JPEG {len(sig_j)} of {n} ({len(sig_j[sig_j.resp_jpeg > 0])} read compression as 'fake', "
       f"{len(sig_j[sig_j.resp_jpeg < 0])} as 'real'); downsizing {len(sig_r)} of {n}.",
       "JPEG, 'real' direction (Holm < 0.05): " + ", ".join(sig_j[sig_j.resp_jpeg < 0].detector),
       "JPEG, 'fake' direction (Holm < 0.05): " + ", ".join(sig_j[sig_j.resp_jpeg > 0].detector),
       "Downsizing (Holm < 0.05): " + ", ".join(f"{r.detector} ({F(r.resp_res)})" for _, r in sig_r.iterrows()),
       "", f"Detectors with base AUROC >= 0.74: {int(strong.sum())}. Mean |response|: JPEG {e_j:.1f} "
       f"[{np.percentile(mabs_j, 2.5):.1f}, {np.percentile(mabs_j, 97.5):.1f}], downsizing {e_r:.1f} "
       f"[{np.percentile(mabs_r, 2.5):.1f}, {np.percentile(mabs_r, 97.5):.1f}] (|.| of a bootstrap mean is biased upwards near 0; "
       "read as a description).", ""]
cnt = PS.assign(excl=(PS.lo > 0) | (PS.hi < 0), big=PS.response.abs() >= 5).groupby(["detector", "intervention"]).agg(
    sets_ci_excl_0=("excl", "sum"), same_sign=("response", lambda x: int(max((x > 0).sum(), (x < 0).sum()))))
md += ["Per set: number of the four sets whose own interval excludes 0 (the per-set table is injection_ci_perset.csv).", "",
       "| detector | downsizing: sets with CI excl. 0 | JPEG: sets with CI excl. 0 |", "|---|---|---|"]
for d in DETS:
    md.append(f"| {d} | {int(cnt.loc[(d, 'resolution'), 'sets_ci_excl_0'])} / 4 | {int(cnt.loc[(d, 'JPEG'), 'sets_ci_excl_0'])} / 4 |")
open(f"{OUTD}/injection_ci.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
