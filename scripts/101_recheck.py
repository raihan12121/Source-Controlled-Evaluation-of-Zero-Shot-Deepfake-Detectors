"""Independent re-check of headline numbers in paper/PHASE1_RESULTS.md .. PHASE4_RESULTS.md.

Each check recomputes a number from the lowest-level output available (per-crop predictions, per-cell CSVs) with code written
here, not by re-running the phase scripts, and compares it with the value stated in the report.
  python scripts/101_recheck.py      -> outputs/tables/recheck.csv (and printed)
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import roc_auc_score

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
T1, T2, T3, T4 = "outputs/tables/phase1", "outputs/tables/phase2", "outputs/tables/phase3", "outputs/tables/phase4"
rows = []


def chk(phase, claim, stated, got, tol=0.0):
    if isinstance(stated, (int, float)) and isinstance(got, (int, float, np.floating, np.integer)):
        ok = abs(float(got) - float(stated)) <= tol + 1e-9
        got = round(float(got), 4)
    else:
        ok = stated == got
    rows.append(dict(phase=phase, claim=claim, stated=stated, recomputed=got, ok=ok))


def vauc(df):
    v = df.groupby("video_id").agg(y=("label", "first"), s=("score", "mean"))
    return roc_auc_score(v.y, v.s)


# ---------------- Phase 1 ----------------
L2 = pd.read_csv(f"{T1}/leak_probes_v2.csv").set_index("set")
L1 = pd.read_csv("outputs/E1_source_only/leak_probes.csv").set_index("set")
for s, v in {"celebdf": 0.61, "df40_sadtalker": 0.67, "df40_wav2lip": 0.74, "df40_simswap": 0.76, "df40_deepfacelab": 0.72}.items():
    chk(1, f"leak v2 all, {s}", v, L2.loc[s, "all"], 0.005)
for s, v in {"celebdf": 0.48, "df40_sadtalker": 0.82, "df40_wav2lip": 0.85, "df40_simswap": 0.84, "df40_deepfacelab": 0.69}.items():
    chk(1, f"leak Table 1 all, {s}", v, L1.loc[s, "all"], 0.005)
M1 = pd.read_csv(f"{T1}/auroc_matrix_v1.csv", index_col=0).drop(columns=["leak", "cluster", "family"], errors="ignore")
SETS30 = list(M1.index)
chk(1, "number of test sets", 30, len(SETS30))
l2, l1 = L2["all"].reindex(SETS30), L1["all"].reindex(SETS30)
chk(1, "clean set v2 (<0.70)", "celebdf,df40_fsgan,df40_sadtalker,dfd,dfdc,dfdcp", ",".join(sorted(l2[l2 < 0.7].index)))
chk(1, "clean set Table 1 (<0.70)", "celebdf,df40_deepfacelab,df40_fsgan,dfd,dfdc,dfdcp", ",".join(sorted(l1[l1 < 0.7].index)))
chk(1, "sets >= 0.70, v2", 24, int((l2 >= 0.7).sum()))
chk(1, "sets >= 0.70, Table 1", 24, int((l1 >= 0.7).sum()))
chk(1, "sets >= 0.85, v2", 16, int((l2 >= 0.85).sum()))
chk(1, "sets >= 0.85, Table 1", 16, int((l1 >= 0.85).sum()))
chk(1, "DFDCP permutation p", 0.10, L2.loc["dfdcp", "all_perm_p"], 0.005)
st = L2.loc[SETS30]
chk(1, "CI straddles 0.70: dfdc,deepfacelab,sadtalker,fsgan", "df40_deepfacelab,df40_fsgan,df40_sadtalker,dfdc",
    ",".join(sorted(st[(st.all_lo < 0.7) & (st.all_hi > 0.7)].index)))
# one AUROC cell recomputed from raw predictions
a3 = [vauc(pd.read_csv(f"outputs/E0/{d}/eval/preds_celebdf.csv", dtype={"video_id": str}).drop_duplicates("path"))
      for d in ("L14_paired_90ep_seed0", "L14_A1_90ep_seed1", "L14_A1_90ep_seed2")]
chk(1, "AUROC matrix cell L14 A1 / celebdf = mean of 3 seeds from raw preds", M1.loc["celebdf", "L14 A1"], np.mean(a3), 0.0005)
# rank agreement, all 24 detectors
for tag, M, L, stated in (("Table 1", M1, l1, 0.83), ("v2", pd.read_csv(f"{T1}/auroc_matrix_v2.csv", index_col=0).drop(columns=["leak", "cluster", "family"], errors="ignore"), l2, 0.83)):
    c = L.reindex(M.index) < 0.7
    chk(1, f"rank agreement all 24 ({tag})", stated, spearmanr(M[c.values].mean(), M[~c.values].mean())[0], 0.005)
top9 = ["L14 A1", "L14 A2 recon", "B16 A1 (90ep)", "B16 A1 (12ep)", "B16 A2 (12ep)", "B16 A2f (12ep)", "Effort", "Forensics Adapter", "UnivFD linear"]
c = l1.reindex(M1.index) < 0.7
chk(1, "rank agreement paper top 9 (Table 1)", 0.27, spearmanr(M1.loc[c.values, top9].mean(), M1.loc[~c.values, top9].mean())[0], 0.005)
for tag, stated in (("v1", (12, 18, 5, 11, 3)), ("v2", (12, 15, 5, 9, 2))):
    H = pd.read_csv(f"{T1}/head_to_head_{tag}.csv")
    got = (int(H.flip.sum()), int((H.p < .05).sum()), int((H.holm < .05).sum()), int((H.bh < .05).sum()), int((H.flip & (H.holm < .05)).sum()))
    chk(1, f"head-to-head flips/p/Holm/BH/flip&Holm ({tag})", str(stated), str(got))
C = pd.read_csv(f"{T1}/counterfactual_cells.csv")
pm = C[C.variant == "pair-min"]
chg = pm.groupby("method").set_changed.first()
chk(1, "pair-min: methods pixel-identical", 17, int((~chg.astype(bool)).sum()))
pc = pm[pm.set_changed.astype(bool)]
chk(1, "pair-min changed methods: mean |change| (points)", 1.7, pc.change.abs().mean(), 0.05)   # change is stored in points
big = C.assign(a=C.change.abs()).sort_values("a", ascending=False).iloc[0]
chk(1, "largest single counterfactual change", "UnivFD linear / MidJourney", f"{big.detector} / {big.method}")
I = pd.read_csv(f"{T1}/injection_ci.csv")
hcols = [c for c in I.columns if "jpeg" in c and c.endswith("holm")]
if hcols:
    chk(1, "injection JPEG responses surviving Holm", 23, int((I[hcols[0]] < .05).sum()))
rc = [c for c in I.columns if c.startswith("resp_jpeg") and c in ("resp_jpeg",)]
if rc:
    chk(1, "mean |JPEG response|, base >= 0.74 (18 detectors)", 11.2, (I[I.base >= 0.74].resp_jpeg.abs() * (100 if I.resp_jpeg.abs().max() < 1 else 1)).mean(), 0.05)
    chk(1, "detectors with base >= 0.74", 18, int((I.base >= 0.74).sum()))
W = pd.read_csv(f"{T1}/per_set_auroc_ci.csv").assign(w=lambda d: 100 * (d.hi - d.lo)).groupby("set").w.median()
for s, v in {"df40_heygen": 19.0, "df40_deepfacelab": 16.2, "wild": 12.5, "dfdcp": 11.5, "celebdf": 9.5}.items():
    chk(1, f"median per-set CI width, {s}", v, W[s], 0.05)

# ---------------- Phase 2 ----------------
d = (L2["all"] - L2["all_px"]).abs()
chk(2, "dropping file size: mean |change| over 53 sets", 0.007, d.mean(), 0.0005)
chk(2, "dropping file size: number of sets", 53, int(d.notna().sum()))
chk(2, "dropping file size: largest set", "df40_DiT", d.idxmax())
chk(2, "dropping file size: largest change", 0.054, d.max(), 0.0005)
dfdc = pd.read_csv("data/manifests/eval_dfdc.csv", dtype=str)
vid = dfdc.video_id.fillna(dfdc.source_video_id) if dfdc.video_id.isna().all() else dfdc.video_id
chk(2, "DFDC videos", 2238, int(dfdc.path.str.split("/").str[-2].nunique()))

def real_names(f, prefix):
    m = pd.read_csv(f, dtype=str)
    m = m[m.label == "0"]
    return set(m.path.str.split("/").str[-2].str.replace(prefix, "", regex=False))
cd = real_names("data/manifests/eval_celebdf.csv", "celebdf_")
cpp_r = real_names("data/manifests/eval_celebdfpp.csv", "celebdfpp_")
chk(2, "Celeb-DF test real videos", 176, len(cd))
chk(2, "Celeb-DF++ real videos", 173, len(cpp_r))
chk(2, "Celeb-DF test reals shared with Celeb-DF++ reals", 173, len(cd & cpp_r))

# ---------------- Phase 3 ----------------
O = pd.read_csv(f"{T3}/official_preprocessing.csv").set_index("detector")
sbi = O.loc["sbi_ffc23"]
chk(3, "SBI Celeb-DF harness video AUROC", 0.850, sbi.harness_video, 0.0005)
chk(3, "SBI Celeb-DF official video AUROC", 0.928, sbi.official_video, 0.0005)
g = 100 * O.official_minus_harness_video if O.official_minus_harness_video.abs().max() < 1 else O.official_minus_harness_video
chk(3, "official - harness on Celeb-DF, median (points)", 2.3, g.median(), 0.05)
chk(3, "official - harness on Celeb-DF, min (points)", 0.5, g.min(), 0.05)
chk(3, "official - harness on Celeb-DF, max (points)", 11.4, g.max(), 0.05)
A = pd.read_csv(f"{T3}/official_all.csv")
A = A.assign(dp=100 * A["diff"] if A["diff"].abs().max() < 1.5 else A["diff"])
oth = A[(A.set != "celebdf") & ~A.set.str.startswith("celebdfpp_")]
chk(3, "SBI official - harness, mean over 29 other sets", -1.1, oth[oth.detector == "SBI"].dp.mean(), 0.05)
chk(3, "non-SBI official - harness, mean over 29 other sets", 0.7, oth[oth.detector != "SBI"].dp.mean(), 0.05)
cpp = A[A.set.str.startswith("celebdfpp_")]
chk(3, "non-SBI official - harness, mean over Celeb-DF++", 1.9, cpp[cpp.detector != "SBI"].dp.mean(), 0.05)
chk(3, "number of 'other' sets", 29, int(oth.set.nunique()))
sb = oth[oth.detector == "SBI"].dp
chk(3, "SBI official - harness range over 29 other sets", "-12.8 to +6.6", f"{sb.min():+.1f} to {sb.max():+.1f}".replace("+-", "-"))
sp = cpp[cpp.detector == "SBI"].assign(fam=lambda d: d.set.str.split("_", n=1).str[1].isin(["BlendFace", "GHOST", "HifiFace", "InSwapper", "MobileFaceSwap", "SimSwap", "UniFace"]))
chk(3, "SBI Celeb-DF++: face-swap sets up / reenactment sets down / min", "6 of 7 / 14 of 14 / -29.8",
    f"{int((sp[sp.fam].dp > 0).sum())} of {int(sp.fam.sum())} / {int((sp[~sp.fam].dp < 0).sum())} of {int((~sp.fam).sum())} / {sp.dp.min():.1f}")
ci = O.official_minus_harness_ci.str.strip('"[]').str.split(",", expand=True).astype(float)
chk(3, "Celeb-DF official crop: CI excludes 0 (of 16)", "10 of 16", f"{int(((ci[0] > 0) | (ci[1] < 0)).sum())} of {len(ci)}")
FV = pd.read_csv(f"{T3}/frame_vs_video.csv")
chk(3, "video - frame AUROC, mean over the 19 video sets (points)", 2.7, FV[~FV.image_set].diff_points.mean(), 0.05)
chk(3, "video - frame AUROC, mean over all 720 cells (points)", 1.7, FV.diff_points.mean(), 0.05)
chk(3, "frame vs video detector ranking Spearman", 0.993, spearmanr(FV.groupby("detector").frame.mean(), FV.groupby("detector").video.mean())[0], 0.0005)
MD = pd.read_csv(f"{T3}/matching_diagnostics.csv")
chk(3, "sets keeping >= 10 of 38 features with |SMD| > 0.1", "17 of 30", f"{int((MD.n_smd_match_gt01_after >= 10).sum())} of {len(MD)}")
CA = pd.read_csv(f"{T3}/matching_caliper.csv")
k = CA.groupby("set").kept_fake.agg(lambda x: x.max() - x.min())
chk(3, "caliper 0.1/0.2/0.5: max range of kept share (points)", 2.2, 100 * k.max(), 0.05)
P3 = pd.read_csv(f"{T3}/matching_probe_check.csv")
nullcol = "logreg_all46_null_p95"
chk(3, "logistic probe separates matched sets (of 26)", "22 of 26", f"{int((P3.logreg_all46 > P3[nullcol]).sum())} of {len(P3)}")

# ---------------- Phase 4 ----------------
E1 = pd.read_csv(f"{T4}/e1_real_control.csv").set_index("set")
chk(4, "E1 DaGAN control", 0.802, E1.loc["celebdfpp_DaGAN", "control_all"], 0.0005)
chk(4, "E1 AniTalker control / real-vs-fake", "0.748/0.571", f"{E1.loc['celebdfpp_AniTalker', 'control_all']:.3f}/{E1.loc['celebdfpp_AniTalker', 'realfake_all']:.3f}")
sq = E1[[i.startswith("celebdfpp_") for i in E1.index]]
sq = sq.loc[[i for i in sq.index if i.split("_", 1)[1] in ("AniTalker", "DaGAN", "EDTalk", "EchoMimic", "FLOAT", "FSRT", "HyperReenact", "IP_LAP", "LIA", "MCNET", "Real3DPortrait", "TPSMM")]]
chk(4, "E1 square sets: control range", "0.736-0.873", f"{sq.control_all.min():.3f}-{sq.control_all.max():.3f}")
chk(4, "E1 control null95 range", "0.51-0.54", f"{E1.control_all_null95.min():.2f}-{E1.control_all_null95.max():.2f}")
chk(4, "E1 largest drop without file size", 0.039, (E1.control_all - E1.control_all_px).max(), 0.002)
E2 = pd.read_csv(f"{T4}/e2_matched_auroc.csv")
O61 = pd.read_csv("outputs/tables/matched_eval_auroc.csv")
J = E2.assign(c=100 * (E2.auroc_matched - E2.auroc_sample)).merge(O61.assign(c=100 * (O61.auroc_matched - O61.auroc_sample))[["set", "detector", "c"]], on=["set", "detector"], suffixes=("", "_v"))
chk(4, "E2 cells", 572, len(J))
chk(4, "E2 correlation of changes", 0.930, J.c.corr(J.c_v), 0.0005)
chk(4, "E2 mean |change| identity / video", "2.29/2.52", f"{J.c.abs().mean():.2f}/{J.c_v.abs().mean():.2f}")
chk(4, "E2 matched ranking Kendall tau", 0.957, kendalltau(E2.groupby("detector").auroc_matched.mean(), O61[O61.set.isin(E2.set)].groupby("detector").auroc_matched.mean())[0], 0.0005)
E3 = pd.read_csv(f"{T4}/e3_dose.csv")
s3 = E3[E3.dose.isin(["jpeg:40", "down:0.33"])]
for arm, n, m in (("reals", 170, 9.1), ("fakes", 162, 9.6), ("both", 138, 5.7)):
    t = s3[s3.arm == arm]
    chk(4, f"E3 strongest dose, {arm}: CI excl. 0 (of 192)", n, int(((t.lo > 0) | (t.hi < 0)).sum()))
    chk(4, f"E3 strongest dose, {arm}: mean |d|", m, t.d.abs().mean(), 0.05)
jf = E3[(E3.kind == "jpeg") & (E3.arm == "fakes")].groupby(["detector", "level"]).d.mean().reset_index()
mono = jf.groupby("detector").apply(lambda g: spearmanr(-g.level, g.d)[0])
chk(4, "E3 JPEG fakes arm |Spearman| = 1 (of 24)", 15, int((mono.abs() > 0.999).sum()))
E4 = pd.read_csv(f"{T4}/e4_views.csv")
cl = E4.leak_all < 0.7
chk(4, "E4 border mean / clean / leaky", "-2.9/-1.7/-3.2", f"{E4.d_border_const.mean():.1f}/{E4[cl].d_border_const.mean():.1f}/{E4[~cl].d_border_const.mean():.1f}")
chk(4, "E4 center mean / clean / leaky", "-1.0/-0.5/-1.2", f"{E4.d_center.mean():.1f}/{E4[cl].d_center.mean():.1f}/{E4[~cl].d_center.mean():.1f}")
gs = E4.groupby("set")[["leak_border", "d_border_const", "d_center"]].mean()
chk(4, "E4 set-level Spearman border view vs border leak", -0.29, spearmanr(gs.leak_border, gs.d_border_const)[0], 0.005)
chk(4, "E4 DFDC border change", -2.4, gs.loc["dfdc", "d_border_const"], 0.05)
CNN = ["Xception (DFB-ckpt)"] + [d for d in E4.detector.unique() if d.startswith("DFB")]
h = E4[E4.detector.isin(CNN)].groupby("set")[["leak_border", "d_border_const"]].mean()
chk(4, "E4 CNN detectors", 13, len(CNN))
chk(4, "E4 CNN-mean Spearman", -0.53, spearmanr(h.leak_border, h.d_border_const)[0], 0.005)
# raw check: one view AUROC from raw view predictions, grouped by the eval video_id
P = pd.read_csv("outputs/phase4/e4/pool.csv", dtype=str)
full = pd.read_csv("outputs/E0/L14_paired_90ep_seed0/eval/preds_dfdc.csv", dtype={"video_id": str}).drop_duplicates("path")
full = full[full.path.isin(P[P.set == "dfdc"].path)]
vw = pd.read_csv("outputs/phase4/e4/border_const/L14_paired_90ep_seed0/preds_e4pool.csv").drop_duplicates("path")
x = full[["path", "video_id", "label"]].merge(vw[["path", "score"]], on="path")
r = E4[(E4.detector == "L14 A1") & (E4.set == "dfdc")].iloc[0]
chk(4, "E4 L14 A1 / DFDC border view AUROC from raw preds", round(r.border_const, 4), vauc(x), 0.0005)
chk(4, "E4 L14 A1 / DFDC full AUROC from raw preds", round(r.full, 4), vauc(full), 0.0005)
E5 = pd.read_csv(f"{T4}/e5_within_family.csv")
print(E5.head(3).to_string())
E6 = pd.read_csv(f"{T4}/e6_recon_crossed.csv")
mm = E6.groupby("model")[["recon_sd15", "recon_sdxl", "recon_vq", "synthesis", "editing", "face-swap clean 4"]].mean()
a1 = mm.loc["A1 (no recon)"]
for mdl, vals in (("A2 sd15 negatives", (7.0, -5.7, 6.6, 2.6, 11.7, -1.5)), ("A2 vq negatives", (-4.9, -2.0, 19.3, 3.8, 5.8, -1.0))):
    got = tuple(float(round(100 * (mm.loc[mdl] - a1)[k], 1)) for k in mm.columns)
    chk(4, f"E6 differences to A1, {mdl}", str(vals), str(got))
chk(4, "E6 seeds per variant", "3,3,3", ",".join(str(n) for n in E6.groupby("model").seed.nunique()))

R = pd.DataFrame(rows)
os.makedirs("outputs/tables", exist_ok=True)
R.to_csv("outputs/tables/recheck.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 70)
print(R.to_string())
print(f"\n{int(R.ok.sum())} of {len(R)} checks agree")
