"""Phase 8: build paper/draft_v5.html.

Every table is generated from the output CSVs named in its caption, so table numbers cannot drift from the files. Numbers quoted
in the prose come from paper/PHASE1_RESULTS.md .. PHASE7_RESULTS.md (re-checked in paper/RECHECK_PHASE1_4.md); each paragraph
names its source table or script. Open items are marked [TO DO] in the text.
  python scripts/102_make_draft_v5.py      -> paper/draft_v5.html
"""
import html
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
T1, T4 = "outputs/tables/phase1", "outputs/tables/phase4"
TITLE = ("Low-Level Separability in Face-Deepfake Test Sets: an Audit, a Real-vs-Real Control, and "
         "Separability-Controlled Re-evaluation of 24 Detectors")

NICE = {"celebdf": "Celeb-DF", "dfdcp": "DFDCP", "dfdc": "DFDC", "dfd": "DFD", "wild": "WildDeepfake",
        "deepspeak": "DeepSpeak v2 (subset)", "ffpp_test": "FF++ test"}
DF40N = {"CollabDiff": "CollabDiff", "DiT": "DiT", "MidJourney": "MidJourney", "SiT": "SiT", "StyleGAN3": "StyleGAN3",
         "StyleGANXL": "StyleGAN-XL", "blendface": "BlendFace", "deepfacelab": "DeepFaceLab", "e4e": "e4e",
         "facedancer": "FaceDancer", "fomm": "FOMM", "fsgan": "FSGAN", "heygen": "HeyGen", "inswap": "InSwapper", "lia": "LIA",
         "pixart": "PixArt-α", "sadtalker": "SadTalker", "sd2.1": "SD 2.1", "simswap": "SimSwap", "styleclip": "StyleCLIP",
         "tpsm": "TPSM", "uniface": "UniFace", "wav2lip": "Wav2Lip", "whichfaceisreal": "WhichFaceIsReal"}


def nice(s):
    if s.startswith("df40_"):
        return "DF40 " + DF40N.get(s[5:], s[5:])
    if s.startswith("celebdfpp_"):
        return s[10:].replace("_", "-")
    return NICE.get(s, s)


def f3(x):
    return "–" if pd.isna(x) else f"{x:.3f}"


def f2(x):
    return "–" if pd.isna(x) else f"{x:.2f}"


def sg(x, d=1):
    return "–" if pd.isna(x) else f"{x:+.{d}f}".replace("-", "−")


def fp(p):
    return "p < 0.001" if p < 0.001 else f"p {p:.3f}"


# display names for detectors and source clusters (the CSVs keep the internal ids)
DETN = {"L14 A1": "ViT-L/14 A1", "L14 A2 recon": "ViT-L/14 A2", "B16 A1 (90ep)": "ViT-B/16 A1 (90 ep)",
        "B16 A1 (12ep)": "ViT-B/16 A1 (12 ep)", "B16 A2 (12ep)": "ViT-B/16 A2 (12 ep)", "B16 A2f (12ep)": "ViT-B/16 A2f (12 ep)",
        "UnivFD linear": "UnivFD-linear", "UnivFD kNN": "UnivFD-kNN", "Xception (DFB-ckpt)": "Xception",
        "DFB ucf": "UCF", "DFB srm": "SRM", "DFB spsl": "SPSL", "DFB f3net": "F3Net", "DFB core": "CORE", "DFB recce": "RECCE",
        "DFB effnb4": "EfficientNet-B4", "DFB capsule": "Capsule", "DFB ffd": "FFD", "DFB cnnaug": "CNN-Aug", "DFB meso4": "Meso4",
        "DFB meso4incep": "Meso4-Inception"}
CLUN = {"celebdf_pool": "Celeb-DF", "celeba_like": "CelebA-like", "dfdcp": "DFDCP", "dfdc": "DFDC", "dfd": "DFD", "wild": "WildDeepfake",
        "deepspeak": "DeepSpeak", "ffpp": "FF++", "df40_deepfacelab": "DF40 DeepFaceLab", "df40_heygen": "DF40 HeyGen",
        "df40_MidJourney": "DF40 MidJourney", "df40_whichfaceisreal": "DF40 WhichFaceIsReal"}


def dn(d):
    return DETN.get(d, d)


def table(header, rows, caption, note=""):
    h = "".join(f"<th>{html.escape(str(c))}</th>" for c in header)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    n = f"<p class='note'>{note}</p>" if note else ""
    keep = " keep" if len(rows) < 30 else ""
    return f"<div class='tbl{keep}'><p class='cap'>{caption}</p><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>{n}</div>"


# ------------------------------------------------------------------ data
M1 = pd.read_csv(f"{T1}/auroc_matrix_v1.csv", index_col=0)
FAM, CLU = M1["family"], M1["cluster"]
M = M1.drop(columns=["leak", "cluster", "family"])
DETS = list(M.columns)
L2 = pd.read_csv(f"{T1}/leak_probes_v2.csv").set_index("set")
L1 = pd.read_csv("outputs/E1_source_only/leak_probes.csv").set_index("set")
E1 = pd.read_csv(f"{T4}/e1_real_control.csv").set_index("set")
CPP = pd.read_csv(f"{T1}/celebdfpp_ci_sets.csv").set_index("set")
E3 = pd.read_csv(f"{T4}/e3_dose.csv")
E4 = pd.read_csv(f"{T4}/e4_views.csv")
E6 = pd.read_csv(f"{T4}/e6_recon_crossed.csv")
MS = pd.read_csv(f"{T1}/matched_ci_stats.csv").set_index("stat")
# intervals of the reported statistic (mean over the 5 repeats); scripts/106_ci_same_statistic.py (audit A4)
_CIP = pd.read_csv("outputs/tables/phase8/ci_same_statistic_probe.csv").set_index("set")
_CIC = pd.read_csv("outputs/tables/phase8/ci_same_statistic_control.csv").set_index("set")
assert (abs(_CIP.est - _CIP.stored_est) < 1e-3).all() and (abs(_CIC.est - _CIC.stored_est) < 1e-3).all()
L2.loc[_CIP.index, "all_lo"], L2.loc[_CIP.index, "all_hi"] = _CIP.lo, _CIP.hi
E1.loc[_CIC.index, "control_all_lo"], E1.loc[_CIC.index, "control_all_hi"] = _CIC.lo, _CIC.hi
CPP["v2_lo"], CPP["v2_hi"] = _CIP.lo.reindex(CPP.index), _CIP.hi.reindex(CPP.index)
STRAD = [s for s in M.index if L2.loc[s, "all_lo"] < 0.70 < L2.loc[s, "all_hi"]]
STRAD_CPP = [s for s in CPP.index if CPP.loc[s, "v2_lo"] < 0.70 < CPP.loc[s, "v2_hi"]]
NUMW = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}

DOC = {"df40_CollabDiff", "df40_styleclip", "df40_MidJourney", "df40_whichfaceisreal", "df40_e4e", "df40_pixart", "df40_sd2.1", "df40_heygen"}
E1MAP = {"df40_heygen": "df40_heygen", "df40_MidJourney": "df40_MidJourney", "df40_whichfaceisreal": "df40_whichfaceisreal",
         "df40_CollabDiff": "df40_CollabDiff", "df40_pixart": "df40_pixart", "df40_sd2.1": "df40_sd2.1", "df40_e4e": "df40_e4e_q90",
         "df40_styleclip": "df40_styleclip_q90", "celebdf": "celebdf"}


def e1share(r):
    return (r.control_all - 0.5) / (r.realfake_all - 0.5)


# ------------------------------------------------------------------ Table 1: separability of the 30 sets
rows = []
for s in M.index:
    r = L2.loc[s]
    ev = []
    if s in DOC:
        ev.append("source size/format differ")
    if s in E1MAP:
        e = E1.loc[E1MAP[s]]
        tag = "approx." if s.startswith("df40_") else "faithful"
        ev.append(f"processing-only control {e.control_all:.2f} ({tag}; {100 * e1share(e):.0f}% of real-vs-fake)")
    straddle = s in STRAD
    rows.append([nice(s), FAM[s], CLUN.get(CLU[s], CLU[s]), f"{f3(r['all'])} [{f3(r.all_lo)}, {f3(r.all_hi)}]" + (" *" if straddle else ""),
                 f3(r.border), f3(L1.loc[s, "all"]) if s in L1.index else "–", f2(r.all_perm_p), "; ".join(ev) or "–"])
rows.sort(key=lambda x: float(x[3].split()[0]))
TAB1 = table(["test set", "family", "source cluster", "separability, all 46 features [95% CI]", "outer-band features",
              "video-grouped probe", "perm. p", "construction evidence"], rows,
             "Table 1. Low-level separability of the 30 test sets (AUROC of the source-only probe; 0.5 = not separable).",
             "Identity-grouped 5-fold CV; the estimate is the mean AUROC over 5 repeats, and the 95% CI is a bootstrap of that same "
             "mean over CV groups (B = 500); 50-permutation null (p floor 0.02). "
             "* CI contains 0.70. Video-grouped probe = the same probe with folds grouped by source video instead of identity. "
             "Construction evidence: native size or format of the real "
             "and fake sources differ (Table S2); processing-only control = Section 4.3; 'approx.' = simulated from our 224 crops because the DF40 originals were "
             "not available; the share is (control − 0.5) / (real-vs-fake − 0.5) on the same probe.")

# ------------------------------------------------------------------ Table 2: Celeb-DF++ with the real-vs-real control
rows = []
for s in CPP.index:
    c = CPP.loc[s]
    e = E1.loc[s] if s in E1.index else None
    assert e is None or abs(e.realfake_all - c.leak_v2) < 1e-3, s   # the share uses the separability column
    rows.append([nice(s), c.family, f"{f3(c.leak_v2)} [{f3(c.v2_lo)}, {f3(c.v2_hi)}]",
                 "–" if e is None else f"{f3(e.control_all)} [{f3(e.control_all_lo)}, {f3(e.control_all_hi)}]",
                 "–" if e is None else f"{100 * e1share(e):.0f}%"])
rows.sort(key=lambda x: (x[1], x[0]))
TAB2 = table(["generator", "family", "separability (grouped probe) [95% CI]", "processing-only control [95% CI]",
              "share reproduced by processing"], rows,
             "Table 2. Celeb-DF++: separability of each generator's test set and the same-pipeline real-vs-real control.",
             "Control: Celeb-DF++ real videos re-encoded with the median codec, frame size and bitrate of the set's fakes "
             "(square outputs padded, cropped and scaled first), cropped with the same detector, and probed against their originals; "
             "grouped by video, 20 within-pair label swaps (null 0.51–0.54 everywhere). Both columns: mean AUROC over 5 repeats, "
             "with a bootstrap of that mean over CV groups (B = 500). Share = (control − 0.5) / (separability − 0.5). "
             "The share is unstable where the separability is near 0.5 and can exceed 100%: the control compares the same frames, so it "
             "is a cleaner contrast than real-vs-fake.")

# ------------------------------------------------------------------ Table 3: one-class degradation (E3)
G = E3.groupby(["detector", "dose", "arm"], sort=False).d.mean().unstack("arm")
base = E3.groupby("detector", sort=False).base.mean()
rows = []
for d in E3.detector.unique():
    j, w = G.loc[(d, "jpeg:40")], G.loc[(d, "down:0.33")]
    rows.append([dn(d), f3(base[d])] + [sg(j[a]) for a in ("reals", "fakes", "both")] + [sg(w[a]) for a in ("reals", "fakes", "both")])
TAB3 = table(["detector", "base AUROC", "JPEG 40: reals only", "fakes only", "both", "downscale ×0.33: reals only", "fakes only", "both"],
             rows, "Table 3. One-class degradation of four low-separability sets: change of video AUROC (points) at the strongest doses.",
             "Mean over Celeb-DF, DFDCP, DFD and DFDC (150 real + 150 fake videos each, 4 frames per video, 4,753 crops); degradation "
             "applied to the 224 crop. Per-set values with paired video-bootstrap CIs (B = 500) and all doses (JPEG 95/85/75/60/40, "
             "downscale 0.75/0.5/0.33) are in the released tables.")

# ------------------------------------------------------------------ Table 4: border-masked and face-only views (E4)
rows = []
for d, g in E4.groupby("detector", sort=False):
    rs, p = spearmanr(g.leak_border, g.d_border_const)
    rows.append([dn(d), f3(g.full.mean()), sg(g.d_border_const.mean()), sg(g.d_center.mean()), f"{sg(rs, 2)} ({fp(p)})"])
TAB4 = table(["detector", "full crop", "context masked", "face only", "Spearman(change when masked, outer-band separability)"], rows,
             "Table 4. Detectors with the context outside the face box removed: change of video AUROC (points), mean over 30 sets.",
             "Context masked: the outer 11.5% band of the crop (outside the face box of the 1.3× crop) set to the CLIP mean colour; face "
             "only: that band cropped away and the face resized back to 224 (bicubic). Same frames as the full-crop baseline, at most "
             "500 per class per set, video AUROC grouped by the evaluation video ID. "
             "Correlation over the 30 sets with the outer-band separability of Table 1 (20% band); "
             "p-values are not adjusted and the sets are not independent.")

# ------------------------------------------------------------------ Table 5: matched re-scoring
rows = []
for d in DETS:
    k = f"video|change|{d}"
    if k in MS.index:
        r = MS.loc[k]
        rows.append([dn(d), f"{sg(r.est, 2)} [{sg(r.lo, 2)}, {sg(r.hi, 2)}]"])
TAB5 = table(["detector", "change of video AUROC, matched − unmatched (points) [95% CI]"], rows,
             "Table 5. Re-scoring on propensity-matched samples of the 21 separability-controlled sets.",
             "Two-stage BCa bootstrap (clusters, then source units), B = 2,000.")

# ------------------------------------------------------------------ Table 6: crossed reconstruction autoencoders (E6)
cols = ["recon_sd15", "recon_sdxl", "recon_vq", "synthesis", "editing", "face-swap clean 4"]
rows = []
for m, g in E6.groupby("model", sort=False):
    rows.append([{"A1 (no recon)": "A1 (none)", "A2 sd15 negatives": "A2, SD-1.5 negatives", "A2 vq negatives": "A2, VQ-f4 negatives"}.get(m, m)] + [f"{g[c].mean():.3f} [{g[c].min():.3f}, {g[c].max():.3f}]" for c in cols])
TAB6 = table(["training negatives", "SD-1.5 recon.", "SDXL recon.", "VQ-f4 recon.", "DF40 synthesis", "DF40 editing", "4 face-swap sets"], rows,
             "Table 6. Reconstruction negatives from two autoencoder families, crossed (ViT-B/16, 12 epochs; video AUROC, mean over 3 seeds [min, max]).",
             "Reconstruction test sets: 6,000 held-out FFHQ [Karras et al. 2019] faces and their reconstruction by each autoencoder, at 224×224 px. Seeds are not paired across rows; "
             "the spread of the A1 seeds is the noise floor.")

# ------------------------------------------------------------------ Supplement S1: AUROC matrix
half = [DETS[:12], DETS[12:]]
S1 = ""
for i, ds in enumerate(half):
    rows = [[nice(s)] + [f"{M.loc[s, d]:.3f}" for d in ds] for s in M.index]
    S1 += table(["set"] + [dn(d) for d in ds], rows, f"Table S1{'ab'[i]}. Video AUROC of every detector on every test set ({'first' if i == 0 else 'second'} 12 detectors).",
                "Mean over seeds where a detector has three. Per-set 95% CIs are in the released tables." if i == 1 else "")

SHA = pd.read_csv("outputs/tables/phase7_sha256.txt", sep=r"\s+\*?", engine="python", header=None, names=["sha", "file"]).dropna()
SHA = SHA[SHA.sha.str.len() == 64]
S5 = table(["file", "SHA-256"], [[f"<code>{html.escape(r.file)}</code>", f"<code>{r.sha}</code>"] for r in SHA.itertuples()],
           "Table S3. SHA-256 of the external checkpoints, backbones and autoencoders used.")

# ------------------------------------------------------------------ Table S5: the 46 probe features (scripts/47_leak_probes.py)
_G = ["colour", "sharpness", "frequency", "compression", "border"]
_X = L2.loc[M.index, _G + ["all"]]
GRP = {g: int((_X[g] >= 0.70).sum()) for g in _G + ["all"]}
GRP_GAIN = float((_X["all"] - _X[_G].max(axis=1)).mean())
_DESC = {
    "colour": ("6", "mean and SD of the B, G and R channels over the crop"),
    "sharpness": ("4", "variance of the Laplacian of the grey image; mean absolute residual after a 3×3 Gaussian blur, per channel"),
    "frequency": ("25", "24-bin log radial power spectrum of the grey image; share of spectral energy beyond 0.7 of the Nyquist radius"),
    "compression": ("3", "8×8 blockiness (mean gradient at block boundaries / mean gradient), horizontal and vertical; stored file size of the crop"),
    "border": ("8", "outer 20% band only: mean B, G, R; grey SD; Laplacian variance and mean absolute Laplacian; a high-frequency energy ratio; grey mean"),
}
rows = [[g, _DESC[g][0], _DESC[g][1], f"{_X[g].mean():.3f}", str(GRP[g])] for g in _G]
rows.append(["all", "46", "all of the above", f"{_X['all'].mean():.3f}", str(GRP["all"])])
S6 = table(["group", "n", "features", "mean AUROC alone (30 sets)", "sets ≥ 0.70 alone"], rows,
           "Table S5. The 46 statistics of the separability probe, and the separability each group reaches on its own.",
           "All features are computed on the 224×224 crop that the detectors see. Same identity-grouped probe as Table 1, run on "
           "each group separately.")

# ------------------------------------------------------------------ figures (scripts/104_make_figures_v5.py)
def figure(name, caption):
    svg = open(f"paper/figures/{name}.svg", encoding="utf-8").read()
    return f"<div class='fig' data-file='{name}'>{svg}<p class='figcap'>{caption}</p></div>"


FIG1 = figure("fig1_pipeline", "<b>Figure 1.</b> Overview of the study. Every test set is cropped once; low-level statistics of the "
              "crops give a per-set separability, checked by a real-vs-real control, and 24 FF++-trained detectors give a per-set "
              "video AUROC. Sections 5–7 relate the two.")
FIG2 = figure("fig2_architecture", "<b>Figure 2.</b> Architecture and training of our detectors (A1, A2, A2f). Only the "
              "LayerNorm affine parameters (orange) and the linear head are trained; all other CLIP weights are frozen (grey). "
              "Dashed boxes: training negatives used only by A2 and A2f. Values from the code and the saved run configurations.")

# ------------------------------------------------------------------ authors
AFFIL = "Bangladesh University of Business and Technology"
AUTHORS = [  # (name, email, role); order as given by the authors
    ("Muhammad Raihan Molla", "mdraihan2328@gmail.com", "Corresponding author"),
    ("Md. Emam Zafor Saadik", "sayhitosaadik@gmail.com", ""),
    ("Samia Sultana", "samiasultana200317@gmail.com", ""),
    ("Asif Raihan Rafi", "rafi.kgonj69@gmail.com", ""),
    ("Sadia Noor", "sadiahaque.noor21@gmail.com", ""),
    ("Md. Saddam Hossain", "mhossain@bubt.edu.bd", ""),
]
AUTHORS_HTML = "<div class='authors'>" + "".join(
    f"<div class='au' data-name='{html.escape(n)}' data-email='{e}' data-role='{r}' data-affil='{AFFIL}'>"
    f"<span class='au-name'>{html.escape(n)}</span>" + (f"<span class='au-role'> ({r})</span>" if r else "") +
    f"<br><span class='au-aff'>{AFFIL}</span><br><span class='au-mail'>{e}</span></div>" for n, e, r in AUTHORS) + "</div>"

# ------------------------------------------------------------------ text
TODO =lambda t: f"<blockquote class='todo'><b>[TO DO before submission]</b> {t}</blockquote>"  # noqa: E731

body = f"""
<h1>{TITLE}</h1>
{AUTHORS_HTML}

<h2>Abstract</h2>
<p>Face-deepfake detectors are compared by their AUROC on unseen test sets. We ask how much of that AUROC is
available without modelling the manipulation. On 30 test sets (Celeb-DF, DFDC, DFDCP, DFD, WildDeepfake, a DeepSpeak v2 subset and
24 DF40 methods) and the 21 Celeb-DF++ generators, a classifier on 46 hand-crafted image statistics separates real from fake at
AUROC ≥ 0.70 in 24 of 30 sets under identity-grouped cross-validation; {NUMW[len(STRAD)]} sets straddle 0.70. A same-pipeline real-vs-real control,
which re-encodes real faces the way a set's fakes are stored, shows that this separability has two sources: in 13 of 14 Celeb-DF++
reenactment and talking-face sets the storage pipeline alone separates real from real at AUROC 0.72–0.87, whereas in five DF40
synthesis and editing sets it reproduces only a quarter to three fifths of the separability. Re-scoring detectors on samples
matched on these statistics changes video AUROC by −0.84 points on average [−1.64, +0.06] and leaves rankings and pairwise gaps
unchanged, also with identity-held-out folds. Degrading only one class of four low-separability sets moves most detectors' AUROC, in
opposite directions for different detector families, and degrading both classes costs up to 11 points. Removing the context outside
the face costs more where that context is more separable for the 13 DeepfakeBench CNN checkpoints, not for CLIP-based
detectors or SBI. Reconstruction negatives help on DF40 synthesis and editing sets, but the gain is specific to the training autoencoder. Separability should be reported per test
set; on its own it does not explain detector rankings.</p>

<h2>1. Introduction</h2>
<p>A deepfake detector trained on FaceForensics++ (FF++) [Rössler et al. 2019] is usually judged by its AUROC on Celeb-DF, DFDC, DF40 and similar sets.
Such a number measures the detection of manipulations only if real and fake images do not also differ in other, easier ways. Test
sets are often assembled from different sources: real images from one collection, stored at one resolution and bitrate, and fakes
from a generator that writes another format. A classifier can then separate the classes from low-level statistics alone.</p>
<p>We measure this <em>low-level separability</em> for every test set, ask where it comes from, and test whether it changes how
detectors are scored and ranked. We use the word <em>leakage</em> only where a construction difference between the classes is
demonstrated (Section 4.3); elsewhere separability may equally reflect the generator.</p>
<p><strong>Contributions.</strong></p>
<ol>
<li>A per-set audit of low-level separability over 30 test sets and the 21 Celeb-DF++ generators, with identity-grouped
cross-validation, uncertainty, a permutation null and a provenance table of real and fake sources (Sections 3–4).</li>
<li>A same-pipeline real-vs-real control that splits each set's separability into a construction part and a generator part
(Section 4.3). Real-vs-real controls have been used for AI-generated video [Cakiroglu et al. 2026]; we apply one to face-deepfake
test sets, reproducing each set's own storage pipeline.</li>
<li>Detector-side tests of sensitivity: one-class degradation with a dose-response and a symmetric control, and evaluation with the
context outside the face removed (Section 5).</li>
<li>A separability-controlled re-evaluation of 24 detectors: matched copies of the DF40 sets, propensity-matched re-scoring with
identity-held-out folds, and models of AUROC with separability as a continuous covariate within method families (Section 6). Its
main finding is negative: controlling the measured statistics barely changes detector scores or rankings.</li>
<li>Controlled tests of two training ideas, nuisance erasure and reconstruction negatives, including a crossed test with a second
autoencoder family (Section 7).</li>
</ol>
<p>We do not propose a detector and do not claim a state of the art. Our ViT-L/14 baseline follows the GenD recipe
[Yermakov et al. 2026] (Celeb-DF video AUROC .940, published .960).</p>

<h2>2. Related work</h2>
<p><strong>Detectors.</strong> UnivFD [Ojha et al. 2023] uses frozen CLIP features with linear or nearest-neighbour probes. GenD
[Yermakov et al. 2026] tunes only the LayerNorm parameters of a pre-trained encoder with L2-normalised features and metric learning,
and reports that same-source real-fake pairs are needed to avoid shortcuts; our baseline follows it. Effort [Yan et al. 2025] adapts
an orthogonal residual subspace; Forensics Adapter [Cui et al. 2025] adds an adapter that learns blending boundaries; SBI
[Shiohara and Yamasaki 2022] trains on self-blended images.</p>
<p><strong>Benchmarks and shortcuts.</strong> Dataset bias in vision [Torralba and Efros 2011] and shortcut learning [Geirhos et al.
2020] are long-standing concerns. For generated images, upsampling leaves spectral artifacts that make generator traces easy to
detect [Frank et al. 2020; Durall et al. 2020], and JPEG and image-size differences between real and generated images bias common
datasets [Grommelt et al. 2024]. Audio-visual deepfake sets contain a leading-silence shortcut [Smeu et al. 2025] and a file-size
bias [Astrid and Foteinopoulou 2026]; the "real" images of current benchmarks come from a few old, preprocessed collections [Keuper
and Keuper 2026]; dataset composition and class imbalance bias deepfake results [Layton et al. 2024]; and in multi-domain
face-forgery training, domain differences can outweigh the real/fake signal [Cheng et al. 2026]. DeepfakeBench [Yan et al. 2023a] and
DF40 [Yan et al. 2024] standardise evaluation; DF40 attributes below-chance detection of StyleCLIP fakes to a bias learned from a
real-fake resolution gap in the training data, without a resolution-controlled test. For AI-generated video, Cakiroglu et al. [2026]
show that labels are tied to the source corpus of the real clips, using real-vs-real controls and a fixed re-encoding; they leave
face-manipulation detectors out of scope. Pagon et al. [2026] show that linear probes on frozen self-supervised features approach
bespoke detectors on AIGVDBench, Celeb-DF++ and MLAAD. Their probe uses learned representations of the content; ours uses only
hand-crafted image statistics, is paired with a same-pipeline real-vs-real control, and is followed by detector-side tests and a
re-evaluation of 24 face detectors.</p>
<p><strong>Reconstruction-based training.</strong> Aligned Datasets [Rajan et al. 2025] create fakes by passing real images through a
latent-diffusion autoencoder without denoising; our reconstruction negatives apply their idea to faces. Dual Data Alignment [Chen et
al. 2025] observes that such reconstructions remain misaligned with real images in the frequency domain; our frequency-matched
variant (Section 7.3) tests that observation on faces. Identity cues are a known obstacle to generalisation [Dong et al. 2023].</p>
<p><strong>Concept erasure.</strong> LEACE [Belrose et al. 2023] gives a closed-form linear eraser; we use a ridge-shrunk,
optionally class-conditional variant.</p>

<h2>3. Methodology</h2>
<p>Figure 1 gives an overview. Every test set is cropped once with the same face detector (Sections 3.1–3.2), and the crops are used
in two ways. First, a probe on low-level image statistics measures how separable real and fake crops are in each set without
modelling the manipulation (Sections 4.1–4.2), and a real-vs-real control separates the part of that separability that comes from
the storage pipeline from the part that comes from the generator (Section 4.3). Second, 24 detectors trained on FF++ only, six of
them ours (Section 3.4, Figure 2), are scored on the same crops (Sections 3.3 and 3.5). Sections 5–7 relate the two: how detectors
react to low-level changes, whether rankings hold when separability is controlled, and whether two training components help.</p>
{FIG1}
<h3>3.1 Test sets and provenance</h3>
<p>We evaluate on 30 test sets: Celeb-DF v2 [Li et al. 2020] (515 of the 518 official test videos; two real and one fake video have no frame with a face that
passes the filters of Section 3.2), DFDC [Dolhansky et al. 2020] (2,238 videos), DFDCP [Dolhansky et al. 2019]
(654), DFD [Dufour et al. 2019] (3,431), WildDeepfake [Zi et al. 2020] (174 clips), a DeepSpeak v2 [Barrington et al. 2026] subset (test identities only; 1,200 videos, 100 fakes from each of six generators and 600 reals), and 24 of the
40 DF40 [Yan et al. 2024] methods in their Celeb-DF domain (at most 2,000 images per class each). DF40 is a separate benchmark
of 40 face-forgery methods (face swapping, reenactment, entire-face synthesis and face editing), released as face crops; each
method is one test set. Celeb-DF++ [Li et al. 2025] keeps the Celeb-DF real videos and adds fakes from 21 newer generators (each
generator is one test set; official test videos: 797 fake, 173 real), so its sets differ only in their fakes. FF++ test and FaceShifter are in-domain references. The provenance of every set,
with real and fake sources, native sizes and formats, units and identities, is in Table S2.</p>
<p>Three facts shape every analysis.</p>
<ul>
<li><strong>The sets are not independent.</strong> 163 of the 176 Celeb-DF test real videos are among the DF40 real videos, all 173
Celeb-DF++ real videos are Celeb-DF test videos, and 19 of the 30 sets plus Celeb-DF++ rest on about 800 Celeb-DF real videos. The
30 sets come from 11 independent real sources, which we treat as clusters.</li>
<li><strong>Our DFDC test set is DFDC training data</strong> (parts 00–04: 254 / 312 / 565 / 584 / 523 videos). Our detectors never
saw DFDC, so it is a valid cross-dataset test, but it is not the DFDC test split, and our DFDC numbers are not comparable
with published DFDC results such as GenD's (2,500 real and 2,500 fake test videos [Yermakov et al. 2026]).</li>
<li><strong>All crops are stored identically.</strong> Every crop of every set and class is a 224×224 PNG with the same encoder
settings; re-encoding the decoded pixels reproduces 40 of 40 sampled files per class and set byte for byte. Format differences exist
only in the sources, before cropping (Table S2): for example CollabDiff pairs 178×218 JPEG reals with 512×512 PNG fakes, and
MidJourney pairs 256×256 JPEG reals with 1,024×1,024 PNG fakes.</li>
</ul>
<h3>3.2 Face crops and frames</h3>
<p>Videos are decoded at up to 32 uniformly spaced frames (FF++, Celeb-DF, DFD, DFDC) or 8 frames (Celeb-DF++, DeepSpeak). Faces are
detected with RetinaFace [Deng et al. 2020] (insightface buffalo_l, detection size 640), the largest face is kept (shorter side ≥ 80 px; a video without such a frame is dropped), roll-aligned
by the eye line (no rotation beyond 45°), cut as a square of 1.3× the larger box side and resized to 224×224 (area interpolation
when shrinking, bicubic when enlarging). DFDCP, WildDeepfake and DF40 are released as face crops; they are centre-cropped to a square
and resized with the same kernels, so their crop geometry is the dataset's own.</p>
<h3>3.3 Detectors</h3>
<p>We evaluate 24 detectors. Ours: ViT-L/14 A1 and A2 (90 epochs, three seeds each), ViT-B/16 A1 (90 epochs), and ViT-B/16 A1, A2
and A2f (12 epochs, three seeds each). External, with their released FF++ checkpoints: Effort, Forensics Adapter, SBI, Xception
[Chollet 2017] (DeepfakeBench checkpoint), UnivFD-style frozen CLIP ViT-L/14 with a linear and a kNN probe trained on FF++, and 12 DeepfakeBench
v1.0.1 detectors (UCF [Yan et al. 2023b], SRM [Luo et al. 2021], SPSL [Liu et al. 2021], F3Net [Qian et al. 2020], CORE
[Ni et al. 2022], RECCE [Cao et al. 2022], EfficientNet-B4 [Tan and Le 2019], Capsule [Nguyen et al. 2019], FFD [Dang et al.
2020], CNN-Aug [Wang et al. 2020], Meso4 and Meso4-Inception [Afchar et al. 2018]); per-set AUROCs of all 24 are in Table S1. All start from
the same 224 crop; each external detector receives its official input size and normalisation (Forensics Adapter, Xception and the
DeepfakeBench detectors 256, bilinear; SBI 380 in [0, 1]; CLIP models 224 with CLIP mean and SD; Table S4). Our variants are not
independent detectors, so the rank analyses also use pools of independent detectors (Section 6.1).</p>
<p><strong>Official preprocessing.</strong> Our common crop can disadvantage external detectors. With each detector's official crop
geometry on Celeb-DF, every external detector scores higher: median +2.3 AUROC points (range +0.5 to +11.4; SBI 0.850 → 0.928,
published 0.929). On the other sets the effect is small and of varying sign (mean +0.7 points over 29 sets for the 15 non-SBI
detectors), except SBI on Celeb-DF++ reenactment sets, where it falls on all 14. The conclusions of Section 6 are unchanged with
official crops (rank agreement 0.79–0.80 instead of 0.83–0.84 on the same frames; head-to-head differences correlate 0.98–0.99).</p>
<h3>3.4 Our detectors: architecture and training</h3>
{FIG2}
<p><strong>Architecture</strong> (Figure 2). Each of our detectors is the image encoder of OpenAI CLIP [Radford et al. 2021] (ViT-L/14 or ViT-B/16) followed
by L2 normalisation and a linear head whose output is multiplied by a fixed logit scale of 10; the sigmoid of this logit is the
probability that a frame is fake. All encoder weights keep their pretrained values except the LayerNorm affine parameters (γ, β) of
every block, of the layer after the patch embedding and of the final layer. With the head, 103,169 parameters are trained for
ViT-L/14 and 40,449 for ViT-B/16. These models use no eraser; erasure is a separate experiment (Section 7.1).</p>
<p><strong>Training.</strong> FF++ c23 only (official split; 129,028 training and 21,057 validation crops). Binary cross-entropy on
the logit plus alignment (weight 0.1) and uniformity (weight 0.5) regularisers [Wang and Isola 2020] on the normalised features; Adam without weight
decay, gradient clipping at 1.0; half of each batch same-source real-fake pairs, effective batch 128, 200 steps per epoch, learning
rate 3·10⁻⁴ to 10⁻⁵ with one warm-up epoch, and JPEG (p 0.5, quality 40–100), resize (p 0.3, factor 0.4–1.0) and blur (p 0.1)
augmentation. A2 adds SD-1.5-VAE [Rombach et al. 2022] reconstructions of real training faces as fakes (probability 0.2 per pair); A2f replaces the high
frequencies of each reconstruction with those of its real frame (cutoff 0.25 of Nyquist). All settings per run are in Table S4.</p>
<p>FF++ validation and test share people with training: about one FF++ video in eight shows a person who also appears in another FF++
video. Removing every such video changes FF++ test AUROC by −0.2 to −0.3 points for most detectors; we report this identity-disjoint
FF++ test as the in-domain number. No external test set contains a training identity (ArcFace [Deng et al. 2019], threshold 0.45, which flags 94% of
same-person and none of 142,742 different-person pairs on Celeb-DF).</p>
<h3>3.5 Metric and inference</h3>
<p>Video-level AUROC from the mean frame probability (frame = video for image sets). Video AUROC is 2.7 points higher than frame
AUROC on average over the 19 video sets, with an almost identical detector ranking (Spearman 0.993). Cross-set statistics use a
two-stage bootstrap (the 11 source clusters, then source units within sets; B = 10,000 for rank agreement and head-to-head tests, 2,000 elsewhere; BCa intervals [Efron 1987]), leave-one-cluster-out (LOCO)
ranges and an estimate without the dominant cluster; no interval is given for groups with fewer than five clusters. Pairwise tests
are Holm-adjusted [Holm 1979] for the primary comparisons and Benjamini-Hochberg-adjusted [Benjamini and Hochberg 1995] for
exploratory ones. BCa intervals correct for
skew and bias, so they need not be symmetric around the estimate; an interval for a change that includes 0 means the change is
not distinguishable from 0.</p>

<h2>4. Low-level separability of the test sets</h2>
<h3>4.1 Probe</h3>
<p>For every crop we compute the same 46 hand-crafted statistics (listed in Table S5): colour (6: channel means and SDs),
sharpness (4: Laplacian variance and per-channel residual noise), frequency (25: a 24-bin log radial power spectrum and a
high-frequency energy ratio) and compression (3: horizontal and vertical 8×8 blockiness and the stored file size), all over the
whole 224 crop, and eight statistics of the outer 20% band of the crop (border). They are standard, cheap image statistics that
capture how an image was stored and processed rather than what it shows; they are fixed in advance, and no features are selected. The outer band is mostly context, but it overlaps the
edge of the face box by about 8.5% of the crop side, so neither subset is blind to the face. A gradient-boosted classifier
(HistGradientBoosting [Pedregosa et al. 2011], 150 iterations) is evaluated with stratified 5-fold cross-validation grouped by identity (the Celeb-DF
person where it can be read, else the source video), five repeats; the classifier is fitted on training folds only. Uncertainty comes from a bootstrap over the CV groups (B = 500),
and the null from 50 permutations of the real/fake labels over the same groups, rerun through the same cross-validation; at most
2,000 crops per class (DeepSpeak 3,000).</p>
<h3>4.2 Results</h3>
<p>Twenty-four of the 30 sets are separable at AUROC ≥ 0.70 and 16 at ≥ 0.85 (Table 1). Below 0.70 are Celeb-DF, DFDCP, DFDC, DFD,
DF40 FSGAN and DF40 SadTalker; {NUMW[len(STRAD)]} sets have an interval that contains 0.70 ({', '.join(nice(x).replace('DF40 ', '') for x in sorted(STRAD, key=lambda x: L2.loc[x, 'all']))}), and DFDCP is not
distinguishable from the permutation null (p = 0.10). Grouping folds by identity matters: with video-grouped folds, the same person
appeared in training and test folds and several values were inflated (SadTalker 0.82 → 0.67, Wav2Lip 0.85 → 0.74, SimSwap
0.84 → 0.76). The file-size feature contributes little: dropping it changes the probe by 0.007 on average over 53 sets (largest DiT,
0.054). No single kind of statistic explains the separability (Table S5): on its own, the border group reaches AUROC ≥ 0.70 in
{GRP['border']} sets, frequency in {GRP['frequency']}, sharpness in {GRP['sharpness']}, colour in {GRP['colour']} and compression in only {GRP['compression']}, and all 46 together add {GRP_GAIN:.2f} on average over the
best single group. We therefore treat separability as a continuous property of a set. The 0.70 cut is used only to describe groups and is
defined by the grouped probe.</p>
{TAB1}
<h3>4.3 Construction or generator? A same-pipeline real-vs-real control</h3>
<p>A high separability does not say whether it comes from how the set was built or from what the generator does. To split the two,
we take real faces and apply only the set's non-generative processing: for each Celeb-DF++ set, the Celeb-DF++ real videos are
re-encoded with the median codec, frame size and bitrate of that set's fakes (square outputs are padded, cropped and scaled first),
cropped with the same detector, and probed against their own originals with the same code. The design is paired: every original
real frame has a processed copy, and both copies of a video always fall in the same cross-validation fold. The two classes
therefore show the same people, scenes and frames and differ only in the processing, so identity or content cannot separate
them; the null swaps the labels within each original/processed pair. If the processed reals are separable from the originals,
the processing alone carries the signal. For eight DF40 sets whose sources differ in native size or format, the
originals were not available, and we simulate the size and format change on our 224 crops.</p>
<p><strong>Results</strong> (Table 2, Table 1):</p>
<ul>
<li>In 13 of the 14 Celeb-DF++ reenactment and talking-face sets (11 of the 12 square-output sets, plus the full-frame SadTalker
and LivePortrait), processing alone separates real from real at AUROC 0.72–0.87, about as much as the real-vs-fake probe (59% to
over 100% of its separability; in EchoMimic and SadTalker the control exceeds the real-vs-fake value). Here the separability is
construction. The fourteenth, AniTalker, is not separable real-vs-fake (0.571, permutation p = 0.14), although its control reaches
0.748; we leave it out of this group.</li>
<li>In the full-frame face-swap sets of Celeb-DF++ (about 2 Mb/s h264) and in Celeb-DF, the control is only 0.53–0.65, but these
sets are only weakly separable to begin with (0.54–0.71). The pipeline reproduces most of that weak signal in GHOST, InSwapper,
SimSwap and UniFace, and about a quarter to a half of it in BlendFace, HifiFace, MobileFaceSwap and Celeb-DF.</li>
<li>In DF40 (approximate control), resizing and re-storing alone gives 0.88–0.97 for HeyGen, MidJourney and WhichFaceIsReal, but only
0.62–0.80 for PixArt, SD 2.1, CollabDiff, e4e and StyleCLIP, whose real-vs-fake separability is ≥ 0.985. (The JPEG quality of the
e4e and StyleCLIP fakes is not documented; we simulate quality 90. At quality 75 the e4e control is 0.84 and StyleCLIP 0.75.) In these five sets most of
the separability is generator evidence.</li>
</ul>
<p>We therefore speak of <em>construction leakage</em> for the 13 Celeb-DF++ sets above and for HeyGen, MidJourney and
WhichFaceIsReal. In PixArt, SD 2.1, CollabDiff, e4e and StyleCLIP the sources also differ in size or format, but most of their
separability is generator evidence; for the remaining sets, separability may be generator evidence.</p>
{TAB2}

<h2>5. Detector sensitivity to low-level differences</h2>
<h3>5.1 One-class degradation with dose and symmetric control</h3>
<p>On four low-separability sets (Celeb-DF, DFDCP, DFD, DFDC) we degrade only the reals, only the fakes, or both, at JPEG quality
95–40 and downscale factors 0.75–0.33 (Table 3).</p>
<ul>
<li><strong>Most detectors respond, and the response grows with the dose.</strong> At the strongest doses the per-set change has a
CI excluding 0 in 170 of 192 detector × set × dose cells when only reals are degraded and 162 of 192 when only fakes are; for JPEG the
fakes-only response is monotone in quality for 15 of 24 detectors.</li>
<li><strong>The direction depends on the detector.</strong> Our six LayerNorm-tuned CLIP models read JPEG compression as evidence of
"fake": compressing only the fakes to quality 40 raises their AUROC by 1.4 to 6.7 points. All 18 other detectors read it as evidence
of "real" and lose AUROC, including the CLIP-based UnivFD-linear (−41.2 points), Effort (−8.7) and Forensics Adapter (−8.9), and,
among the CNNs, RECCE (−29.8) and Xception (−24.2). Downscaling has no such common direction: shrinking only the fakes lowers AUROC for
our three 90-epoch CLIP models but raises it for our three 12-epoch ones and for many CNNs.
In the original single-dose test (quality 40, 112 px), 23 of 24 JPEG responses survive Holm correction; only SPSL does not respond.</li>
<li><strong>Degrading both classes also lowers AUROC</strong>, by up to 9.4 (JPEG 40) and 11.0 points (×0.33, both Effort). Part of
the one-class response is therefore general quality sensitivity, not only a response to the asymmetry.</li>
</ul>
<p>This shows a vulnerability to class-asymmetric quality whose sign is detector-specific. It does not show that natural benchmark
scores are inflated by it.</p>
{TAB3}
<h3>5.2 Removing the context outside the face</h3>
<p>We evaluate every detector with the band outside the face box masked by the CLIP mean colour, or with the face cropped out and
resized back (Table 4). Masking lowers AUROC by 2.9 points on average over the 30 sets (1.7 on the six low-separability sets, 3.2 on
the others); the face-only view costs 1.0. Whether the loss tracks the separability of the outer band depends on the detector
family. For the 13 DeepfakeBench CNN checkpoints (the 12 DeepfakeBench detectors and Xception), the mean loss is larger where the outer
band is more separable (Spearman −0.53 over 30 sets, p = 0.003; individually p &lt; 0.01 for Xception, Capsule, SPSL, RECCE, SRM and
EfficientNet-B4). For SBI (also a CNN) and Forensics Adapter the relation is reversed: they lose less where the outer band is more
separable (+0.53 and +0.55, p ≤ 0.003). Our CLIP models lose the most from masking (4–6 points), with no relation to the
separability of the outer band. A shortcut through the context is therefore supported for the DeepfakeBench CNNs, not for the
CLIP-based detectors or SBI. These p-values are unadjusted and treat the 30 sets as independent, which they are not.</p>
{TAB4}

<h2>6. Separability-controlled re-evaluation</h2>
<h3>6.1 Do rankings agree between low- and high-separability sets?</h3>
<p>Averaged over sets, CLIP-based detectors rank above the older CNN detectors in both groups: the Spearman correlation of detector
means between the two groups is 0.83 [0.46, 0.90] (all 24 detectors) and 0.80 [0.60, 0.90] (19 detectors chosen without the test
sets: one of ours and all external ones). Per set there are exceptions: on MidJourney, SadTalker and Wav2Lip the mean of the CLIP
group is below the mean of the CNN group, and the best CNN beats the best CLIP model. For the fine order, the evidence is weak. With
one detector per method family, fixed before looking at the test sets (eight detectors), the agreement is 0.45 [−0.36, 0.67], and
over all 75 ways of choosing one member per family it ranges from 0.31 to 0.76. With only eight independent detector families, the
data cannot establish whether the order of the strongest detectors is stable.</p>
<p>Pairwise comparisons tell the same story. For each of the 36 pairs among nine detectors (ViT-L/14 A1 and A2, ViT-B/16 A1,
Effort, Forensics Adapter, UnivFD-linear, SBI, SRM and UCF) we compare the difference between them on low- and on
high-separability sets (low minus high, AUROC points, B = 10,000). Six pairs survive Holm correction, and in every one
Forensics Adapter or SBI does relatively better on the low-separability sets than a CLIP-LayerNorm model, Effort or UnivFD-linear
(for example ViT-L/14 A1 − Forensics Adapter −7.5 [−13.3, −3.8]; Effort − SBI −10.0 [−19.7, −4.8]). Which pairs survive depends on
the split: with the earlier video-grouped probe only three do, and only one of them (UnivFD-linear vs SBI) is in both lists. We
therefore read the direction of the pattern, not the individual pairs.</p>
<h3>6.2 Matched copies of the DF40 sets</h3>
<p>For every DF40 set we build a resolution-matched copy: both classes are brought to the smaller of their two median native
sizes and then to 224 with the same resampling (pair-min); a second copy adds JPEG quality 75, and a third shrinks every image to
128 px. The pair-min copy is pixel-identical to the original for 17 of the 24 sets, because their classes already share native
size. On the seven that change, the detector ranking is stable (Kendall τ 0.93) and AUROC moves by 1.7 points on average. The JPEG
and 128-px copies change all 24 sets and give τ 0.88 (mean change 4.0) and 0.86 (2.3). Single
cells move a lot: UnivFD-linear on MidJourney −34.7, SBI on StyleGAN3 −34.3, SBI on StyleCLIP −25.3, ViT-L/14 A2 and UnivFD-linear on
CollabDiff −22.8. These are warnings that a single-set AUROC can depend on construction, not evidence about rankings. Resolution matching
does not remove all separability. Where it remains, a different real source is not the reason in most sets: the reals of e4e, FOMM,
TPSM, UniFace and of the synthesis sets other than MidJourney and WhichFaceIsReal are Celeb-DF videos, as for the face-swap sets, so
what remains there is generator evidence.</p>
<h3>6.3 Propensity-matched re-scoring</h3>
<p>For each set we match every fake crop to a real crop with the same out-of-fold probability of being fake (propensity score
[Rosenbaum and Rubin 1983]) given the 38 whole-crop statistics (greedy 1:1 nearest neighbour on the logit, without replacement, caliper 0.2 SD), keep the eight outer-band statistics
out of the matching as a check, and re-score every detector on the matched crops. Matching is possible (≥ 150 pairs) in 26 sets;
CollabDiff, MidJourney, StyleCLIP and e4e have no overlap. On 21 sets both the matching model and the outer-band probe fall to
≤ 0.65 after matching.</p>
<ul>
<li><strong>Detector scores barely move</strong> (Table 5): video AUROC changes by −0.84 points on average [−1.64, +0.06]; the largest
absolute change of any detector, bootstrapped as a statistic of its own, is 1.55 [0.71, 2.07]. These summaries cover the 22 detectors other than the two UnivFD
probes, whose predictions were saved only after the analysis was fixed; Table 5 lists all 24. The direction is consistent,
however: the change is negative for all 24 detectors (sign test p < 10⁻⁶, treating detectors as independent, which they are
not, since all are trained on FF++), and 6 of the 24 intervals exclude 0 (unadjusted). Matching therefore lowers AUROC slightly
but systematically, by at most 1.6 points for the 22 detectors (1.8 for UnivFD-linear). On these 21 sets, the ranking of the 22
detectors agrees between low- and high-separability sets at 0.92 before and 0.92 after matching, and pairwise gaps do not shift (Forensics Adapter − Effort on high-separability sets: shift +0.2
[−1.0, +2.1]; ViT-L/14 A1 − A2: +0.1 [−0.9, +1.8]; SBI − SRM: −0.4 [−2.3, +3.6]).</li>
<li><strong>The result holds with identity-held-out folds.</strong> Rerunning propensity, matching and probes with folds grouped by
identity gives detector changes that correlate 0.93 with the video-grouped ones (572 cells) and a matched ranking with Kendall τ
0.96. The size of the changes holds; their common sign does not: with identity-grouped folds, four of our CLIP models change by
+0.1 to +0.3 points (frame level).</li>
<li><strong>But matching controls separability only for the matching model.</strong> A logistic-regression probe still separates
22 of 26 matched sets (for example Celeb-DF 0.65, DFD 0.62, DFDC 0.60), and it still separates many matched sets when the folds
are grouped by identity (Celeb-DF 0.64).</li>
</ul>
<p>Controlling these statistics therefore does not change how detectors compare. The differences between detectors on low- and
high-separability sets are better explained by other differences between the sets, such as method family, than by the measured
statistics.</p>
{TAB5}
<h3>6.4 Separability as a continuous covariate</h3>
<p>Across all 30 sets, no detector × separability interaction survives Holm or BH correction, and with family × detector effects the
estimates change several-fold when one cluster is left out. Within method families the picture is clearer. On the 14 Celeb-DF++
reenactment and talking-face sets, which share their reals, logit-AUROC rises by +0.41 per +0.1 separability on average over the 24
detectors (identity bootstrap [+0.32, +0.51]; with generators also resampled [+0.22, +0.82]). On the seven Celeb-DF++ face-swap sets
the slope is +0.11 with an interval including 0, and over all 18 face-swap sets it is −0.06 [−0.22, +0.07]. Individual detectors
deviate from the common slope in 13 of 24 cases with identity resampling but in only 6 of 24 once generators are resampled. Because
the separability of the reenactment sets is mostly construction (Section 4.3), and within a family separability may still track
generator quality, these slopes are associations; detector-specific dependence on separability cannot be separated from
detector-by-family effects with these sets.</p>
<h3>6.5 Celeb-DF++</h3>
<p>Celeb-DF++ holds the reals fixed, so differences between its sets come from the fakes. With the grouped probe, seven sets fall
below 0.70 and {NUMW[len(STRAD_CPP)]} intervals contain 0.70; by the permutation test, InSwapper and AniTalker are not
distinguishable from chance (p = 0.35 and 0.14). The split almost coincides
with the method family (face-swap vs reenactment and talking-face, 19 of 21 sets). On the low-separability sets the best detectors
reach video AUROC 0.85 (ViT-L/14 A1), Forensics Adapter 0.82, Effort 0.82 and SBI 0.75: recent face-swaps are not solved. On the
high-separability sets several detectors gain 12 to 17 points (RECCE +14.0, Capsule +14.2, SRM +12.1, UnivFD-linear +16.8,
generators fixed), while SBI loses 16.4 [−20.4, −12.6] in our harness, and its loss roughly doubles with its official crop (frame
level, earlier video-grouped split: −15.6 → −31.1). With generators resampled the intervals widen (Effort −7.1 [−19.2, +5.4]), and
the rank agreement between the two groups is 0.19 [−0.15, +0.63]. These conclusions hold for these
21 generators; because separability, construction (Section 4.3) and family coincide here, they cannot be attributed to separability
alone.</p>

<h2>7. Controlled tests of two training ideas</h2>
<h3>7.1 Nuisance erasure</h3>
<p>ViT-B/16, 12 epochs, three seeds. Erasing identity (8 ArcFace PCA components), compression and resolution from the features
raises the reconstruction-benchmark AUROC at 512 px from .577 (A1) to .620–.626, but a random concept of the same size (.616) and
shuffled identity values (.626) do the same, erasure without reconstruction negatives does nothing (.575), and reconstruction
negatives alone give .625. The eraser does remove linearly readable identity (held-out R² from +.128 to −.084), so identity is not
what limits performance. Erasure costs 2 to 5 points on FaceShifter and DFDC.</p>
<h3>7.2 Reconstruction negatives</h3>
<p>On ViT-L/14 (three seeds), reconstruction negatives raise AUROC on the DF40 synthesis and editing sets: +4.5 points over the eight
synthesis sets (all positive, seven with all three seeds) and +10.3 over the three editing sets (+2.1, +8.9 and +20.0). They lower it
slightly on face-swap sets (−0.7 [−1.5, −0.1] over 11 sets in 5 clusters) and give mixed results on reenactment sets (−7.7 to +12.8
per set). Family means beyond these sets cannot be estimated with 2–3 clusters, so we report per-set values.</p>
<p><strong>The gain is specific to the training autoencoder</strong> (Table 6). Trained with SD-1.5 reconstructions, A2 gains 7.0
points on SD-1.5 reconstructions but loses 5.7 on SDXL [Podell et al. 2024] reconstructions; trained with reconstructions from a VQ-f4 autoencoder [Rombach et al. 2022] of
another family, it gains 19.3 on VQ reconstructions and loses 4.9 on SD-1.5 and 2.0 on SDXL. Both variants gain on DF40 synthesis
(+2.6, +3.8) and editing (+11.7, +5.8) and lose about one point on the four face-swap sets. Reconstruction negatives therefore teach a
decoder-specific trace; we do not claim that they improve generalisation in general.</p>
{TAB6}
<h3>7.3 Frequency-matched reconstruction negatives</h3>
<p>SD-VAE reconstructions have higher relative high-frequency energy than their own real frame in 83% of 400 pairs. A2f keeps each
reconstruction's spectrum below 0.25 of Nyquist and takes the rest from its real frame. ViT-B/16, 12 epochs, three seeds, change
relative to A1: CollabDiff +14.4 (A2: +18.0), StyleCLIP +9.9 (+11.9); HeyGen +10.3 (A2: +1.9), StyleGAN-XL +11.6 (+6.0); the
face-swap and reenactment losses remain (InSwapper −3.6, Wav2Lip −2.5, SadTalker −3.2, DFDCP −3.7, DFDC −3.1). The high-frequency
mismatch explains at most about a fifth of the two largest gains and none of the losses. This is consistent with, and does not add
to, the frequency-domain observation of Dual Data Alignment.</p>

<h2>8. Recommendations</h2>
<ul>
<li>When building a test set, store real and fake data through the same pipeline (same frame size, codec or image format,
bitrate or quality, and face crop), and document each class's native size and format.</li>
<li>Report a low-level separability score with an interval per test set, next to every detector AUROC, computed with folds grouped
by identity.</li>
<li>Before calling a set leaky, run a same-pipeline real-vs-real control: process real data the way the set's fakes were stored
and probe it against the originals.</li>
<li>Report AUROC on a matched copy or a propensity-matched sample as well, and treat large single-set changes as a warning that the
number depends on construction.</li>
<li>Test detectors with one-class degradation in both directions and with a symmetric arm, and with the context outside the face
removed.</li>
<li>Compare detectors with pools of independent detectors chosen without the test sets, and model separability as a continuous
covariate within method families.</li>
<li>Test every training component against a meaningless-replacement control over several seeds, and on reconstructions from an
autoencoder other than the training one.</li>
<li>Release per-video predictions, manifests with source-video and identity IDs, and probe features where the dataset terms
allow it, and otherwise share them with researchers who have accepted those terms.</li>
</ul>

<h2>9. Limitations</h2>
<ul>
<li><strong>Separability is not leakage.</strong> The probe measures low-level separability. It is construction leakage only where
the real-vs-real control or the provenance shows a construction difference (Section 4.3). The probe uses one family of hand-crafted
statistics; a different probe can find more separability, or less in matched samples (Section 6.3). Neither subset of the probe is
blind to the face.</li>
<li><strong>The real-vs-real control</strong> uses the median codec, size and bitrate per set, while fakes vary per video; for DF40 it
is simulated from our 224 crops, because the original images were not available.</li>
<li><strong>Few independent sources.</strong> The 30 sets come from 11 real sources, and 19 sets plus Celeb-DF++ share about 800
Celeb-DF real videos; intervals over clusters are wide, and none is given for groups with fewer than five clusters. Per-set
intervals are also wide (median width 19.0 points on HeyGen, 16.2 on DeepFaceLab, 12.5 on WildDeepfake).</li>
<li><strong>Family and separability are confounded</strong> across sets and within Celeb-DF++; only within-family slopes partly
address this.</li>
<li><strong>The 0.70 cut</strong> and the kept ablation variants were chosen after seeing results; the cut is descriptive only.</li>
<li><strong>Degradation tests</strong> act on the 224 crop, not on the source video, and use four sets; the context-masking test uses
one band width.</li>
<li><strong>Detectors</strong> are single official checkpoints run on a common crop; official crops raise their Celeb-DF scores
(Section 3.3). Six of the 24 detectors are our own variants. The 12 DeepfakeBench detectors are older CNN models.</li>
<li><strong>Training</strong> is FF++ only. The crossed-autoencoder test is at pilot scale (ViT-B/16, 12 epochs) with one non-SD
autoencoder. The eraser is linear.</li>
<li><strong>Coverage.</strong> DF40 results cover 24 of 40 methods in the Celeb-DF domain only; DeepSpeak is a 1,200-video subset;
our DFDC set is drawn from DFDC training parts; Deepfake-Eval-2024 [Chandra et al. 2025] was not available to us.</li>
<li><strong>Software versions</strong> at the time of each run were not logged; the stored predictions were re-aggregated with the
versions in Table S4.</li>
</ul>

<h2>10. Conclusion</h2>
<p>Most face-deepfake test sets are separable from low-level image statistics alone, and in a demonstrable subset this comes from
how the set was assembled rather than from the generator. Yet controlling those statistics hardly changes how detectors are scored
or ranked: the differences between detectors on low- and high-separability sets are better explained by other differences between
the sets, such as the method family. Detectors do react to low-level differences when they are induced, in family-specific
directions, and the DeepfakeBench CNNs, but not CLIP-based detectors or SBI, lose more without the context where the context is
more separable.
Separability is therefore a property every test set should report, and a reason to read single-set scores with care, but not by
itself an explanation of detector rankings. These conclusions hold for the benchmarks, the probe and the FF++-trained detectors
studied here; other datasets, media types or training data may behave differently and should be audited the same way.</p>

<h2>Ethics statement</h2>
<p>This work aims to make the evaluation of deepfake detectors more reliable. We collected no new data and recruited no
participants; every face comes from a published dataset used under its terms (Data and code availability), and consent for the
people shown is governed by each dataset's own collection protocol. We generated no new identity manipulations: the only images we
synthesised are autoencoder reconstructions of real faces (FF++ training faces and held-out FFHQ faces), used as training negatives
and test sets. The paper shows no dataset images. Our degradation results describe how detectors react to standard JPEG compression
and downscaling; these operations are already widely known, and we release no tools aimed at evading detection.</p>

<h2>Data and code availability</h2>
<p><strong>Dataset terms.</strong> Every dataset was obtained from its providers and is used for non-commercial research only:
FF++ and DFD under the FaceForensics terms of use; Celeb-DF, Celeb-DF++ and WildDeepfake under their terms-of-use agreements; DFDC
under the Kaggle competition rules; DFDCP (the DFDC preview, obtained through DeepfakeBench) under its providers' terms; DF40 under CC BY-NC 4.0; and the DeepSpeak v2 subset under its academic licence. We do not
redistribute videos, frames, face crops or features computed from them, and the paper shows no dataset images. The external
checkpoints are used under their own terms (the DeepfakeBench weights are CC BY-NC 4.0) and are not redistributed.</p>
<p><strong>What we release.</strong> The code is released with the paper: all scripts; the per-set tables behind every number in this paper; the lists of video and
image file names in each test set, so that the sets can be rebuilt from the original data; and our checkpoints, trained on FF++ only,
for non-commercial research (SHA-256 in Table S3). Per-crop and per-video predictions and probe features are derived from the test
sets; the Celeb-DF and WildDeepfake terms forbid distributing derived data, so we share these only with researchers who have accepted
the terms of the dataset concerned.</p>
<p>External checkpoints: Effort, Forensics Adapter and SBI (FF-c23) from the Google Drive links in their official repositories;
Xception and the 12 DeepfakeBench detectors from the DeepfakeBench v1.0.1 GitHub release (all 13 file sizes match the release).
None of these projects publishes a checksum, so Table S3 gives ours. Backbones: OpenAI CLIP via open_clip from the Hugging Face hub
(<code>timm/vit_large_patch14_clip_224.openai</code> revision 18d0535, <code>timm/vit_base_patch16_clip_224.openai</code> revision
977e3dd, whose hash matches the published one); SDXL VAE <code>stabilityai/sdxl-vae</code> revision 6f5909a (published SHA-256 of
<code>diffusion_pytorch_model.safetensors</code>: 1598f3d2…).</p>
"""

REFS = [
    'Afchar, D., Nozick, V., Yamagishi, J., Echizen, I. MesoNet: a Compact Facial Video Forgery Detection Network. WIFS 2018 (arXiv:1809.00888).',
    'Barrington, S., Bohacek, M., Farid, H. The DeepSpeak Dataset. CVPR Findings 2026, pp. 1893–1902 (arXiv:2408.05366).',
    'Cao, J., Ma, C., Yao, T., Chen, S., Ding, S., Yang, X. End-to-End Reconstruction-Classification Learning for Face Forgery Detection. CVPR 2022, pp. 4113–4122.',
    'Chandra, N. A., Murtfeldt, R., Qiu, L., Karmakar, A., Lee, H., Tanumihardja, E., et al. Deepfake-Eval-2024: A Multi-Modal In-the-Wild Benchmark of Deepfakes Circulated in 2024. arXiv:2503.02857, 2025.',
    'Chollet, F. Xception: Deep Learning with Depthwise Separable Convolutions. CVPR 2017.',
    'Dang, H., Liu, F., Stehouwer, J., Liu, X., Jain, A. K. On the Detection of Digital Face Manipulation. CVPR 2020.',
    'Deng, J., Guo, J., Xue, N., Zafeiriou, S. ArcFace: Additive Angular Margin Loss for Deep Face Recognition. CVPR 2019.',
    'Deng, J., Guo, J., Ververas, E., Kotsia, I., Zafeiriou, S. RetinaFace: Single-Shot Multi-Level Face Localisation in the Wild. CVPR 2020.',
    'Dolhansky, B., Howes, R., Pflaum, B., Baram, N., Canton Ferrer, C. The Deepfake Detection Challenge (DFDC) Preview Dataset. arXiv:1910.08854, 2019.',
    'Dufour, N., Gully, A., Karlsson, P., Vorbyov, A. V., Leung, T., Childs, J., Bregler, C. DeepFakes Detection Dataset by Google & JigSaw. 2019.',
    'Karras, T., Laine, S., Aila, T. A Style-Based Generator Architecture for Generative Adversarial Networks. CVPR 2019.',
    'Li, Y., Zhu, D., Cui, X., Lyu, S. Celeb-DF++: A Large-scale Challenging Video DeepFake Benchmark for Generalizable Forensics. arXiv:2507.18015, 2025.',
    'Liu, H., Li, X., Zhou, W., Chen, Y., He, Y., Xue, H., Zhang, W., Yu, N. Spatial-Phase Shallow Learning: Rethinking Face Forgery Detection in Frequency Domain. CVPR 2021, pp. 772–781.',
    'Luo, Y., Zhang, Y., Yan, J., Liu, W. Generalizing Face Forgery Detection with High-Frequency Features. CVPR 2021, pp. 16317–16326.',
    'Nguyen, H. H., Yamagishi, J., Echizen, I. Capsule-Forensics: Using Capsule Networks to Detect Forged Images and Videos. ICASSP 2019, pp. 2307–2311.',
    'Ni, Y., Meng, D., Yu, C., Quan, C., Ren, D., Zhao, Y. CORE: Consistent Representation Learning for Face Forgery Detection. CVPR Workshops 2022, pp. 12–21.',
    'Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. Scikit-learn: Machine Learning in Python. JMLR 12(85):2825–2830, 2011.',
    'Qian, Y., Yin, G., Sheng, L., Chen, Z., Shao, J. Thinking in Frequency: Face Forgery Detection by Mining Frequency-aware Clues. ECCV 2020 (arXiv:2007.09355).',
    'Tan, M., Le, Q. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML 2019, PMLR 97:6105–6114.',
    'Yan, Z., Zhang, Y., Fan, Y., Wu, B. UCF: Uncovering Common Features for Generalizable Deepfake Detection. ICCV 2023, pp. 22412–22423 (2023b).',
    "Astrid, M., Foteinopoulou, N. M. File Size as a Potential Dataset Bias in Audio-Visual Deepfake Data. arXiv:2611.32979, 2026 (WACV 2027 Workshop SynRDinBAS).",
    "Belrose, N., Schneider-Joseph, D., Ravfogel, S., Cotterell, R., Raff, E., Biderman, S. LEACE: Perfect linear concept erasure in closed form. NeurIPS 2023.",
    "Cakiroglu, M. O., Lu, Z., Dalkilic, M., Kurban, H. Where the Real Clips Came From: Corpus Identity in AI-Generated Video Detection. arXiv:2606.31004v2, 2026.",
    "Chen, R., Xi, J., Yan, Z., Zhang, K.-Y., Wu, S., Xie, J., Chen, X., Xu, L., Guan, I., Yao, T., Ding, S. Dual Data Alignment Makes AI-Generated Image Detector Easier Generalizable. NeurIPS 2025.",
    "Cheng, J., Yan, R., Yan, Z., Gan, Y., Zhang, X., Wang, Z., Peng, W., Liang, L. A Sanity Check for Multi-In-Domain Face Forgery Detection in the Real World. CVPR 2026, pp. 21306–21315.",
    "Cui, X., Li, Y., Luo, A., Zhou, J., Dong, J. Forensics Adapter: Adapting CLIP for Generalizable Face Forgery Detection. CVPR 2025, pp. 19207–19217.",
    "Dolhansky, B., Bitton, J., Pflaum, B., Lu, J., Howes, R., Wang, M., Canton Ferrer, C. The DeepFake Detection Challenge (DFDC) Dataset. arXiv:2006.07397, 2020.",
    "Dong, S., Wang, J., Ji, R., Liang, J., Fan, H., Ge, Z. Implicit Identity Leakage: The Stumbling Block to Improving Deepfake Detection Generalization. CVPR 2023.",
    "Durall, R., Keuper, M., Keuper, J. Watch Your Up-Convolution: CNN Based Generative Deep Neural Networks Are Failing to Reproduce Spectral Distributions. CVPR 2020, pp. 7890–7899.",
    "Frank, J., Eisenhofer, T., Schönherr, L., Fischer, A., Kolossa, D., Holz, T. Leveraging Frequency Analysis for Deep Fake Image Recognition. ICML 2020, PMLR 119:3247–3258.",
    "Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., Wichmann, F. A. Shortcut Learning in Deep Neural Networks. Nature Machine Intelligence 2(11):665–673, 2020.",
    "Grommelt, P., Weiss, L., Pfreundt, F.-J., Keuper, J. Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets. ECCV Workshops 2024.",
    "Keuper, J., Keuper, M. Position: We need to re-think the concept of \"real\" images. ICML 2026, PMLR 306:170978–170988.",
    "Layton, S., Tucker, T., Olszewski, D., Warren, K., Butler, K., Traynor, P. SoK: The Good, The Bad, and The Unbalanced: Measuring Structural Limitations of Deepfake Media Datasets. USENIX Security 2024, pp. 1027–1044.",
    "Li, Y., Yang, X., Sun, P., Qi, H., Lyu, S. Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics. CVPR 2020.",
    "Ojha, U., Li, Y., Lee, Y. J. Towards Universal Fake Image Detectors that Generalize Across Generative Models. CVPR 2023.",
    "Pagon, S., Shen, Y., Asnani, V., Liu, F. What Do Deepfake Benchmarks Measure? An Audit Using Frozen Self-Supervised Representations. arXiv:2606.26384, 2026.",
    "Radford, A., et al. Learning Transferable Visual Models From Natural Language Supervision. ICML 2021, PMLR 139:8748–8763.",
    "Rajan, A. S., Ojha, U., Schloesser, J., Lee, Y. J. Aligned Datasets Improve Detection of Latent Diffusion-Generated Images. ICLR 2025.",
    "Rombach, R., et al. High-Resolution Image Synthesis with Latent Diffusion Models. CVPR 2022, pp. 10684–10695.",
    "Rössler, A., Cozzolino, D., Verdoliva, L., Riess, C., Thies, J., Nießner, M. FaceForensics++: Learning to Detect Manipulated Facial Images. ICCV 2019.",
    "Shiohara, K., Yamasaki, T. Detecting Deepfakes with Self-Blended Images. CVPR 2022, pp. 18720–18729.",
    "Smeu, S., Boldisor, D.-A., Oneata, D., Oneata, E. Circumventing Shortcuts in Audio-visual Deepfake Detection Datasets with Unsupervised Learning. CVPR 2025, pp. 18815–18825.",
    "Torralba, A., Efros, A. A. Unbiased Look at Dataset Bias. CVPR 2011, pp. 1521–1528.",
    "Wang, S.-Y., Wang, O., Zhang, R., Owens, A., Efros, A. A. CNN-Generated Images Are Surprisingly Easy to Spot... for Now. CVPR 2020, pp. 8695–8704.",
    "Wang, T., Isola, P. Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere. ICML 2020, PMLR 119:9929–9939.",
    "Yan, Z., Wang, J., et al. Orthogonal Subspace Decomposition for Generalizable AI-Generated Image Detection (Effort). ICML 2025.",
    "Yan, Z., Yao, T., Chen, S., Zhao, Y., Fu, X., Zhu, J., Luo, D., Wang, C., Ding, S., Wu, Y., Yuan, L. DF40: Toward Next-Generation Deepfake Detection. NeurIPS 2024 Datasets and Benchmarks Track.",
    "Yan, Z., Zhang, Y., Yuan, X., Lyu, S., Wu, B. DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection. NeurIPS 2023 Datasets and Benchmarks Track (2023a).",
    "Yermakov, A., Cech, J., Matas, J., Fritz, M. Deepfake Detection that Generalizes Across Benchmarks. WACV 2026, pp. 773–783.",
    "Benjamini, Y., Hochberg, Y. Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. Journal of the Royal Statistical Society B 57(1):289–300, 1995.",
    "Efron, B. Better Bootstrap Confidence Intervals. Journal of the American Statistical Association 82(397):171–185, 1987.",
    "Holm, S. A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of Statistics 6(2):65–70, 1979.",
    "Podell, D., English, Z., Lacey, K., Blattmann, A., Dockhorn, T., Müller, J., Penna, J., Rombach, R. SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis. ICLR 2024.",
    "Rosenbaum, P. R., Rubin, D. B. The Central Role of the Propensity Score in Observational Studies for Causal Effects. Biometrika 70(1):41–55, 1983.",
    "Zi, B., Chang, M., Chen, J., Ma, X., Jiang, Y.-G. WildDeepfake: A Challenging Real-World Dataset for Deepfake Detection. ACM Multimedia 2020.",
]
import unicodedata  # noqa: E402
_refkey = lambda r: unicodedata.normalize('NFKD', r).encode('ascii', 'ignore').decode().lower()  # noqa: E731
refs = "<h2>References</h2><ol class='refs'>" + "".join(f"<li>{html.escape(r).replace('[TO DO: full author list]', '<b>[TO DO: full author list]</b>')}</li>" for r in sorted(REFS, key=_refkey)) + "</ol>"

prov = pd.read_csv("outputs/tables/phase2/provenance_table.csv")
pcols = ["set", "family", "source_cluster", "real_units", "fake_units", "real_native_wh", "real_source_format", "fake_native_wh", "fake_source_format"]
pv = prov[pcols].copy()
pv["set"] = pv["set"].map(lambda x: {"ffpp_faceshifter": "FF++ FaceShifter", "celebdfpp": "Celeb-DF++ (21 sets)"}.get(x, nice(x)))
pv["source_cluster"] = pv["source_cluster"].map(lambda x: CLUN.get(x, x))
pv = pv.astype(str).replace({"nan": "–"})
S2 = table(["set", "family", "source cluster", "real units", "fake units", "real native size", "real source format", "fake native size",
            "fake source format"], pv.values.tolist(),
           "Table S2. Provenance of the test sets (excerpt; the full table with units, identities, fake-side formats and FF++ identity "
           "overlap is in the released tables). Formats: the source format, with the number of crops of that format in brackets; "
           "'unknown' = codec not recorded in the manifest: ffprobe shows MPEG-4 Part 2 for the Celeb-DF videos of both classes and the "
           "Celeb-DF++ reals, and H.264 or MPEG-4 Part 2, depending on the generator, for the Celeb-DF++ fakes; the DFDC "
           "files are mp4.")

S4 = """<p class='cap'>Table S4. Reproducibility settings (from the repository; the full list is released with the code).</p>
<table>
<tr><th>item</th><th>setting</th></tr>
<tr><td>frames</td><td>up to 32 uniformly spaced per video (FF++, Celeb-DF, DFD, DFDC); 8 (Celeb-DF++, DeepSpeak); as released (DFDCP, WildDeepfake, DF40; DF40 at most 2,000 per class, fixed seed)</td></tr>
<tr><td>face crop</td><td>insightface buffalo_l detection (size 640), largest face, shorter side ≥ 80 px, eye-line roll alignment (none beyond 45°), square 1.3× box, 224×224 PNG, INTER_AREA / INTER_CUBIC</td></tr>
<tr><td>detector inputs</td><td>CLIP models, UnivFD, Effort: 224, CLIP mean/SD; Forensics Adapter: bilinear 256, CLIP mean/SD; SBI: [0, 1], bilinear 380; Xception and 12 DeepfakeBench: bilinear 256, mean = SD = 0.5 (or the detector config)</td></tr>
<tr><td>external code</td><td>DeepfakeBench f188b1c; Effort-AIGI-Detection 96f5dea; ForensicsAdapter a4cc94f; SelfBlendedImages d6d9a35</td></tr>
<tr><td>our training</td><td>OpenAI CLIP, LayerNorm + linear head; logit scale 10; CE + 0.1 alignment + 0.5 uniformity; 50% same-source pairs; batch 64 × 2; 200 steps/epoch; lr 3e-4 → 1e-5, 1 warm-up epoch; 90 epochs (ViT-L/14, ViT-B/16 90 ep) or 12 (ViT-B/16 12 ep); seeds 0–2; reconstruction probability 0.2; A2f cutoff 0.25</td></tr>
<tr><td>probe</td><td>46 features (Section 4.1); HistGradientBoosting, 150 iterations, random_state 0; StratifiedGroupKFold(5) by identity, 5 repeats; ≤ 2,000 crops per class (DeepSpeak 3,000); group bootstrap B = 500; 50 permutations</td></tr>
<tr><td>matching</td><td>propensity from the 38 whole-crop features (out-of-fold HGB); greedy 1:1, no replacement, random order (seed 0), window ±40, caliper 0.2 SD of the logit; ≥ 150 pairs</td></tr>
<tr><td>bootstraps</td><td>cross-set: two-stage (11 clusters, then source units), B = 2,000, BCa, seeds 0/1; injection: identities or source videos within set, B = 2,000; real-vs-real control and degradation: video, B = 500; within-family slopes: identity / generator / set, B = 1,000–2,000</td></tr>
<tr><td>software (current)</td><td>Python 3.11.0; PyTorch 2.5.1 (CUDA 12.1, cuDNN 9.1); open_clip 3.3.0; timm 1.0.24; transformers 4.57.1; diffusers 0.32.2; scikit-learn 1.8.0; NumPy 2.2.6; pandas 3.0.0; SciPy 1.16.2; OpenCV 4.13.0; insightface 2.1; FFmpeg 9.0.1</td></tr>
<tr><td>hardware</td><td>NVIDIA GeForce RTX 4060, 8 GB</td></tr>
</table>"""

supp = f"<h2>Supplement</h2>{S1}{S2}{S5}{S4}{S6}"

CSS = """@page { size: A4; margin: 18mm 17mm; }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 10.5pt; line-height: 1.42; color: #111; max-width: 178mm; margin: 0 auto; }
h1 { font-size: 16pt; line-height: 1.25; margin: 0 0 6pt; } .authors { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6pt 10pt; text-align: center; margin: 4pt 0 10pt; font-size: 9.5pt; } .au-name { font-weight: bold; } .au-aff { font-style: italic; } .au-mail { font-family: Consolas, monospace; font-size: 8.5pt; }
h2 { font-size: 13pt; margin: 16pt 0 5pt; border-bottom: 1px solid #bbb; padding-bottom: 2pt; page-break-after: avoid; }
h3 { font-size: 11pt; margin: 10pt 0 3pt; page-break-after: avoid; }
p { margin: 5pt 0; text-align: justify; } li { margin: 2pt 0; }
blockquote.todo { margin: 6pt 0; padding: 4pt 10pt; border-left: 3px solid #c0392b; background: #fdecea; font-size: 9.5pt; }
table { border-collapse: collapse; margin: 4pt 0 2pt; font-size: 8.2pt; width: 100%; }
.tbl.keep { break-inside: avoid; page-break-inside: avoid; } thead { display: table-header-group; } .cap { break-after: avoid; page-break-after: avoid; }
tr { break-inside: avoid; page-break-inside: avoid; }
th, td { border: 1px solid #999; padding: 2pt 4pt; text-align: left; vertical-align: top; } th { background: #eee; }
.cap { font-weight: bold; font-size: 9pt; margin-top: 9pt; text-align: left; } .note { font-size: 8.2pt; color: #333; text-align: left; }
code { font-family: Consolas, monospace; font-size: 8.4pt; background: #f2f2f2; padding: 0 2pt; }
td code { word-break: break-all; overflow-wrap: anywhere; }
.fig { margin: 8pt 0; break-inside: avoid; page-break-inside: avoid; } .fig svg { width: 100%; height: auto; display: block; }
.figcap { font-size: 9pt; margin-top: 4pt; text-align: left; }
ol.refs { font-size: 9pt; } ul, ol { margin: 4pt 0 4pt 16pt; padding: 0; }"""

doc = f"<!doctype html><html><head><meta charset='utf-8'><title>{TITLE}</title><style>{CSS}</style></head><body>{body}{refs}{supp}</body></html>"
open("paper/draft_v5.html", "w", encoding="utf-8").write(doc)
import re  # noqa: E402
txt = re.sub(r"<[^>]+>", " ", body.split("<h2>Abstract</h2>")[1].split("<h2>1.")[0])
print("abstract words:", len(txt.split()))
print("written paper/draft_v5.html", len(doc), "chars")
