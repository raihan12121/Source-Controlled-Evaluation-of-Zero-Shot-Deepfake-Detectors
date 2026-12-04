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


def table(header, rows, caption, note=""):
    h = "".join(f"<th>{html.escape(str(c))}</th>" for c in header)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    n = f"<p class='note'>{note}</p>" if note else ""
    return f"<p class='cap'>{caption}</p><table><tr>{h}</tr>{b}</table>{n}"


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
    straddle = r.all_lo < 0.70 < r.all_hi
    rows.append([nice(s), FAM[s], CLU[s], f"{f3(r['all'])} [{f2(r.all_lo)}, {f2(r.all_hi)}]" + (" *" if straddle else ""),
                 f3(r.border), f3(L1.loc[s, "all"]) if s in L1.index else "–", f2(r.all_perm_p), "; ".join(ev) or "–"])
rows.sort(key=lambda x: float(x[3].split()[0]))
TAB1 = table(["test set", "family", "source cluster", "separability, all 46 features [95% CI]", "outer-band features",
              "video-grouped probe (draft v4)", "perm. p", "construction evidence"], rows,
             "Table 1. Low-level separability of the 30 test sets (AUROC of the source-only probe; 0.5 = not separable).",
             "Identity-grouped 5-fold CV, 5 repeats, group-bootstrap CI (B = 500), 50-permutation null (p floor 0.02) "
             "(<code>outputs/tables/phase1/leak_probes_v2.csv</code>). * CI contains 0.70. Video-grouped probe = the earlier "
             "Table 1 (<code>outputs/E1_source_only/leak_probes.csv</code>). Construction evidence: native size or format of the real "
             "and fake sources differ (<code>phase2/provenance_table.csv</code>); processing-only control = Section 4.3 "
             "(<code>phase4/e1_real_control.csv</code>); 'approx.' = simulated from our 224 crops because the DF40 originals were "
             "not available; the share is (control − 0.5) / (real-vs-fake − 0.5) on the same probe.")

# ------------------------------------------------------------------ Table 2: Celeb-DF++ with the real-vs-real control
rows = []
for s in CPP.index:
    c = CPP.loc[s]
    e = E1.loc[s] if s in E1.index else None
    rows.append([nice(s), c.family, f"{f3(c.leak_v2)} [{f2(c.v2_lo)}, {f2(c.v2_hi)}]",
                 "–" if e is None else f"{f3(e.control_all)} [{f2(e.control_all_lo)}, {f2(e.control_all_hi)}]",
                 "–" if e is None else f3(e.realfake_all), "–" if e is None else f"{100 * e1share(e):.0f}%"])
rows.sort(key=lambda x: (x[1], x[0]))
TAB2 = table(["generator", "family", "separability (grouped probe) [95% CI]", "processing-only control [95% CI]",
              "real-vs-fake, same code", "share reproduced by processing"], rows,
             "Table 2. Celeb-DF++: separability of each generator's test set and the same-pipeline real-vs-real control.",
             "Control: Celeb-DF++ real videos re-encoded with the median codec, frame size and bitrate of the set's fakes "
             "(square outputs padded, cropped and scaled first), cropped with the same detector, and probed against their originals; "
             "grouped by video, B = 500, 20 within-pair label swaps (null 0.51–0.54 everywhere) "
             "(<code>scripts/92_real_control.py</code>, <code>phase4/e1_real_control.csv</code>, <code>phase1/celebdfpp_ci_sets.csv</code>). "
             "The share is unstable where real-vs-fake is near 0.5 and can exceed 100%: the control compares the same frames, so it "
             "is a cleaner contrast than real-vs-fake. CIs are bootstraps of the repeat-averaged prediction, whose AUROC can sit "
             "slightly above the mean of the per-repeat AUROCs shown as the estimate.")

# ------------------------------------------------------------------ Table 3: one-class degradation (E3)
G = E3.groupby(["detector", "dose", "arm"], sort=False).d.mean().unstack("arm")
base = E3.groupby("detector", sort=False).base.mean()
rows = []
for d in E3.detector.unique():
    j, w = G.loc[(d, "jpeg:40")], G.loc[(d, "down:0.33")]
    rows.append([d, f3(base[d])] + [sg(j[a]) for a in ("reals", "fakes", "both")] + [sg(w[a]) for a in ("reals", "fakes", "both")])
TAB3 = table(["detector", "base AUROC", "JPEG 40: reals only", "fakes only", "both", "downscale ×0.33: reals only", "fakes only", "both"],
             rows, "Table 3. One-class degradation of four low-separability sets: change of video AUROC (points) at the strongest doses.",
             "Mean over Celeb-DF, DFDCP, DFD and DFDC (150 real + 150 fake videos each, 4 frames per video, 4,753 crops); degradation "
             "applied to the 224 crop. Per-set values with paired video-bootstrap CIs (B = 500) and all doses (JPEG 95/85/75/60/40, "
             "downscale 0.75/0.5/0.33) are in <code>phase4/e3_dose.csv</code> (<code>scripts/95_dose_response.py</code>).")

# ------------------------------------------------------------------ Table 4: border-masked and face-only views (E4)
rows = []
for d, g in E4.groupby("detector", sort=False):
    rs, p = spearmanr(g.leak_border, g.d_border_const)
    rows.append([d, f3(g.full.mean()), sg(g.d_border_const.mean()), sg(g.d_center.mean()), f"{sg(rs, 2)} (p {p:.3f})"])
TAB4 = table(["detector", "full crop", "context masked", "face only", "Spearman(change when masked, outer-band separability)"], rows,
             "Table 4. Detectors with the context outside the face box removed: change of video AUROC (points), mean over 30 sets.",
             "Context masked: the outer 11.5% band of the crop (outside the face box of the 1.3× crop) set to the CLIP mean colour; face "
             "only: that band cropped away and the face resized back to 224 (bicubic). Same frames as the full-crop baseline, at most "
             "500 per class per set, video AUROC grouped by the evaluation video ID (<code>scripts/93_view_eval.py</code>, "
             "<code>phase4/e4_views.csv</code>). Correlation over the 30 sets with the outer-band separability of Table 1 (20% band); "
             "p-values are not adjusted and the sets are not independent.")

# ------------------------------------------------------------------ Table 5: matched re-scoring
rows = []
for d in DETS:
    k = f"video|change|{d}"
    if k in MS.index:
        r = MS.loc[k]
        rows.append([d, f"{sg(r.est, 2)} [{sg(r.lo, 2)}, {sg(r.hi, 2)}]"])
TAB5 = table(["detector", "change of video AUROC, matched − unmatched (points) [95% CI]"], rows,
             "Table 5. Re-scoring on propensity-matched samples of the 21 separability-controlled sets.",
             "Two-stage BCa bootstrap (clusters, then source units), B = 2,000 (<code>scripts/77_matched_ci.py</code>, "
             "<code>phase1/matched_ci_stats.csv</code>).")

# ------------------------------------------------------------------ Table 6: crossed reconstruction autoencoders (E6)
cols = ["recon_sd15", "recon_sdxl", "recon_vq", "synthesis", "editing", "face-swap clean 4"]
rows = []
for m, g in E6.groupby("model", sort=False):
    rows.append([m] + [f"{g[c].mean():.3f} [{g[c].min():.3f}, {g[c].max():.3f}]" for c in cols])
TAB6 = table(["training negatives", "SD-1.5 recon.", "SDXL recon.", "VQ-f4 recon.", "DF40 synthesis", "DF40 editing", "4 face-swap sets"], rows,
             "Table 6. Reconstruction negatives from two autoencoder families, crossed (ViT-B/16, 12 epochs; video AUROC, mean over 3 seeds [min, max]).",
             "Reconstruction test sets: 6,000 held-out FFHQ faces and their reconstruction by each autoencoder at 224 "
             "(<code>scripts/99_recon_crossed.py</code>, <code>phase4/e6_recon_crossed.csv</code>). Seeds are not paired across rows; "
             "the spread of the A1 seeds is the noise floor.")

# ------------------------------------------------------------------ Supplement S1: AUROC matrix
half = [DETS[:12], DETS[12:]]
S1 = ""
for i, ds in enumerate(half):
    rows = [[nice(s)] + [f"{M.loc[s, d]:.3f}" for d in ds] for s in M.index]
    S1 += table(["set"] + ds, rows, f"Table S1{'ab'[i]}. Video AUROC of every detector on every test set ({'first' if i == 0 else 'second'} 12 detectors).",
                "<code>outputs/tables/phase1/auroc_matrix_v1.csv</code>; mean over seeds where a detector has three. Per-set 95% CIs: "
                "<code>phase1/per_set_auroc_ci.csv</code>." if i == 1 else "")

SHA = pd.read_csv("outputs/tables/phase7_sha256.txt", sep=r"\s+\*?", engine="python", header=None, names=["sha", "file"]).dropna()
SHA = SHA[SHA.sha.str.len() == 64]
S5 = table(["file", "SHA-256"], [[f"<code>{html.escape(r.file)}</code>", f"<code>{r.sha}</code>"] for r in SHA.itertuples()],
           "Table S3. SHA-256 of the external checkpoints, backbones and autoencoders used (<code>outputs/tables/phase7_sha256.txt</code>).")

# ------------------------------------------------------------------ text
TODO = lambda t: f"<blockquote class='todo'><b>[TO DO before submission]</b> {t}</blockquote>"  # noqa: E731

body = f"""
<h1>{TITLE}</h1>
<p class='authors'>[Authors and affiliations]</p>

<h2>Abstract</h2>
<p>Face-deepfake detectors are compared by their AUROC on test sets they were not trained on. We ask how much of that AUROC is
available without modelling the manipulation. On 30 test sets (Celeb-DF, DFDC, DFDCP, DFD, WildDeepfake, a DeepSpeak v2 subset and
24 DF40 methods) and the 21 Celeb-DF++ generators, a classifier on 46 hand-crafted image statistics separates real from fake at
AUROC ≥ 0.70 in 24 of 30 sets under identity-grouped cross-validation; four sets straddle 0.70. A same-pipeline real-vs-real control,
which re-encodes real faces the way a set's fakes are stored, shows that this separability has two sources: in 13 Celeb-DF++
reenactment and talking-face sets the storage pipeline alone separates real from real at AUROC 0.72–0.87, whereas in five DF40
synthesis and editing sets it reproduces only a quarter to two thirds of the separability. Re-scoring 24 detectors on samples
matched on these statistics changes video AUROC by −0.84 points on average [−1.64, +0.06] and leaves rankings and pairwise gaps
unchanged, also with identity-held-out folds. Degrading only one class of four low-separability sets moves most detectors' AUROC, in
opposite directions for different detector families, and degrading both classes costs up to 11 points. Removing the context outside
the face costs more where that context is more separable only for the 13 FF++-trained CNN detectors. Reconstruction negatives help
on fully generated DF40 sets, but the gain is specific to the autoencoder used in training. Separability should be reported per test
set; on its own it does not explain detector rankings.</p>

<h2>1. Introduction</h2>
<p>A deepfake detector trained on FaceForensics++ (FF++) is usually judged by its AUROC on Celeb-DF, DFDC, DF40 and similar sets.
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
{TODO("The DFDC comparison (ours .882, GenD .871) is like for like only if GenD evaluated on the same DFDC data. Our DFDC set is "
      "drawn from DFDC <em>training</em> parts 00–04 (Section 3). Check GenD's split and keep or remove the comparison.")}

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
face-forgery training, domain differences can outweigh the real/fake signal [Cheng et al. 2026]. DeepfakeBench [Yan et al. 2023] and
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

<h2>3. Data, detectors and protocol</h2>
<h3>3.1 Test sets and provenance</h3>
<p>We evaluate on 30 test sets: Celeb-DF v2 (515 test videos), DFDC (2,238 videos), DFDCP (654), DFD (3,431), WildDeepfake (174
clips), a DeepSpeak v2 subset (test identities only; 1,200 videos, 100 fakes from each of six generators and 600 reals), and 24 of the
40 DF40 methods in their Celeb-DF domain (at most 2,000 images per class each). Celeb-DF++ adds 21 generators on the Celeb-DF real
videos (official test videos: 797 fake, 173 real). FF++ test and FaceShifter are in-domain references. The provenance of every set,
with real and fake sources, native sizes and formats, units and identities, is in Table S2
(<code>outputs/tables/phase2/provenance_table.csv</code>).</p>
<p>Three facts shape every analysis.</p>
<ul>
<li><strong>The sets are not independent.</strong> 163 of the 176 Celeb-DF test real videos are among the DF40 real videos, all 173
Celeb-DF++ real videos are Celeb-DF test videos, and 19 of the 30 sets plus Celeb-DF++ rest on about 800 Celeb-DF real videos. The
30 sets come from 11 independent real sources, which we treat as clusters.</li>
<li><strong>Our DFDC test set is DFDC training data</strong> (parts 00–04: 254 / 312 / 565 / 584 / 523 videos). Our detectors never
saw DFDC, so it is a valid cross-dataset test, but it is not the DFDC test split.</li>
<li><strong>All crops are stored identically.</strong> Every crop of every set and class is a 224×224 PNG with the same encoder
settings; re-encoding the decoded pixels reproduces 40 of 40 sampled files per class and set byte for byte. Format differences exist
only in the sources, before cropping (Table S2): for example CollabDiff pairs 178×218 JPEG reals with 512×512 PNG fakes, and
MidJourney pairs 256×256 JPEG reals with 1,024×1,024 PNG fakes.</li>
</ul>
<h3>3.2 Face crops and frames</h3>
<p>Videos are decoded at up to 32 uniformly spaced frames (FF++, Celeb-DF, DFD, DFDC) or 8 frames (Celeb-DF++, DeepSpeak). Faces are
detected with RetinaFace (insightface buffalo_l, detection size 640), the largest face is kept (shorter side ≥ 80 px), roll-aligned
by the eye line (no rotation beyond 45°), cut as a square of 1.3× the larger box side and resized to 224×224 (area interpolation
when shrinking, bicubic when enlarging). DFDCP, WildDeepfake and DF40 are released as face crops; they are centre-cropped to a square
and resized with the same kernels, so their crop geometry is the dataset's own.</p>
<h3>3.3 Detectors</h3>
<p>We evaluate 24 detectors. Ours: ViT-L/14 A1 and A2 (90 epochs, three seeds each), ViT-B/16 A1 (90 epochs), and ViT-B/16 A1, A2
and A2f (12 epochs, three seeds each). External, with their released FF++ checkpoints: Effort, Forensics Adapter, SBI, Xception
(DeepfakeBench checkpoint), UnivFD-style frozen CLIP ViT-L/14 with a linear and a kNN probe trained on FF++, and 12 DeepfakeBench
v1.0.1 detectors (UCF, SRM, SPSL, F3Net, CORE, RECCE, EfficientNet-B4, Capsule, FFD, CNN-Aug, Meso4, Meso4-Inception). All start from
the same 224 crop; each external detector receives its official input size and normalisation (Forensics Adapter, Xception and the
DeepfakeBench detectors 256, bilinear; SBI 380 in [0, 1]; CLIP models 224 with CLIP mean and SD; Table S4). Our variants are not
independent detectors, so the rank analyses also use pools of independent detectors (Section 6.1).</p>
<p><strong>Official preprocessing.</strong> Our common crop can disadvantage external detectors. With each detector's official crop
geometry on Celeb-DF, every external detector scores higher: median +2.3 AUROC points (range +0.5 to +11.4; SBI 0.850 → 0.928,
published 0.929). On the other sets the effect is small and of varying sign (mean +0.7 points over 29 sets for the 15 non-SBI
detectors), except SBI on Celeb-DF++ reenactment sets, where it falls on all 14. The conclusions of Section 6 are unchanged with
official crops (rank agreement 0.79–0.80 instead of 0.83–0.84 on the same frames; head-to-head differences correlate 0.98–0.99).</p>
<h3>3.4 Training of our models</h3>
<p>FF++ c23 only (official split; 129,028 training and 21,057 validation crops). OpenAI CLIP ViT-L/14 or ViT-B/16 with only the
LayerNorm affine parameters and a linear head trained, L2-normalised features, fixed logit scale 10, cross-entropy plus alignment
(0.1) and uniformity (0.5) losses, half of each batch same-source real-fake pairs, effective batch 128, 200 steps per epoch, learning
rate 3·10⁻⁴ to 10⁻⁵ with one warm-up epoch, and JPEG (p 0.5, quality 40–100), resize (p 0.3, factor 0.4–1.0) and blur (p 0.1)
augmentation. A2 adds SD-1.5-VAE reconstructions of real training faces as fakes (probability 0.2 per pair); A2f replaces the high
frequencies of each reconstruction with those of its real frame (cutoff 0.25 of Nyquist). All settings per run are in Table S4.</p>
<p>FF++ validation and test share people with training: about one FF++ video in eight shows a person who also appears in another FF++
video. Removing every such video changes FF++ test AUROC by −0.2 to −0.3 points for most detectors; we report this identity-disjoint
FF++ test as the in-domain number. No external test set contains a training identity (ArcFace, threshold 0.45, which flags 94% of
same-person and none of 142,742 different-person pairs on Celeb-DF).</p>
<h3>3.5 Metric and inference</h3>
<p>Video-level AUROC from the mean frame probability (frame = video for image sets). Video AUROC is 2.7 points higher than frame
AUROC on average over the 19 video sets, with an almost identical detector ranking (Spearman 0.993). Cross-set statistics use a
two-stage bootstrap (the 11 source clusters, then source units within sets; B = 2,000; BCa intervals), leave-one-cluster-out (LOCO)
ranges and an estimate without the dominant cluster; no interval is given for groups with fewer than five clusters. Pairwise tests
are Holm-adjusted (confirmatory) and BH-adjusted (exploratory).</p>

<h2>4. Low-level separability of the test sets</h2>
<h3>4.1 Probe</h3>
<p>For every crop we compute 46 hand-crafted statistics: colour (channel means and SDs), sharpness (Laplacian variance and
high-pass energy), the radial power spectrum and a high-frequency ratio, compression (8×8 blockiness and PNG file size), all over
the whole 224 crop, and eight statistics of the outer 20% band of the crop. The outer band is mostly context, but it overlaps the
edge of the face box by about 8.5% of the crop side, so neither subset is blind to the face. A gradient-boosted classifier
(HistGradientBoosting, 150 iterations) is evaluated with stratified 5-fold cross-validation grouped by identity (the Celeb-DF
person where it can be read, else the source video), five repeats, a group-bootstrap interval and a 50-permutation null; at most
2,000 crops per class (DeepSpeak 3,000).</p>
<h3>4.2 Results</h3>
<p>Twenty-four of the 30 sets are separable at AUROC ≥ 0.70 and 16 at ≥ 0.85 (Table 1). Below 0.70 are Celeb-DF, DFDCP, DFDC, DFD,
DF40 FSGAN and DF40 SadTalker; four sets have an interval that contains 0.70 (DFDC, DeepFaceLab, SadTalker, FSGAN), and DFDCP is not
distinguishable from the permutation null (p = 0.10). Grouping folds by identity matters: with video-grouped folds, the same person
appeared in training and test folds and several values were inflated (SadTalker 0.82 → 0.67, Wav2Lip 0.85 → 0.74, SimSwap
0.84 → 0.76). The file-size feature contributes little: dropping it changes the probe by 0.007 on average over 53 sets (largest DiT,
0.054). We therefore treat separability as a continuous property of a set. The 0.70 cut is used only to describe groups and is
defined by the grouped probe.</p>
{TAB1}
<h3>4.3 Construction or generator? A same-pipeline real-vs-real control</h3>
<p>A high separability does not say whether it comes from how the set was built or from what the generator does. To split the two,
we take real faces and apply only the set's non-generative processing: for each Celeb-DF++ set, the Celeb-DF++ real videos are
re-encoded with the median codec, frame size and bitrate of that set's fakes (square outputs are padded, cropped and scaled first),
cropped with the same detector, and probed against their own originals with the same code. If the processed reals are separable from
the originals, the processing alone carries the signal. For eight DF40 sets whose sources differ in native size or format, the
originals were not available, and we simulate the size and format change on our 224 crops.</p>
<p><strong>Results</strong> (Table 2, Table 1):</p>
<ul>
<li>In the 12 square-output reenactment and talking-face sets of Celeb-DF++ and in SadTalker and LivePortrait, processing alone
separates real from real at AUROC 0.72–0.87, about as much as the real-vs-fake probe (59% to over 100% of its separability). In
AniTalker and EchoMimic the control exceeds the real-vs-fake value. Here the separability is construction.</li>
<li>In the full-frame face-swap sets of Celeb-DF++ (about 2 Mb/s h264) and in Celeb-DF, the control is 0.53–0.65; what separability
these sets have is not explained by the storage pipeline.</li>
<li>In DF40 (approximate control), resizing and re-storing alone gives 0.88–0.97 for HeyGen, MidJourney and WhichFaceIsReal, but only
0.62–0.84 for PixArt, SD 2.1, CollabDiff, e4e and StyleCLIP, whose real-vs-fake separability is ≥ 0.985. In these five sets most of
the separability is generator evidence.</li>
</ul>
<p>We therefore speak of <em>construction leakage</em> for the 13 Celeb-DF++ sets above, for the eight DF40 sets with documented
source differences, and most strongly for HeyGen, MidJourney and WhichFaceIsReal; for the other sets, separability may be
generator evidence.</p>

<h2>5. Detector sensitivity to low-level differences</h2>
<h3>5.1 One-class degradation with dose and symmetric control</h3>
<p>On four low-separability sets (Celeb-DF, DFDCP, DFD, DFDC) we degrade only the reals, only the fakes, or both, at JPEG quality
95–40 and downscale factors 0.75–0.33 (Table 3).</p>
<ul>
<li><strong>Most detectors respond, and the response grows with the dose.</strong> At the strongest doses the per-set change has a
CI excluding 0 in 170 of 192 detector × set × dose cells when only reals are degraded and 162 of 192 when only fakes are; for JPEG the
fakes-only response is monotone in quality for 15 of 24 detectors.</li>
<li><strong>The direction depends on the detector family.</strong> Our six CLIP models read degradation as evidence of "fake":
compressing only the fakes raises their AUROC. Most DeepfakeBench CNNs, Xception and SBI read JPEG compression as evidence of "real":
at quality 40, compressing only the fakes lowers AUROC by up to 29.8 points (RECCE). Under strong downscaling many CNNs switch sign.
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
family. For the 13 FF++-trained CNN detectors (DeepfakeBench and Xception), the mean loss is larger where the outer band is more
separable (Spearman −0.53 over 30 sets, p = 0.003; individually p &lt; 0.01 for Xception, Capsule, SPSL, RECCE, SRM and
EfficientNet-B4). For the CLIP-based detectors, SBI and Forensics Adapter there is no such pattern (+0.27, p = 0.14); our CLIP
models lose the most from masking (4–6 points) but equally on low- and high-separability sets. A shortcut through the context is
therefore supported for the FF++-trained CNNs, not for the CLIP-based detectors.</p>
{TAB4}

<h2>6. Separability-controlled re-evaluation</h2>
<h3>6.1 Do rankings agree between low- and high-separability sets?</h3>
<p>Averaged over sets, CLIP-based detectors rank above the older CNN detectors in both groups: the Spearman correlation of detector
means between the two groups is 0.83 [0.48, 0.90] (all 24 detectors) and 0.80 [0.61, 0.90] (19 detectors chosen without the test
sets: one of ours and all external ones). Per set there are exceptions: on MidJourney, SadTalker and Wav2Lip the mean of the CLIP
group is below the mean of the CNN group, and the best CNN beats the best CLIP model. For the fine order, the evidence is weak. With
one detector per method family, fixed before looking at the test sets (eight detectors), the agreement is 0.45 [−0.50, 0.64], and
over all 75 ways of choosing one member per family it ranges from 0.31 to 0.76. With only eight independent detector families, the
data cannot establish whether the order of the strongest detectors is stable.</p>
<p>Pairwise comparisons tell the same story. Of 36 pairs, five survive Holm correction, and the pattern that holds across settings
is that Forensics Adapter and SBI do relatively better on low- than on high-separability sets than the CLIP-LayerNorm models and
Effort.</p>
{TODO("Several head-to-head p-values sit at the 1/B floor (B = 2,000). Rerun with B ≥ 10,000 before quoting a Holm count.")}
<h3>6.2 Matched copies of the DF40 sets</h3>
<p>For every DF40 set we build a resolution-matched copy: both classes are brought to the smaller of their two median native
sizes and then to 224 with the same resampling (pair-min); a second copy adds JPEG quality 75, and a third shrinks every image to
128 px. The pair-min copy is pixel-identical to the original for 17 of the 24 sets, because their classes already share native
size. On the seven that change, the detector ranking is stable (Kendall τ 0.93) and AUROC moves by 1.7 points on average. The JPEG
and 128-px copies change all 24 sets and give τ 0.88 (mean change 4.0) and 0.86 (2.3). Single
cells move a lot: UnivFD-linear on MidJourney −34.7, SBI on StyleGAN3 −34.3, SBI on StyleCLIP −25.3, ViT-L/14 A2 and UnivFD-linear on
CollabDiff −22.8. These are warnings that a single-set AUROC can depend on construction, not evidence about rankings. Matching cannot
remove all separability, but not because the fakes come from other real sources: e4e, FOMM, TPSM, UniFace and the synthesis sets use
Celeb-DF-derived sources, so what remains is generator evidence.</p>
<h3>6.3 Propensity-matched re-scoring</h3>
<p>For each set we match every fake crop to a real crop with the same out-of-fold probability of being fake given the 38 whole-crop
statistics (greedy 1:1 nearest neighbour on the logit, without replacement, caliper 0.2 SD), keep the eight outer-band statistics
out of the matching as a check, and re-score every detector on the matched crops. Matching is possible (≥ 150 pairs) in 26 sets;
CollabDiff, MidJourney, StyleCLIP and e4e have no overlap. On 21 sets both the matching model and the outer-band probe fall to
≤ 0.65 after matching.</p>
<ul>
<li><strong>Detector scores barely move</strong> (Table 5): video AUROC changes by −0.84 points on average [−1.64, +0.06]; the largest
change of any detector is 1.55 [0.71, 2.07]. The ranking of 22 detectors agrees between low- and high-separability sets at 0.92
before and 0.92 after matching, and pairwise gaps do not shift (Forensics Adapter − Effort on high-separability sets: shift +0.2
[−1.0, +2.1]; ViT-L/14 A1 − A2: +0.1 [−0.9, +1.8]; SBI − SRM: −0.4 [−2.3, +3.6]).</li>
<li><strong>The result holds with identity-held-out folds.</strong> Rerunning propensity, matching and probes with folds grouped by
identity gives detector changes that correlate 0.93 with the video-grouped ones (572 cells) and a matched ranking with Kendall τ
0.96.</li>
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
below 0.70; six intervals contain 0.70, and InSwapper and AniTalker are not distinguishable from chance. The split almost coincides
with the method family (face-swap vs reenactment and talking-face, 19 of 21 sets). On the low-separability sets the best detectors
reach 0.79 (ViT-L/14 A1), Effort 0.77, Forensics Adapter 0.75 and SBI 0.72 (frame level): recent face-swaps are not solved. On the
high-separability sets several detectors gain 13 to 16 points (RECCE +14.9, SRM +13.3, UnivFD-linear +16.2, generators fixed),
while SBI loses 15.6 [−19.1, −12.5] in our harness and 31.1 with its official crop. With generators resampled the intervals widen
(Effort −6.7 [−17.6, +4.9]), and the rank agreement between the two groups is 0.18 [−0.16, +0.54]. These conclusions hold for these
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
<p>On ViT-L/14 (three seeds), reconstruction negatives raise AUROC on the fully generated DF40 sets: +4.5 points over the eight
synthesis sets (all positive, seven with all three seeds) and +10.3 over the three editing sets (+2.1, +8.9 and +20.0). They lower it
slightly on face-swap sets (−0.7 [−1.5, −0.1] over 11 sets in 5 clusters) and give mixed results on reenactment sets (−7.7 to +12.8
per set). Family means beyond these sets cannot be estimated with 2–3 clusters, so we report per-set values
(<code>phase1/hier_v1.md</code>).</p>
<p><strong>The gain is specific to the training autoencoder</strong> (Table 6). Trained with SD-1.5 reconstructions, A2 gains 7.0
points on SD-1.5 reconstructions but loses 5.7 on SDXL reconstructions; trained with reconstructions from a VQ-f4 autoencoder of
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
<li>Release per-video predictions, manifests with source-video and identity IDs, and probe features.</li>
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
our DFDC set is drawn from DFDC training parts; Deepfake-Eval-2024 was not available to us.</li>
<li><strong>Software versions</strong> at the time of each run were not logged; the stored predictions were re-aggregated with the
versions in Table S4.</li>
</ul>

<h2>10. Conclusion</h2>
<p>Most face-deepfake test sets are separable from low-level image statistics alone, and in a demonstrable subset this comes from
how the set was assembled rather than from the generator. Yet controlling those statistics hardly changes how detectors are scored
or ranked: the differences between detectors on low- and high-separability sets are better explained by other differences between
the sets, such as the method family. Detectors do react to low-level differences when they are induced, in family-specific
directions, and FF++-trained CNNs, but not CLIP-based detectors, lose more without the context where the context is more separable.
Separability is therefore a property every test set should report, and a reason to read single-set scores with care, but not by
itself an explanation of detector rankings.</p>

<h2>Data and code availability</h2>
<p>We release per-crop and per-video predictions of all 24 detectors on all sets, manifests with source-video and identity IDs, the
probe feature matrices, our checkpoints (with SHA-256, Table S3) and all scripts.</p>
{TODO("Check the terms of every dataset (FF++, Celeb-DF, Celeb-DF++, DFDC, DFD, WildDeepfake, DF40, DeepSpeak) before releasing "
      "anything derived from them; the DeepfakeBench weights are CC BY-NC 4.0. Add the download URLs of the external checkpoints "
      "and the revisions and hashes of CLIP ViT-B/16 and the SDXL VAE (Table S3).")}
"""

REFS = [
    "Astrid, M., Foteinopoulou, N. M. File Size as a Potential Dataset Bias in Audio-Visual Deepfake Data. arXiv:2611.32979, 2026 (WACV 2027 Workshop SynRDinBAS).",
    "Belrose, N., Schneider-Joseph, D., Ravfogel, S., Cotterell, R., Raff, E., Biderman, S. LEACE: Perfect linear concept erasure in closed form. NeurIPS 2023.",
    "Cakiroglu, M. O., Lu, Z., Dalkilic, M., Kurban, H. Where the Real Clips Came From: Corpus Identity in AI-Generated Video Detection. arXiv:2606.31004v2, 2026.",
    "Chen, R., Xi, J., Yan, Z., Zhang, K.-Y., Wu, S., Xie, J., Chen, X., Xu, L., Guan, I., Yao, T., Ding, S. Dual Data Alignment Makes AI-Generated Image Detector Easier Generalizable. NeurIPS 2025.",
    "Cheng, J., Yan, R., et al. A Sanity Check for Multi-In-Domain Face Forgery Detection in the Real World. CVPR 2026, pp. 21306–21315. [TO DO: full author list]",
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
    "Yan, Z., Wang, J., et al. Orthogonal Subspace Decomposition for Generalizable AI-Generated Image Detection (Effort). ICML 2025.",
    "Yan, Z., Yao, T., Chen, S., Zhao, Y., Fu, X., Zhu, J., Luo, D., Wang, C., Ding, S., Wu, Y., Yuan, L. DF40: Toward Next-Generation Deepfake Detection. NeurIPS 2024 Datasets and Benchmarks Track.",
    "Yan, Z., Zhang, Y., Yuan, X., Lyu, S., Wu, B. DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection. NeurIPS 2023 Datasets and Benchmarks Track.",
    "Yermakov, A., Cech, J., Matas, J., Fritz, M. Deepfake Detection that Generalizes Across Benchmarks. WACV 2026, pp. 773–783.",
    "Zi, B., Chang, M., Chen, J., Ma, X., Jiang, Y.-G. WildDeepfake: A Challenging Real-World Dataset for Deepfake Detection. ACM Multimedia 2020.",
]
refs = "<h2>References</h2><ol class='refs'>" + "".join(f"<li>{html.escape(r).replace('[TO DO: full author list]', '<b>[TO DO: full author list]</b>')}</li>" for r in REFS) + "</ol>"

prov = pd.read_csv("outputs/tables/phase2/provenance_table.csv")
pcols = [c for c in ["set", "family", "source_cluster", "real_raw_source", "fake_raw_source", "real_native_wh", "real_source_format"] if c in prov]
S2 = table(pcols, prov[pcols].astype(str).values.tolist(),
           "Table S2. Provenance of the test sets (excerpt; full table with units, identities, fake-side formats and FF++ identity "
           "overlap in <code>outputs/tables/phase2/provenance_table.csv</code>). Cells marked 'needs documentation' still require the "
           "dataset papers.")

S4 = """<p class='cap'>Table S4. Reproducibility settings (from the repository; full list in <code>paper/PHASE7_RESULTS.md</code>).</p>
<table>
<tr><th>item</th><th>setting</th></tr>
<tr><td>frames</td><td>up to 32 uniformly spaced per video (FF++, Celeb-DF, DFD, DFDC); 8 (Celeb-DF++, DeepSpeak); as released (DFDCP, WildDeepfake, DF40; DF40 at most 2,000 per class, fixed seed)</td></tr>
<tr><td>face crop</td><td>insightface buffalo_l detection (size 640), largest face, shorter side ≥ 80 px, eye-line roll alignment (none beyond 45°), square 1.3× box, 224×224 PNG, INTER_AREA / INTER_CUBIC</td></tr>
<tr><td>detector inputs</td><td>CLIP models, UnivFD, Effort: 224, CLIP mean/SD; Forensics Adapter: bilinear 256, CLIP mean/SD; SBI: [0, 1], bilinear 380; Xception and 12 DeepfakeBench: bilinear 256, mean = SD = 0.5 (or the detector config)</td></tr>
<tr><td>external code</td><td>DeepfakeBench f188b1c; Effort-AIGI-Detection 96f5dea; ForensicsAdapter a4cc94f; SelfBlendedImages d6d9a35</td></tr>
<tr><td>our training</td><td>OpenAI CLIP, LayerNorm + linear head; logit scale 10; CE + 0.1 alignment + 0.5 uniformity; 50% same-source pairs; batch 64 × 2; 200 steps/epoch; lr 3e-4 → 1e-5, 1 warm-up epoch; 90 epochs (L/14, B/16 90-ep) or 12 (B/16 pilot, E6); seeds 0–2; reconstruction probability 0.2; A2f cutoff 0.25</td></tr>
<tr><td>probe</td><td>46 features (Section 4.1); HistGradientBoosting, 150 iterations, random_state 0; StratifiedGroupKFold(5) by identity, 5 repeats; ≤ 2,000 crops per class (DeepSpeak 3,000); group bootstrap B = 500; 50 permutations</td></tr>
<tr><td>matching</td><td>propensity from the 38 whole-crop features (out-of-fold HGB); greedy 1:1, no replacement, random order (seed 0), window ±40, caliper 0.2 SD of the logit; ≥ 150 pairs</td></tr>
<tr><td>bootstraps</td><td>cross-set: two-stage (11 clusters, then source units), B = 2,000, BCa, seeds 0/1; injection: identities or source videos within set, B = 2,000; real-vs-real control and degradation: video, B = 500; within-family slopes: identity / generator / set, B = 1,000–2,000</td></tr>
<tr><td>software (current)</td><td>Python 3.11.0; PyTorch 2.5.1 (CUDA 12.1, cuDNN 9.1); open_clip 3.3.0; timm 1.0.24; transformers 4.57.1; diffusers 0.32.2; scikit-learn 1.8.0; NumPy 2.2.6; pandas 3.0.0; SciPy 1.16.2; OpenCV 4.13.0; insightface 2.1; FFmpeg 9.0.1</td></tr>
<tr><td>hardware</td><td>NVIDIA GeForce RTX 4060, 8 GB</td></tr>
</table>"""

supp = f"<h2>Supplement</h2>{S1}{S2}{S5}{S4}"

CSS = """@page { size: A4; margin: 18mm 17mm; }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 10.5pt; line-height: 1.42; color: #111; max-width: 178mm; margin: 0 auto; }
h1 { font-size: 16pt; line-height: 1.25; margin: 0 0 6pt; } .authors { text-align: left; color: #555; }
h2 { font-size: 13pt; margin: 16pt 0 5pt; border-bottom: 1px solid #bbb; padding-bottom: 2pt; page-break-after: avoid; }
h3 { font-size: 11pt; margin: 10pt 0 3pt; page-break-after: avoid; }
p { margin: 5pt 0; text-align: justify; } li { margin: 2pt 0; }
blockquote.todo { margin: 6pt 0; padding: 4pt 10pt; border-left: 3px solid #c0392b; background: #fdecea; font-size: 9.5pt; }
table { border-collapse: collapse; margin: 4pt 0 2pt; font-size: 8.2pt; width: 100%; page-break-inside: avoid; }
th, td { border: 1px solid #999; padding: 2pt 4pt; text-align: left; vertical-align: top; } th { background: #eee; }
.cap { font-weight: bold; font-size: 9pt; margin-top: 9pt; text-align: left; } .note { font-size: 8.2pt; color: #333; text-align: left; }
code { font-family: Consolas, monospace; font-size: 8.4pt; background: #f2f2f2; padding: 0 2pt; }
ol.refs { font-size: 9pt; } ul, ol { margin: 4pt 0 4pt 16pt; padding: 0; }"""

doc = f"<!doctype html><html><head><meta charset='utf-8'><title>{TITLE}</title><style>{CSS}</style></head><body>{body}{refs}{supp}</body></html>"
open("paper/draft_v5.html", "w", encoding="utf-8").write(doc)
import re  # noqa: E402
txt = re.sub(r"<[^>]+>", " ", body.split("<h2>Abstract</h2>")[1].split("<h2>1.")[0])
print("abstract words:", len(txt.split()))
print("written paper/draft_v5.html", len(doc), "chars")
