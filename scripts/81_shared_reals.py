"""Phase 2.2 (paper/AUDIT_draft_v4.md): which test sets share real images, real videos or real people?

Four levels, from strict to loose; none changes any file.
  1. exact      SHA-1 of the stored crop bytes and MD5 of the decoded pixels, for every real crop of every set and every fake crop of the
                image / pre-cropped sets (Celeb-DF, Celeb-DF++, DFDCP, WildDeepfake, DeepSpeak, DF40; the fakes of FF++, DFD and DFDC
                are left out, they are frames of videos generated for those datasets only). Reports identical images that sit in more
                than one set, more than once in one set, or in both classes.
  2. name       video-level overlap read from the source names (Celeb-DF test reals vs the DF40 Celeb-DF reals vs Celeb-DF++ reals,
                and the Celeb-DF videos DF40 fakes were made from).
  3. image      near-duplicates in CLIP ViT-L/14 feature space (the cached UnivFD features, one row per manifest row): for every real
                crop of set A the highest cosine to any real crop of set B. Calibration: the same statistic between two different
                frames of one video (same set), and between sets from unrelated datasets.
  4. identity   ArcFace (insightface buffalo_l, as scripts/59): one real crop per evaluation unit, up to --n units per set; share of A's
                crops whose most similar face among B's crops has cosine >= 0.45 (strong same-person match, scripts/59 convention).
                The diagonal compares each crop with the crops of OTHER units of the same set (how often a person recurs inside a set).

  python scripts/81_shared_reals.py [--n 150] [--skip-hash] [--skip-arcface]
Output: outputs/tables/phase2/shared_reals.md, exact_dups.csv, clip_nn.csv, arcface_overlap.csv, name_overlap.csv
"""
import argparse
import hashlib
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from saneclip.provenance import load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=150)
ap.add_argument("--skip-hash", action="store_true")
ap.add_argument("--skip-arcface", action="store_true")
a = ap.parse_args()
OUTD = "outputs/tables/phase2"
os.makedirs(OUTD, exist_ok=True)
DF40 = ("CollabDiff DiT MidJourney StyleGANXL deepfacelab heygen pixart sadtalker sd2.1 simswap styleclip whichfaceisreal SiT StyleGAN3 "
        "e4e blendface facedancer fsgan inswap uniface fomm lia tpsm wav2lip").split()
SETS = ["ffpp_test", "celebdf", "dfdcp", "dfdc", "dfd", "wild", "deepspeak"] + [f"df40_{m}" for m in DF40] + ["celebdfpp"]
FAKE_HASHED = {"celebdf", "celebdfpp", "dfdcp", "wild", "deepspeak"} | {f"df40_{m}" for m in DF40}
MAN = {s: load(s).assign(path=lambda d: d.path.astype(str).str.replace("\\", "/")) for s in SETS}
md = ["# Shared real images, videos and people across test sets (Phase 2.2)", "", "scripts/81_shared_reals.py. FF++ FaceShifter shares "
      "its reals with ffpp_test (same manifest rows) and is not listed separately.", ""]

# ---------------------------------------------------------------- 1. exact
if not a.skip_hash:
    rows = []
    for s, m in MAN.items():
        x = m if s in FAKE_HASHED else m[m.label == 0]
        rows += [(s, p, int(l)) for p, l in zip(x.path, x.label)]
    R = pd.DataFrame(rows, columns=["set", "path", "label"])
    U = R.drop_duplicates("path").path.to_numpy()

    def h(p):
        b = open(p, "rb").read()
        img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        return hashlib.sha1(b).hexdigest(), hashlib.md5(img.tobytes()).hexdigest()
    with ThreadPoolExecutor(8) as ex:
        H = dict(zip(U, ex.map(h, U, chunksize=64)))
    R["sha1"] = R.path.map(lambda p: H[p][0]); R["pix"] = R.path.map(lambda p: H[p][1])
    print("hashed", len(U), "files", flush=True)
    out = []
    for key in ("sha1", "pix"):
        g = R.groupby(key)
        multi = g.filter(lambda x: x.path.nunique() > 1 or x.set.nunique() > 1 or x.label.nunique() > 1)
        for k, x in multi.groupby(key):
            out.append(dict(level=key, hash=k, n_files=x.path.nunique(), sets=";".join(sorted(x.set.unique())),
                            labels=";".join(map(str, sorted(x.label.unique()))), example=x.path.iloc[0]))
    E = pd.DataFrame(out)
    E.to_csv(f"{OUTD}/exact_dups.csv", index=False)
    md += ["## 1. Identical images", "", f"{len(U)} distinct crop files hashed ({len(R)} set memberships)."]
    if len(E):
        for key, nm in (("sha1", "identical bytes"), ("pix", "identical decoded pixels")):
            q = E[E.level == key]
            both = q[q.labels.str.contains(";")]
            diffp = q[q.n_files > 1]
            cross = q[q.sets.str.contains(";")]
            md.append(f"- {nm}: {len(q)} groups. Same image in both classes: {len(both)} groups; same image under different file names: "
                      f"{len(diffp)} groups; same image in more than one set: {len(cross)} groups.")
            if len(cross):
                c = cross.groupby("sets").size().sort_values(ascending=False)
                md.append("  - set combinations (top 12): " + "; ".join(f"{k} ({v})" for k, v in c.head(12).items()))
            if len(both):
                c = both.groupby("sets").size().sort_values(ascending=False)
                md.append("  - both classes, by set: " + "; ".join(f"{k} ({v})" for k, v in c.head(12).items()))
            if len(diffp):
                c = diffp.groupby("sets").size().sort_values(ascending=False)
                md.append("  - different file names, by set: " + "; ".join(f"{k} ({v})" for k, v in c.head(12).items()))
    md.append("")

# ---------------------------------------------------------------- 2. name-level video overlap (Celeb-DF family)
def cdf_videos(s, lab):
    x = MAN[s][MAN[s].label == lab]
    v = set()
    for p, sv in zip(x.path, x.source_video_id.astype(str)):
        for pat in (r"Celeb__id(\d+)_(\d{4})", r"Celeb-real_id(\d+)_(\d{4})"):
            mm = re.search(pat, p) or re.search(pat, sv)
            if mm:
                v.add(f"id{int(mm[1])}_{mm[2]}"); break
        else:
            mm = re.search(r"YT__(\d+)__", p) or re.search(r"YouTube-real_(\d+)", sv)
            if mm:
                v.add(f"yt{int(mm[1]):05d}")
    return v


cd_test, df40_r, cdpp_r = cdf_videos("celebdf", 0), cdf_videos("df40_fsgan", 0), cdf_videos("celebdfpp", 0)
fk_src = set()
for m in ["fsgan", "simswap", "blendface", "facedancer", "inswap", "uniface", "fomm", "lia", "tpsm", "wav2lip", "sadtalker"]:
    x = MAN[f"df40_{m}"]
    fk_src |= {f"id{int(q[0])}_{q[1]}" for q in x[x.label == 1].path.str.extract(r"/fake/id(\d+)_(?:id\d+_)?(\d{4})__").dropna().itertuples(index=False)}
NO = pd.DataFrame([
    dict(a="Celeb-DF test reals", b="DF40 shared Celeb-DF reals", n_a=len(cd_test), n_b=len(df40_r), shared=len(cd_test & df40_r)),
    dict(a="Celeb-DF test reals", b="Celeb-DF++ reals", n_a=len(cd_test), n_b=len(cdpp_r), shared=len(cd_test & cdpp_r)),
    dict(a="DF40 shared Celeb-DF reals", b="Celeb-DF++ reals", n_a=len(df40_r), n_b=len(cdpp_r), shared=len(df40_r & cdpp_r)),
    dict(a="Celeb-DF test reals", b="source videos of DF40 face-swap/reenact fakes", n_a=len(cd_test), n_b=len(fk_src), shared=len(cd_test & fk_src)),
])
NO.to_csv(f"{OUTD}/name_overlap.csv", index=False)
md += ["## 2. Shared Celeb-DF videos (from file names)", "", "| A | B | videos in A | videos in B | shared |", "|---|---|---|---|---|"]
md += [f"| {r.a} | {r.b} | {r.n_a} | {r.n_b} | {r.shared} |" for r in NO.itertuples()]
md.append("")
print(NO, flush=True)

# ---------------------------------------------------------------- 3. CLIP near-duplicates
dev = "cuda" if torch.cuda.is_available() else "cpu"
FE, META = {}, {}
for s in SETS:
    X = np.load(f"data/features/univfd_L14/eval_{s}.npy", mmap_mode="r")
    m = MAN[s]
    assert len(X) == len(m), s
    idx = np.flatnonzero((m.label == 0).to_numpy())
    p = m.path.to_numpy()[idx]
    _, first = np.unique(p, return_index=True)
    idx = idx[np.sort(first)]
    F = torch.from_numpy(np.asarray(X[idx], np.float32)).to(dev)
    FE[s] = torch.nn.functional.normalize(F, dim=1).half()
    META[s] = m.iloc[idx][["path", "eval_unit"]].reset_index(drop=True)
print("CLIP real features", {s: len(v) for s, v in FE.items()}, flush=True)


def nn_max(A, B, exclude=None):
    out = []
    for i in range(0, len(A), 4096):
        S = A[i:i + 4096] @ B.T
        if exclude is not None:
            S[exclude[i:i + 4096]] = -2
        out.append(S.max(1).values.float().cpu())
    return torch.cat(out).numpy()


# calibration: two different frames of the same video, and frames of other videos of the same set
cal = []
for s in ["celebdf", "dfdc", "dfd", "deepspeak", "ffpp_test"]:
    mt = META[s]; F = FE[s]
    u = mt.eval_unit.to_numpy()
    same, other = [], []
    for i in np.random.default_rng(0).permutation(len(u))[:2000]:
        sv = (u == u[i]); sv[i] = False
        sims = (F[i] @ F.T).float().cpu().numpy()
        if sv.any():
            same.append(sims[sv].max())
        other.append(sims[u != u[i]].max())
    cal.append(dict(set=s, same_video_median=np.median(same), same_video_p05=np.percentile(same, 5),
                    other_video_median=np.median(other), other_video_p95=np.percentile(other, 95), other_video_p99=np.percentile(other, 99)))
CAL = pd.DataFrame(cal)
print(CAL, flush=True)
TAU_SAME = float(CAL.same_video_p05.min())         # a cosine this high is typical of two frames of one video
TAU_DUP = 0.97                                     # near-identical image
rows = []
names = list(FE)
for sa in names:
    for sb in names:
        if sa == sb:
            continue
        v = nn_max(FE[sa], FE[sb])
        rows.append(dict(a=sa, b=sb, n_a=len(v), nn_median=float(np.median(v)), nn_p99=float(np.percentile(v, 99)),
                         share_ge_dup=float((v >= TAU_DUP).mean()), share_ge_same_video=float((v >= TAU_SAME).mean())))
C = pd.DataFrame(rows)
C.to_csv(f"{OUTD}/clip_nn.csv", index=False)
md += ["## 3. Near-duplicate real images (CLIP ViT-L/14 features)", "",
       f"Calibration (`clip_nn.csv`, below): the cosine between two frames of the same video has 5th percentile >= {TAU_SAME:.3f} in every "
       f"calibration set; near-identical = cosine >= {TAU_DUP}.", "",
       "| calibration set | same video, median | same video, 5th pct | other videos of the set, median best match | 95th | 99th |", "|---|---|---|---|---|---|"]
md += [f"| {r.set} | {r.same_video_median:.3f} | {r.same_video_p05:.3f} | {r.other_video_median:.3f} | {r.other_video_p95:.3f} | {r.other_video_p99:.3f} |"
       for r in CAL.itertuples()]
hit = C[(C.share_ge_same_video >= 0.01) | (C.share_ge_dup > 0)].sort_values("share_ge_same_video", ascending=False)
md += ["", f"Set pairs where at least 1% of A's real crops have a match in B at the same-video level (>= {TAU_SAME:.3f}) or any "
       "near-identical match (excluding the DF40 sets that share the same files, which match at 1.0 by construction):", "",
       "| A | B | A crops | share >= same-video level | share near-identical | median best cosine |", "|---|---|---|---|---|---|"]
SHARED_FILES = {f"df40_{m}" for m in ["DiT", "SiT", "StyleGAN3", "StyleGANXL", "blendface", "e4e", "facedancer", "fomm", "fsgan", "inswap",
                                      "lia", "pixart", "sadtalker", "sd2.1", "simswap", "tpsm", "uniface", "wav2lip"]}
REP = "df40_fsgan"
nm = lambda x: "DF40 Celeb-DF reals (18 sets)" if x == REP else x  # noqa: E731
for r in hit.itertuples():
    if (r.a in SHARED_FILES and r.a != REP) or (r.b in SHARED_FILES and r.b != REP):
        continue
    md.append(f"| {nm(r.a)} | {nm(r.b)} | {r.n_a} | {r.share_ge_same_video:.3f} | {r.share_ge_dup:.3f} | {r.nn_median:.3f} |")
md += ["", "Caveat: in DFDC, DFD and DeepSpeak the best match to a frame of ANOTHER video of the same set is already >= 0.95 (same actor, "
       "same room), so in those datasets a high CLIP cosine means 'same person and setting', not 'same video'. Sections 1 and 4 decide.", ""]

# ---------------------------------------------------------------- 4. ArcFace identity overlap
if not a.skip_arcface:
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"], providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(320, 320))

    def embed(path):
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        img = cv2.copyMakeBorder(img, 48, 48, 48, 48, cv2.BORDER_REPLICATE)
        f = app.get(img)
        if not f:
            return None
        return max(f, key=lambda q: (q.bbox[2] - q.bbox[0]) * (q.bbox[3] - q.bbox[1])).normed_embedding

    rng = np.random.default_rng(0)
    EMB = {}
    id_sets = [s for s in SETS if s not in SHARED_FILES] + ["df40_fsgan"]       # the 18 DF40 sets with shared reals: one entry
    for s in id_sets:
        mt = META[s]
        units = mt.eval_unit.unique()
        pick = rng.permutation(units)[:a.n]
        e, u = [], []
        for un in pick:
            x = mt[mt.eval_unit == un]
            v = embed(x.path.iloc[len(x) // 2])
            if v is not None:
                e.append(v); u.append(un)
        EMB[s] = (np.stack(e).astype(np.float32), np.array(u))
        print("arcface", s, len(e), flush=True)
    rows = []
    for sa in id_sets:
        Ea, ua = EMB[sa]
        for sb in id_sets:
            Eb, ub = EMB[sb]
            S = Ea @ Eb.T
            if sa == sb:
                S[ua[:, None] == ub[None, :]] = -2
            mx = S.max(1)
            rows.append(dict(a=sa, b=sb, n_a=len(Ea), share_ge_045=float((mx >= 0.45).mean()), median=float(np.median(mx))))
    A = pd.DataFrame(rows)
    A.to_csv(f"{OUTD}/arcface_overlap.csv", index=False)
    P = A.pivot(index="a", columns="b", values="share_ge_045").reindex(index=id_sets, columns=id_sets)
    lab = {s: s.replace("df40_", "") for s in id_sets}
    lab["df40_fsgan"] = "DF40 Celeb-DF reals"
    md += ["## 4. Same people across sets (ArcFace, real crops)", "",
           f"Share of A's sampled real crops (one per unit, up to {a.n}) whose best match among B's crops has cosine >= 0.45. Diagonal: "
           "match to another unit of the same set. Rows/columns: test sets; 'DF40 Celeb-DF reals' stands for the 18 DF40 sets that "
           "share them. Only cells >= 0.05 are printed.", "",
           "| A \\ B | " + " | ".join(lab[s] for s in id_sets) + " |", "|---" * (len(id_sets) + 1) + "|"]
    for sa in id_sets:
        md.append(f"| {lab[sa]} | " + " | ".join(f"{P.loc[sa, sb]:.2f}" if P.loc[sa, sb] >= 0.05 else "" for sb in id_sets) + " |")
    md.append("")
open(f"{OUTD}/shared_reals.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
