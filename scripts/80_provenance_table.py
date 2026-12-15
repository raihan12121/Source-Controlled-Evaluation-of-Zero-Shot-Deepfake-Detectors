"""Phase 2.1 / 2.4 (paper/AUDIT_draft_v4.md): one provenance row per test set, computed from the manifests, the source lists and the
stored crop files. Nothing is changed.

Computed columns
  real / fake raw source root     from data/lists/*.csv (videos) or data/lists/df40_selected.csv (DF40 images)
  crops, eval units, source units (`boot_unit`), identities (`cv_group`) per class   src/saneclip/provenance.py
  native size per class           manifest orig_w x orig_h (median and range): size of the source frame or image before cropping
  source format per class         manifest `compression` field (what the source file was: c23 / h264 / jpg / png / unknown)
  face size per class             manifest face_px (median)
  stored format per class         extension of the crop files, and for a sample of 40 crops per class: PNG chunk layout, zlib level
                                  (FLEVEL bits of the stream header), median file size, and whether re-encoding the decoded pixels
                                  with OpenCV's default PNG writer gives the same bytes (i.e. the crop was written by the same encoder)
  real-fake source overlap        share of fake source units / identities that also occur among the reals of the same set
  FF++ train identity overlap     from outputs/tables/identity_overlap.csv (scripts/59) where that set was measured
  official split                  where the raw metadata gives one (DFDC part folders, DFDCP dataset.json, Celeb-DF test list)
Columns that need the dataset papers (codec history of the raw data, what the generator was given, licence) are written as
"needs documentation" rather than filled from memory.

  python scripts/80_provenance_table.py
Output: outputs/tables/phase2/provenance_table.csv, provenance_table.md, stored_format.csv
"""
import json
import os
import re
import struct
import sys
import zlib  # noqa: F401  (documents that the FLEVEL bits are zlib's)

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from saneclip.provenance import load  # noqa: E402

OUTD = "outputs/tables/phase2"
os.makedirs(OUTD, exist_ok=True)
DF40 = ("CollabDiff DiT MidJourney StyleGANXL deepfacelab heygen pixart sadtalker sd2.1 simswap styleclip whichfaceisreal SiT StyleGAN3 "
        "e4e blendface facedancer fsgan inswap uniface fomm lia tpsm wav2lip").split()
SETS = ["ffpp_test", "ffpp_faceshifter", "celebdf", "dfdcp", "dfdc", "dfd", "wild", "deepspeak"] + [f"df40_{m}" for m in DF40] + ["celebdfpp"]
ROLE = {"ffpp_test": "in-domain reference", "ffpp_faceshifter": "in-domain reference", "celebdfpp": "Section 5.8 (21 generator sets)"}
CLUSTER = {s: s for s in SETS}
for m in ["DiT", "SiT", "StyleGAN3", "StyleGANXL", "blendface", "e4e", "facedancer", "fomm", "fsgan", "inswap", "lia", "pixart", "sadtalker",
          "sd2.1", "simswap", "tpsm", "uniface", "wav2lip"]:
    CLUSTER[f"df40_{m}"] = "celebdf_pool"
CLUSTER["celebdf"] = CLUSTER["celebdfpp"] = "celebdf_pool"
CLUSTER["df40_CollabDiff"] = CLUSTER["df40_styleclip"] = "celeba_like"
CLUSTER["ffpp_test"] = CLUSTER["ffpp_faceshifter"] = "ffpp"
FAM = {"celebdf": "face-swap", "dfdcp": "face-swap", "dfdc": "face-swap", "dfd": "face-swap", "wild": "wild", "deepspeak": "wild",
       "ffpp_test": "mixed (FF++ 4 methods)", "ffpp_faceshifter": "face-swap", "celebdfpp": "face-swap / reenact / talking"}
for m, f in {"deepfacelab": "face-swap", "simswap": "face-swap", "blendface": "face-swap", "facedancer": "face-swap", "fsgan": "face-swap",
             "inswap": "face-swap", "uniface": "face-swap", "heygen": "reenact", "sadtalker": "reenact", "fomm": "reenact", "lia": "reenact",
             "tpsm": "reenact", "wav2lip": "reenact", "CollabDiff": "editing", "styleclip": "editing", "e4e": "editing"}.items():
    FAM[f"df40_{m}"] = f
for s in SETS:
    FAM.setdefault(s, "synthesis")

# ---------------------------------------------------------------- raw source roots
LISTS = {k: pd.read_csv(f"data/lists/{k}.csv", dtype=str) for k in ("celebdf", "dfdc", "dfd", "ffpp", "celebdfpp")}
SEL = pd.read_csv("data/lists/df40_selected.csv", dtype=str)


def root(paths, depth):
    r = paths.str.replace("\\", "/").str.split("/").str[:depth].str.join("/").value_counts()
    return "; ".join(f"{k} ({v})" for k, v in r.head(3).items()) + (f"; +{len(r) - 3} more" if len(r) > 3 else "")


def raw_roots(s, man):
    if s.startswith("df40_"):
        x = SEL[SEL.method == s[5:]]
        return root(x[x.label == "0"].src_path, 4), root(x[x.label == "1"].src_path, 4)
    key = {"ffpp_test": "ffpp", "ffpp_faceshifter": "ffpp"}.get(s, s)
    if key in LISTS:
        L = LISTS[key]
        vids = set(man.video_id)
        L = L[L.video_id.isin(vids)]
        return root(L[L.label == "0"].path, 3), root(L[L.label == "1"].path, 3)
    return {"dfdcp": ("Datasets/deepfake-benchmark-dfdcp (pre-cropped)",) * 2, "wild": ("Datasets/Wild deepfake/test (pre-cropped)",) * 2,
            "deepspeak": ("DeepSpeak v2 remote archives (annotations in Datasets/DeepSpeak_v2)",) * 2}.get(s, ("?", "?"))


def official_split(s, man):
    if s == "dfdc":
        p = LISTS["dfdc"][LISTS["dfdc"].video_id.isin(set(man.video_id))].path.str.extract(r"(dfdc_train_part_\d+)")[0]
        return "DFDC TRAINING data: " + ", ".join(f"{k} ({v})" for k, v in p.value_counts().sort_index().items())
    if s == "dfdcp":
        j = json.load(open("Datasets/deepfake-benchmark-dfdcp/dataset.json"))
        key = {k.split("/")[0] + "_" + os.path.splitext(os.path.basename(k))[0]: v for k, v in j.items()}   # method_A_<file name>
        sp = man.drop_duplicates("video_id").video_id.str.replace("^dfdcp_", "", regex=True).map(lambda v: key.get(v, {}).get("set", "not found"))
        return "dataset.json set: " + ", ".join(f"{k} ({v})" for k, v in sp.value_counts().items())
    if s in ("celebdf", "celebdfpp", "ffpp_test", "ffpp_faceshifter"):
        key = {"ffpp_test": "ffpp", "ffpp_faceshifter": "ffpp"}.get(s, s)
        L = LISTS[key][LISTS[key].video_id.isin(set(man.video_id))]
        return "list split: " + ", ".join(f"{k} ({v})" for k, v in L.split.value_counts().items())
    if s.startswith("df40_"):
        return "DF40 test release"
    return "manifest split: " + ", ".join(f"{k} ({v})" for k, v in man.drop_duplicates("video_id").split.value_counts().items())


# ---------------------------------------------------------------- stored format
def png_info(path):
    b = open(path, "rb").read()
    if b[:8] != b"\x89PNG\r\n\x1a\n":
        return dict(sig="not PNG", size=len(b))
    i, chunks, ihdr, idat = 8, [], None, b""
    while i < len(b):
        n = struct.unpack(">I", b[i:i + 4])[0]; t = b[i + 4:i + 8].decode("latin1")
        if t == "IHDR":
            ihdr = b[i + 8:i + 8 + n]
        if t == "IDAT":
            idat += b[i + 8:i + 8 + n]
        chunks.append(t); i += 12 + n
    seq = []
    for c in chunks:
        if not seq or seq[-1] != c:
            seq.append(c)
    w, h, depth, ctype = struct.unpack(">IIBB", ihdr[:10])
    flevel = (idat[1] >> 6) if len(idat) > 1 else -1
    img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
    same = cv2.imencode(".png", img)[1].tobytes() == b
    return dict(sig="-".join(seq), size=len(b), wh=f"{w}x{h}", depth=depth, ctype=ctype, flevel=flevel, cv2_default_identical=same)


rng = np.random.default_rng(0)
FMT, ROWS = [], []
idov = pd.read_csv("outputs/tables/identity_overlap.csv").set_index("set")
IDOV_KEY = {"celebdf": "celebdf", "dfdcp": "dfdcp", "dfdc": "dfdc", "dfd": "dfd", "wild": "wild", "deepspeak": "deepspeak",
            "df40_CollabDiff": "df40 CollabDiff reals", "df40_deepfacelab": "df40 deepfacelab reals", "df40_heygen": "df40 heygen reals",
            "df40_MidJourney": "df40 MidJourney reals", "ffpp_test": "ffpp_test (baseline)", "ffpp_faceshifter": "ffpp_test (baseline)"}
for m in ["DiT", "SiT", "StyleGAN3", "StyleGANXL", "blendface", "e4e", "facedancer", "fomm", "fsgan", "inswap", "lia", "pixart", "sadtalker",
          "sd2.1", "simswap", "tpsm", "uniface", "wav2lip"]:
    IDOV_KEY[f"df40_{m}"] = "df40 shared Celeb-DF reals"
for s in SETS:
    man = load(s)
    man["path"] = man.path.astype(str).str.replace("\\", "/")
    r = {"set": s, "role": ROLE.get(s, "test set (30)"), "family": FAM[s], "source_cluster": CLUSTER[s]}
    rr, fr = raw_roots(s, man)
    r["real_raw_source"], r["fake_raw_source"] = rr, fr
    r["official_split"] = official_split(s, man)
    for lab, nm in ((0, "real"), (1, "fake")):
        x = man[man.label == lab]
        r[f"{nm}_crops"] = len(x); r[f"{nm}_units"] = x.eval_unit.nunique(); r[f"{nm}_source_units"] = x.boot_unit.nunique()
        r[f"{nm}_identity_groups"] = x.cv_group.nunique()
        w, h = x.orig_w.astype(float), x.orig_h.astype(float)
        r[f"{nm}_native_wh"] = f"{w.median():.0f}x{h.median():.0f}" + ("" if w.nunique() == 1 and h.nunique() == 1 else
                                                                        f" ({w.min():.0f}-{w.max():.0f} x {h.min():.0f}-{h.max():.0f})")
        r[f"{nm}_source_format"] = "; ".join(f"{k} ({v})" for k, v in x.compression.astype(str).value_counts().items())
        r[f"{nm}_face_px"] = round(float(x.face_px.astype(float).median()), 1) if x.face_px.notna().any() else np.nan
        r[f"{nm}_stored_ext"] = "; ".join(f"{k} ({v})" for k, v in x.path.str.extract(r"\.(\w+)$")[0].value_counts().items())
        pick = x.path.drop_duplicates().to_numpy()
        pick = pick[rng.permutation(len(pick))[:40]]
        info = pd.DataFrame([png_info(p) for p in pick])
        for _, q in info.iterrows():
            FMT.append(dict(set=s, cls=nm, **q.to_dict()))
        r[f"{nm}_png_layout"] = "; ".join(f"{k} ({v})" for k, v in info.sig.value_counts().items())
        r[f"{nm}_zlib_level"] = "; ".join(f"{k} ({v})" for k, v in info.flevel.value_counts().items()) if "flevel" in info else ""
        r[f"{nm}_cv2_identical"] = f"{int(info.get('cv2_default_identical', pd.Series(dtype=bool)).sum())}/{len(info)}"
        r[f"{nm}_median_kb"] = round(float(info["size"].median()) / 1024, 1)
        r[f"{nm}_stored_wh"] = "; ".join(f"{k} ({v})" for k, v in info.wh.value_counts().items()) if "wh" in info else ""
    rs, fs = set(man[man.label == 0].boot_unit), set(man[man.label == 1].boot_unit)
    rg, fg = set(man[man.label == 0].cv_group), set(man[man.label == 1].cv_group)
    r["fake_source_units_also_real"] = f"{len(fs & rs)}/{len(fs)}"
    r["fake_identities_also_real"] = f"{len(fg & rg)}/{len(fg)}"
    r["provenance_known_fake"] = round(float(man[man.label == 1].provenance_known.mean()), 3)
    k = IDOV_KEY.get(s)
    r["ffpp_train_identity_share_ge_045"] = idov.loc[k, "share_ge_045"] if k in idov.index else np.nan
    r["ffpp_train_identity_note"] = (f"scripts/59 row '{k}' (n = {idov.loc[k, 'n']})" if k in idov.index else "not measured")
    for c in ("raw_codec_history", "generator_input", "licence_access"):
        r[c] = "needs documentation"
    ROWS.append(r)
    print(s, r["real_units"], r["fake_units"], r["official_split"][:80], flush=True)

T = pd.DataFrame(ROWS)
T.to_csv(f"{OUTD}/provenance_table.csv", index=False)
pd.DataFrame(FMT).to_csv(f"{OUTD}/stored_format.csv", index=False)

md = ["# Provenance table (Phase 2.1 / 2.4)", "",
      "Computed by scripts/80_provenance_table.py from the manifests, source lists and stored files. Native size = source frame or image "
      "before cropping (manifest orig_w x orig_h, median). Source format = manifest `compression` field. Every crop is stored as a 224x224 "
      "PNG; the stored-format columns test whether the encoder differs by class (sample of 40 crops per class). Columns that need the dataset "
      "papers are in the CSV as 'needs documentation'.", "",
      "## A. Sources and units", "",
      "| set | role | family | cluster | official split used | real units (crops) | fake units (crops) | real / fake source units | real / fake identities | fake sources also real | fake identities also real |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for _, r in T.iterrows():
    md.append(f"| {r.set} | {r.role} | {r.family} | {r.source_cluster} | {r.official_split} | {r.real_units} ({r.real_crops}) | "
              f"{r.fake_units} ({r.fake_crops}) | {r.real_source_units} / {r.fake_source_units} | {r.real_identity_groups} / {r.fake_identity_groups} | "
              f"{r.fake_source_units_also_real} | {r.fake_identities_also_real} |")
md += ["", "## B. Resolution and format per class", "",
       "| set | real native | fake native | real source format | fake source format | real face px | fake face px | stored: same PNG encoder both classes? | real / fake median KB |",
       "|---|---|---|---|---|---|---|---|---|"]
for _, r in T.iterrows():
    same = (r.real_png_layout == r.fake_png_layout) and (r.real_zlib_level == r.fake_zlib_level)
    enc = f"{'yes' if same else 'NO'} (layout {r.real_png_layout} / {r.fake_png_layout}; zlib {r.real_zlib_level} / {r.fake_zlib_level}; cv2-identical {r.real_cv2_identical} / {r.fake_cv2_identical})"
    md.append(f"| {r.set} | {r.real_native_wh} | {r.fake_native_wh} | {r.real_source_format} | {r.fake_source_format} | {r.real_face_px} | "
              f"{r.fake_face_px} | {enc} | {r.real_median_kb} / {r.fake_median_kb} |")
md += ["", "## C. Raw sources", "", "| set | real raw source | fake raw source | FF++-train identity share (cos >= 0.45) |", "|---|---|---|---|"]
for _, r in T.iterrows():
    md.append(f"| {r.set} | {r.real_raw_source} | {r.fake_raw_source} | {r.ffpp_train_identity_share_ge_045} ({r.ffpp_train_identity_note}) |")
open(f"{OUTD}/provenance_table.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
print("wrote", OUTD)
