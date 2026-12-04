"""Phase P1 / Step 4: ingest the PRE-CROPPED datasets (DFDCP, WildDeepfake, DF40) as 224x224 PNG + manifest parts.

These sets already contain face crops, so no detection is run; every image is brought to 224x224 with the same
helper (`saneclip.data.faces.to224`): non-square images are centre-cropped to a square first, then shrunk with
INTER_AREA (or enlarged with INTER_CUBIC).

DF40 specifics
  * 12 methods; at most --cap (default 2000) fake and --cap real images per method, chosen with a fixed seed;
    the selection is saved to data/lists/df40_selected.csv.
  * Known 'cdf' methods use the shared DF40 Celeb-DF real frames; test-only methods use their own real folder.
  * Two variants are written: 'std' (dataset df40_<method>) and 'matched' (dataset df40m_<method>): every image is
    shrunk to 128x128 and enlarged to 224, so real and fake have the same effective resolution (DF40 itself warns
    that a real/fake resolution gap can invert AUROC).

  python scripts/03_ingest_precropped.py --which dfdcp wild df40
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from saneclip.data.faces import laplacian_var, sample_frame_indices, to224  # noqa: E402

COLS = ["path", "dataset", "split", "label", "video_id", "source_video_id", "method", "category", "frame_idx",
        "orig_w", "orig_h", "compression", "det_score", "face_px", "lap_var", "roll_deg"]
DS = "Datasets"
EXT = (".png", ".jpg", ".jpeg")
OUT = "data/processed"


def walk_imgs(root):
    out = []
    for dp, _, fn in os.walk(root):
        out += [os.path.join(dp, f) for f in fn if f.lower().endswith(EXT)]
    return sorted(out)


def lp(path: str) -> str:
    """Windows long-path safe form (some DF40 file names push the full path over 260 characters)."""
    if os.name == "nt":
        p = os.path.abspath(path)
        return p if p.startswith("\\\\?\\") else "\\\\?\\" + p
    return path


def short_key(key: str, limit: int = 90) -> str:
    """Keep output file names short and unique: long names become <md5 prefix>_<tail>."""
    if len(key) <= limit:
        return key
    return hashlib.md5(key.encode("utf-8")).hexdigest()[:16] + "_" + key[-24:]


UNREADABLE: list[str] = []


def process(task):
    """task = (src, dst, mode). Returns (orig_w, orig_h, lap_var) or None if the source cannot be decoded."""
    src, dst, mode = task
    try:
        buf0 = np.fromfile(lp(src), dtype=np.uint8)
        img = cv2.imdecode(buf0, cv2.IMREAD_COLOR) if buf0.size else None  # empty/truncated file -> unreadable
    except (OSError, cv2.error):
        img = None
    if img is None:
        UNREADABLE.append(src)
        return None
    h, w = img.shape[:2]
    out = to224(img, mode)
    os.makedirs(os.path.dirname(lp(dst)), exist_ok=True)
    ok, buf = cv2.imencode(".png", out)
    if not ok:
        raise RuntimeError(f"PNG encode failed for {src}")
    buf.tofile(lp(dst))
    if not os.path.exists(lp(dst)):
        raise RuntimeError(f"write failed for {dst}")
    return w, h, laplacian_var(out)


def run_tasks(tasks, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(process, tasks, chunksize=32))


def row(path, dataset, label, vid, src, method, category, frame, w, h, comp, lv, split="test"):
    return dict(path=path.replace("\\", "/"), dataset=dataset, split=split, label=label, video_id=vid, source_video_id=src,
                method=method, category=category, frame_idx=frame, orig_w=w, orig_h=h, compression=comp,
                det_score="", face_px=min(w, h), lap_var=round(lv, 2), roll_deg="")


def write_manifest(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    c = Counter((r["dataset"], r["label"]) for r in rows)
    print(f"  wrote {path}: {len(rows)} rows  {dict(sorted(c.items()))}", flush=True)


# ---------------------------------------------------------------- DFDCP
def run_dfdcp():
    base = f"{DS}/deepfake-benchmark-dfdcp"
    j = json.load(open(f"{base}/dataset.json"))
    entry = {(k.split("/")[0], os.path.splitext(os.path.basename(k))[0]): v for k, v in j.items()}
    tasks, meta = [], []
    for r in csv.DictReader(open("data/keep_lists/dfdcp_test_keep.csv")):
        sub, d = r["subset"], r["frame_dir"]
        e = entry[(sub, d)]
        label = 1 if e["label"] == "fake" else 0
        real_src = re.sub(r"_\d+$", "", d)  # original video '1003254_A_001' -> source '1003254_A'
        src = f"dfdcp_{e['source_video']}" if label else f"dfdcp_{real_src}"
        files = sorted(os.listdir(f"{base}/{sub}/frames/{d}"))
        for i in sample_frame_indices(len(files), 32):
            fn = files[i]
            vid = f"dfdcp_{sub}_{d}"  # subset in the id: method_A and method_B contain identically named fake videos
            dst = f"{OUT}/dfdcp/{vid}/{fn}"
            tasks.append((f"{base}/{sub}/frames/{d}/{fn}", dst, "std"))
            meta.append((dst, label, vid, src, "dfdcp" if label else "real", "fs" if label else "real",
                         int(os.path.splitext(fn)[0]) if os.path.splitext(fn)[0].isdigit() else i, "png"))
    print(f"DFDCP: {len(tasks)} frames from {len({m[2] for m in meta})} videos", flush=True)
    res = run_tasks(tasks)
    rows = [row(m[0], "dfdcp", m[1], m[2], m[3], m[4], m[5], m[6], r[0], r[1], m[7], r[2]) for m, r in zip(meta, res) if r]
    print(f"  unreadable sources skipped: {sum(r is None for r in res)}", flush=True)
    write_manifest(f"{OUT}/dfdcp/manifest_part.csv", rows)


# ---------------------------------------------------------------- WildDeepfake
def run_wild():
    base = f"{DS}/Wild deepfake/test"
    tasks, meta = [], []
    for lab, label in (("fake", 1), ("real", 0)):
        for fn in sorted(os.listdir(f"{base}/{lab}")):
            if not fn.lower().endswith(EXT):
                continue
            a, b = os.path.splitext(fn)[0].split("_")[:2]
            dst = f"{OUT}/wild/{lab}/{fn}"
            tasks.append((f"{base}/{lab}/{fn}", dst, "std"))
            # first filename token = sequence/group id (approximate video grouping, see MASTER_PIPELINE Step 4)
            meta.append((dst, label, f"wild_{lab}_{a}", f"wild_{lab}_{a}", "wild" if label else "real", "other" if label else "real",
                         int(b) if b.isdigit() else 0, os.path.splitext(fn)[1][1:].lower()))
    print(f"WildDeepfake test: {len(tasks)} images", flush=True)
    res = run_tasks(tasks)
    rows = [row(m[0], "wild", m[1], m[2], m[3], m[4], m[5], m[6], r[0], r[1], m[7], r[2]) for m, r in zip(meta, res) if r]
    print(f"  unreadable sources skipped: {sum(r is None for r in res)}", flush=True)
    write_manifest(f"{OUT}/wild/manifest_part.csv", rows)


# ---------------------------------------------------------------- DF40
T = f"{DS}/DF40/DF40 test"
REAL_CDF = f"{DS}/DF40/Celeb-DF-v2_real_data_for_DF40/Celeb-DF-v2"
# method: (category, fake root, real spec, video_level)   real spec: 'cdf' (shared Celeb-DF reals) or a folder
DF40 = {
    "CollabDiff": ("fe", f"{T}/CollabDiff/CollabDiff/fake", f"{T}/CollabDiff/CollabDiff/real", False),
    "MidJourney": ("efs_diffusion", f"{T}/MidJourney/MidJourney/fake", f"{T}/MidJourney/MidJourney/real", False),
    # category assumed: whichfaceisreal.com serves StyleGAN2 faces (verify against the DF40 paper)
    "whichfaceisreal": ("efs_gan", f"{T}/whichfaceisreal/whichfaceisreal/fake", f"{T}/whichfaceisreal/whichfaceisreal/real", False),
    "styleclip": ("fe", f"{T}/styleclip/styleclip/fake", f"{T}/styleclip/styleclip/real", False),
    "deepfacelab": ("fs", f"{T}/deepfacelab/deepfacelab/fake/frames", f"{T}/deepfacelab/deepfacelab/real/frames", True),
    "heygen": ("fr", f"{T}/heygen/heygen_new/fake/frames", f"{T}/heygen/heygen_new/real", True),
    "sd2.1": ("efs_diffusion", f"{T}/sd2.1/sd2.1/cdf", "cdf", False),
    "DiT": ("efs_diffusion", f"{T}/DiT/DiT/cdf", "cdf", False),
    "pixart": ("efs_diffusion", f"{T}/pixart/pixart/cdf", "cdf", False),
    "StyleGANXL": ("efs_gan", f"{T}/StyleGANXL/StyleGANXL/cdf", "cdf", False),
    "simswap": ("fs", f"{T}/simswap/cdf/frames", "cdf", True),
    "sadtalker": ("fr", f"{T}/sadtalker/cdf/frames", "cdf", True),
    # --- 12 more methods (added 2026-10-25); same conventions as the first 12, Celeb-DF domain only ('cdf' subfolder)
    "SiT": ("efs_diffusion", f"{T}/SiT/SiT/cdf", "cdf", False),
    "StyleGAN3": ("efs_gan", f"{T}/StyleGAN3/StyleGAN3/cdf", "cdf", False),
    "e4e": ("fe", f"{T}/e4e/e4e/e4e/cdf", "cdf", False),                  # fakes are the GAN inversions in <Celeb|YouTube>-real/inversions
    "blendface": ("fs", f"{T}/blendface/blendface/cdf/frames", "cdf", True),
    "facedancer": ("fs", f"{T}/facedancer/cdf/frames", "cdf", True),
    "fsgan": ("fs", f"{T}/fsgan/cdf/frames", "cdf", True),
    "inswap": ("fs", f"{T}/inswap/cdf/frames", "cdf", True),
    "uniface": ("fs", f"{T}/uniface/uniface/cdf/frames", "cdf", True),
    "fomm": ("fr", f"{T}/fomm/cdf/frames", "cdf", True),
    "lia": ("fr", f"{T}/lia/cdf/frames", "cdf", True),
    "tpsm": ("fr", f"{T}/tpsm/cdf/frames", "cdf", True),
    "wav2lip": ("fr", f"{T}/wav2lip/cdf/frames", "cdf", True),
}


def group_of(path, root):
    """(group, stem): group = first folder under root that contains images (video folder) or '' if flat."""
    rel = os.path.relpath(path, root).replace("\\", "/").split("/")
    return "/".join(rel[:-1]).replace("/", "_"), os.path.splitext(rel[-1])[0]


def sample(files, cap, rng):
    if len(files) <= cap:
        return list(files)
    idx = np.sort(rng.choice(len(files), cap, replace=False))
    return [files[i] for i in idx]


def run_df40(cap, only=None):
    rng = np.random.default_rng(0)
    sel_rows, plans = [], []
    # shared real pool for the 'cdf' methods (Celeb + YouTube real frames), sampled once
    pool = [("Celeb", f) for f in walk_imgs(f"{REAL_CDF}/Celeb-real/frames")] + \
           [("YT", f) for f in walk_imgs(f"{REAL_CDF}/YouTube-real/frames")]
    pool_sel = sample(pool, cap, rng)
    print(f"DF40 shared Celeb-DF real pool: {len(pool)} images -> {len(pool_sel)} selected", flush=True)
    for m, (cat, froot, rspec, video_level) in DF40.items():
        if only and m not in only:
            continue
        fakes = sample(walk_imgs(froot), cap, np.random.default_rng(sum(map(ord, m))))  # deterministic per-method seed
        if rspec == "cdf":
            reals = [(sub, f, f"{REAL_CDF}/{'Celeb-real' if sub == 'Celeb' else 'YouTube-real'}/frames") for sub, f in pool_sel]
            real_tag = "_real_cdf"
        else:
            reals = [("own", f, rspec) for f in sample(walk_imgs(rspec), cap, np.random.default_rng(sum(map(ord, m)) + 1))]
            real_tag = f"{m}/real"
        plans.append((m, cat, froot, fakes, reals, real_tag, video_level))
        print(f"  {m:16s} fake {len(fakes):5d}  real {len(reals):5d}  ({cat}, {'video' if video_level else 'image'}-level ids)", flush=True)

    for variant, mode, dsname in (("std", "std", "df40"), ("matched", "matched", "df40m")):
        for m, cat, froot, fakes, reals, real_tag, video_level in plans:
            ds = f"{dsname}_{m}"
            tasks, meta = [], []
            for f in fakes:
                g, stem = group_of(f, froot)
                key = short_key(f"{g}__{stem}" if g else stem)
                dst = f"{OUT}/{dsname}/{m}/fake/{key}.png"
                vid = f"{ds}_{g}" if (video_level and g) else f"{ds}_{key}"
                tasks.append((f, dst, mode))
                meta.append((dst, 1, vid, vid, m, cat, 0, os.path.splitext(f)[1][1:].lower()))
            for sub, f, rroot in reals:
                g, stem = group_of(f, rroot)
                key = short_key(f"{sub}__{g}__{stem}" if g else f"{sub}__{stem}")
                dst = f"{OUT}/{dsname}/{real_tag}/{key}.png"
                vid = f"{ds}_real_{sub}_{g}" if (video_level and g) else f"{ds}_real_{key}"
                tasks.append((f, dst, mode))
                meta.append((dst, 0, vid, vid, "real", "real", 0, os.path.splitext(f)[1][1:].lower()))
            # shared real images (cdf methods) are written once per variant: skip re-processing duplicates
            seen, uniq = set(), []
            for t in tasks:
                if t[1] not in seen:
                    seen.add(t[1]); uniq.append(t)
            res_u = dict(zip([t[1] for t in uniq], run_tasks(uniq)))
            rows = [row(mt[0], ds, mt[1], mt[2], mt[3], mt[4], mt[5], mt[6], *res_u[mt[0]][:2], mt[7], res_u[mt[0]][2])
                    for mt in meta if res_u[mt[0]]]
            skipped = sum(res_u[mt[0]] is None for mt in meta)
            if skipped:
                print(f"  {ds}: {skipped} unreadable sources skipped", flush=True)
            write_manifest(f"{OUT}/{dsname}/{m}/manifest_part.csv", rows)
            if variant == "std":
                for (src_f, dst, _), mt in zip(tasks, meta):
                    sel_rows.append(dict(method=m, label=mt[1], src_path=src_f.replace("\\", "/"), std_path=dst))
    os.makedirs("data/lists", exist_ok=True)
    with open("data/lists/df40_unreadable.txt", "w") as f:
        f.write("\n".join(sorted(set(UNREADABLE))))
    print(f"unreadable DF40 source files skipped: {len(set(UNREADABLE))} (listed in data/lists/df40_unreadable.txt)")
    keep_old = []
    if only and os.path.exists("data/lists/df40_selected.csv"):
        import pandas as _pd
        old = _pd.read_csv("data/lists/df40_selected.csv")
        keep_old = old[~old.method.isin(only)].to_dict("records")
    with open("data/lists/df40_selected.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "label", "src_path", "std_path"])
        w.writeheader()
        w.writerows(keep_old + sel_rows)
    print(f"wrote data/lists/df40_selected.csv ({len(sel_rows)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", nargs="+", default=["dfdcp", "wild", "df40"], choices=["dfdcp", "wild", "df40"])
    ap.add_argument("--cap", type=int, default=2000, help="max images per class per DF40 method")
    ap.add_argument("--methods", nargs="*", default=None, help="process only these DF40 methods (default: all)")
    a = ap.parse_args()
    if "dfdcp" in a.which:
        run_dfdcp()
    if "wild" in a.which:
        run_wild()
    if "df40" in a.which:
        run_df40(a.cap, set(a.methods) if a.methods else None)


if __name__ == "__main__":
    main()
