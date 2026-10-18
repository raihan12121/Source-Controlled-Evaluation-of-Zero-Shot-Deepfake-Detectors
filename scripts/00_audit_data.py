"""Phase P0 / Step 1: integrity audit of everything under Datasets/. Read-only.

Writes data/audit_report.json and prints a summary. Exit code 1 if any hard check fails.
  python scripts/00_audit_data.py [--sample 12] [--root Datasets]
"""
import argparse
import collections
import json
import os
import random
import sys

import cv2
from PIL import Image

FF = "FaceForensics++ dataset(C23)/FaceForensics++_C23"
METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter"]
IMG = (".png", ".jpg", ".jpeg")
problems: list[str] = []


def check(cond: bool, msg: str) -> bool:
    if not cond:
        problems.append(msg)
    return cond


def video_ok(p: str) -> bool:
    c = cv2.VideoCapture(p)
    ok, _ = c.read()
    c.release()
    return bool(ok)


def img_ok(p: str):
    try:
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            return im.size
    except Exception:
        return None


def walk_imgs(root: str) -> list[str]:
    out = []
    for dp, _, fn in os.walk(root):
        out += [os.path.join(dp, f) for f in fn if f.lower().endswith(IMG)]
    return out


def audit(root: str, n: int) -> dict:
    os.chdir(root)
    R: dict = {}
    rng = random.Random(0)

    # ---- FF++
    orig = sorted(x[:-4] for x in os.listdir(f"{FF}/original"))
    r = {"originals": len(orig)}
    check(len(orig) == 1000, "FF++ originals != 1000")
    for m in METHODS + ["DeepFakeDetection"]:
        names = os.listdir(f"{FF}/{m}")
        r[m] = len(names)
        if m in METHODS:
            check(len(names) == 1000, f"FF++ {m} != 1000")
    sp = {s: json.load(open(f"{FF}/splits/{s}.json")) for s in ("train", "val", "test")}
    ids = {s: {x for pr in sp[s] for x in pr} for s in sp}
    r["split_videos"] = {s: len(v) for s, v in ids.items()}
    check(not (ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"]), "FF++ splits overlap")
    check({len(ids[s]) for s in ids} == {720, 140} or r["split_videos"] == {"train": 720, "val": 140, "test": 140}, "FF++ split sizes")
    miss = sum(not os.path.exists(f"{FF}/{m}/{a}_{b}.mp4") or not os.path.exists(f"{FF}/{m}/{b}_{a}.mp4")
               for s in sp for a, b in sp[s] for m in METHODS)
    r["missing_manipulated_for_split_pairs"] = miss
    check(miss == 0, "FF++ manipulated files missing for split pairs")
    bad = 0
    for m in ["original"] + METHODS:
        for f in rng.sample(os.listdir(f"{FF}/{m}"), n):
            bad += not video_ok(f"{FF}/{m}/{f}")
    r["sample_unreadable"] = bad
    check(bad == 0, "FF++ unreadable videos")
    R["ffpp"] = r

    # ---- Celeb-DF
    lines = [l.split() for l in open("Caleb DF (V2)/List_of_testing_videos.txt") if l.strip()]
    r = {"test_videos": len(lines), "label_counts(1=real,0=fake)": dict(collections.Counter(l[0] for l in lines))}
    check(len(lines) == 518, "Celeb-DF test list != 518")
    miss = [l[1] for l in lines if not os.path.exists("Caleb DF (V2)/" + l[1])]
    r["listed_but_missing"] = len(miss)
    check(not miss, "Celeb-DF listed videos missing")
    r["sample_unreadable"] = sum(not video_ok("Caleb DF (V2)/" + l[1]) for l in rng.sample(lines, n))
    check(r["sample_unreadable"] == 0, "Celeb-DF unreadable")
    R["celebdf"] = r

    # ---- DFDC
    tot = collections.Counter()
    nopair = 0
    allp = []
    for i in range(5):
        d = f"DFDC/dfdc_train_part_0{i}/dfdc_train_part_{i}"
        meta = json.load(open(f"{d}/metadata.json"))
        present = {x for x in os.listdir(d) if x.endswith(".mp4")}
        for k in present:
            tot[meta[k]["label"]] += 1
            if meta[k]["label"] == "FAKE" and meta[k]["original"] not in present:
                nopair += 1
            allp.append(f"{d}/{k}")
    keep = sum(1 for _ in open("../data/keep_lists/dfdc_keep.csv")) - 1
    r = {"videos": dict(tot), "fakes_without_real_original": nopair, "keep_list_rows": keep}
    check(nopair == 0, "DFDC fakes lost their real original")
    check(sum(tot.values()) == keep, "DFDC on-disk count != keep-list")
    r["sample_unreadable"] = sum(not video_ok(p) for p in rng.sample(allp, n))
    check(r["sample_unreadable"] == 0, "DFDC unreadable")
    R["dfdc"] = r

    # ---- DFDCP
    base = "deepfake-benchmark-dfdcp"
    keepd = {(row.split(",")[0], row.split(",")[1].strip()) for row in list(open("../data/keep_lists/dfdcp_test_keep.csv"))[1:]}
    disk = {s: set(os.listdir(f"{base}/{s}/frames")) for s in ("method_A", "method_B", "original_videos")}
    on = {(s, d) for s, v in disk.items() for d in v}
    r = {"video_folders_on_disk": len(on), "keep_list": len(keep_d := keepd), "on_disk_not_in_keep": len(on - keepd),
         "keep_missing_on_disk": len(keepd - on)}
    check(not (on - keepd) and not (keepd - on), "DFDCP disk != keep-list")
    r["sample_unreadable"] = 0
    for s, d in rng.sample(sorted(on), n):
        fs = sorted(os.listdir(f"{base}/{s}/frames/{d}"))
        r["sample_unreadable"] += img_ok(f"{base}/{s}/frames/{d}/{fs[0]}") is None
    check(r["sample_unreadable"] == 0, "DFDCP unreadable")
    R["dfdcp"] = r

    # ---- DFD
    a = set(os.listdir(f"{FF}/DeepFakeDetection"))
    b = set(os.listdir("DFD/DFD_manipulated_sequences/DFD_manipulated_sequences"))
    ident = sum(os.path.getsize(f"{FF}/DeepFakeDetection/{x}") == os.path.getsize(f"DFD/DFD_manipulated_sequences/DFD_manipulated_sequences/{x}") for x in sorted(a & b))
    r = {"manipulated": len(b), "original": len(os.listdir("DFD/DFD_original sequences")), "ffpp_copy": len(a),
         "ffpp_copy_files_same_size_as_standalone": ident}
    check(ident == len(a & b), "DFD standalone differs from FF++ copy")
    R["dfd"] = r

    # ---- WildDeepfake test
    r = {}
    for lab in ("fake", "real"):
        fs = os.listdir(f"Wild deepfake/test/{lab}")
        r[lab] = len(fs)
        r[f"{lab}_groups(first filename token)"] = len({f.split("_")[0] for f in fs})
        r[f"{lab}_sample_unreadable"] = sum(img_ok(f"Wild deepfake/test/{lab}/{f}") is None for f in rng.sample(fs, n))
    check(r["fake_sample_unreadable"] + r["real_sample_unreadable"] == 0, "Wild unreadable")
    R["wild_test"] = r

    # ---- FFHQ
    fs = sorted(os.listdir("FFHQ"))
    R["ffhq"] = {"images": len(fs), "sample_unreadable": sum(img_ok(f"FFHQ/{f}") is None for f in rng.sample(fs, n)),
                 "size_first": img_ok(f"FFHQ/{fs[0]}")}
    check(R["ffhq"]["sample_unreadable"] == 0, "FFHQ unreadable")

    # ---- DF40
    T = "DF40/DF40 test"
    groups = {
        "CollabDiff": (f"{T}/CollabDiff/CollabDiff/fake", f"{T}/CollabDiff/CollabDiff/real"),
        "MidJourney": (f"{T}/MidJourney/MidJourney/fake", f"{T}/MidJourney/MidJourney/real"),
        "whichfaceisreal": (f"{T}/whichfaceisreal/whichfaceisreal/fake", f"{T}/whichfaceisreal/whichfaceisreal/real"),
        "styleclip": (f"{T}/styleclip/styleclip/fake", f"{T}/styleclip/styleclip/real"),
        "deepfacelab": (f"{T}/deepfacelab/deepfacelab/fake", f"{T}/deepfacelab/deepfacelab/real"),
        "heygen": (f"{T}/heygen/heygen_new/fake", f"{T}/heygen/heygen_new/real"),
        "sd2.1": (f"{T}/sd2.1/sd2.1/cdf/Celeb-real", None),
        "DiT": (f"{T}/DiT/DiT/cdf/Fake_from_Celeb-real", None),
        "pixart": (f"{T}/pixart/pixart/cdf/Fake_from_Celeb-real", None),
        "StyleGANXL": (f"{T}/StyleGANXL/StyleGANXL/cdf/Fake_from_Celeb-real", None),
        "simswap": (f"{T}/simswap/cdf/frames", None),
        "sadtalker": (f"{T}/sadtalker/cdf/frames", None),
    }
    real_root = "DF40/Celeb-DF-v2_real_data_for_DF40/Celeb-DF-v2/Celeb-real/frames"
    r = {}
    for k, (fk, rl) in groups.items():
        fl = walk_imgs(fk)
        rl_files = walk_imgs(rl) if rl else None
        sz = lambda L: dict(collections.Counter(img_ok(p) for p in rng.sample(L, min(n, len(L)))).most_common(2))
        r[k] = {"fake_images": len(fl), "fake_sizes": sz(fl)}
        if rl_files is not None:
            r[k].update(real_images=len(rl_files), real_sizes=sz(rl_files))
        else:
            r[k].update(real_images="(Celeb-DF real data folder)", real_sizes={(256, 256): "(Celeb-DF real data folder)"})
        check(len(fl) > 0, f"DF40 {k} has no fake images")
    rr = walk_imgs(real_root)
    r["_celebdf_real_for_df40"] = {"images": len(rr), "sizes": dict(collections.Counter(img_ok(p) for p in rng.sample(rr, n)).most_common(2))}
    check(len(rr) > 0, "DF40 Celeb-DF real data empty")
    R["df40"] = {k: {a: (str(b) if isinstance(b, dict) else b) for a, b in v.items()} for k, v in r.items()}
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="Datasets")
    ap.add_argument("--sample", type=int, default=12)
    a = ap.parse_args()
    project = os.getcwd()
    rep = audit(a.root, a.sample)
    os.chdir(project)
    rep["problems"] = problems
    os.makedirs("data", exist_ok=True)
    json.dump(rep, open("data/audit_report.json", "w"), indent=2, default=str)
    print(json.dumps({k: v for k, v in rep.items() if k != "df40"}, indent=1, default=str))
    print("DF40:", json.dumps(rep["df40"], default=str)[:1500])
    print("PROBLEMS:", problems or "none")
    sys.exit(1 if problems else 0)
