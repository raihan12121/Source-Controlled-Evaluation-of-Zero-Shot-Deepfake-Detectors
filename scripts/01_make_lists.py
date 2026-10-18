"""Phase P1 / Step 2: build one video list per VIDEO dataset (FF++, Celeb-DF, DFDC, DFD).

Output: data/lists/<dataset>.csv with columns
  dataset, path, kind, video_id, source_video_id, label, method, category, split, compression
- path is relative to the project root (forward slashes); kind is 'video'.
- label: 0 = real, 1 = fake.
- ALL ids are namespaced with the dataset name (ffpp_000, dfd_01__scene, ...).
- source_video_id links a fake to the real video it was made from (same-source pairing).
Pre-cropped sets (DFDCP, WildDeepfake, DF40) are handled in Step 4.

  python scripts/01_make_lists.py
"""
import csv
import json
import os
import sys
from collections import Counter

DS = "Datasets"
FF = f"{DS}/FaceForensics++ dataset(C23)/FaceForensics++_C23"
CELEB = f"{DS}/Caleb DF (V2)"
FF_TRAIN_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
FF_CATEGORY = {"Deepfakes": "fs", "FaceSwap": "fs", "FaceShifter": "fs", "Face2Face": "fr", "NeuralTextures": "fr"}
COLS = ["dataset", "path", "kind", "video_id", "source_video_id", "label", "method", "category", "split", "compression"]


def row(dataset, path, vid, src, label, method, category, split, comp):
    return dict(dataset=dataset, path=path, kind="video", video_id=vid, source_video_id=src, label=label,
                method=method, category=category, split=split, compression=comp)


def ffpp():
    rows = []
    for split in ("train", "val", "test"):
        pairs = json.load(open(f"{FF}/splits/{split}.json"))
        ids = sorted({x for pr in pairs for x in pr})
        for i in ids:  # real originals
            rows.append(row("ffpp", f"{FF}/original/{i}.mp4", f"ffpp_real_{i}", f"ffpp_{i}", 0, "real", "real", split, "c23"))
        methods = FF_TRAIN_METHODS + (["FaceShifter"] if split == "test" else [])  # FaceShifter = zero-shot, test only
        for a, b in pairs:
            for m in methods:
                for x, y in ((a, b), (b, a)):
                    # file x_y = target video x with the face of y; the fake is built from target video x
                    rows.append(row("ffpp", f"{FF}/{m}/{x}_{y}.mp4", f"ffpp_{m}_{x}_{y}", f"ffpp_{x}", 1, m,
                                    FF_CATEGORY[m], split, "c23"))
    return rows


def celebdf():
    rows = []
    for line in open(f"{CELEB}/List_of_testing_videos.txt"):
        if not line.strip():
            continue
        flag, rel = line.split()
        sub, name = rel.split("/")
        stem = name[:-4]
        real = flag == "1"  # NOTE: in the official list 1 = real, 0 = fake
        vid = f"celebdf_{sub}_{stem}"
        if real:
            src = f"celebdf_{sub}_{stem}"
        else:  # id{a}_id{b}_NNNN: built from a video of identity a
            src = f"celebdf_{stem.split('_')[0]}"
        rows.append(row("celebdf", f"{CELEB}/{rel}", vid, src, 0 if real else 1, "real" if real else "celeb-synthesis",
                        "real" if real else "fs", "test", "unknown"))
    return rows


def dfdc():
    rows = []
    for r in csv.DictReader(open("data/keep_lists/dfdc_keep.csv")):
        part, f = int(r["part"]), r["file"]
        stem = f[:-4]
        real = r["label"] == "REAL"
        src = stem if real else r["original"][:-4]
        rows.append(row("dfdc", f"{DS}/DFDC/dfdc_train_part_0{part}/dfdc_train_part_{part}/{f}", f"dfdc_{stem}", f"dfdc_{src}",
                        0 if real else 1, "real" if real else "dfdc", "real" if real else "fs", "test", "unknown"))
    return rows


def dfd():
    rows = []
    man = f"{DS}/DFD/DFD_manipulated_sequences/DFD_manipulated_sequences"
    org = f"{DS}/DFD/DFD_original sequences"
    for f in sorted(os.listdir(man)):
        stem = f[:-4]  # 01_02__exit_phone_room__YVGY8LOK  -> target actor 01, scene exit_phone_room
        actors, scene = stem.split("__")[0], stem.split("__")[1]
        rows.append(row("dfd", f"{man}/{f}", f"dfd_{stem}", f"dfd_{actors.split('_')[0]}__{scene}", 1, "dfd", "fs", "test", "c23"))
    for f in sorted(os.listdir(org)):
        stem = f[:-4]  # 01__exit_phone_room
        rows.append(row("dfd", f"{org}/{f}", f"dfd_real_{stem}", f"dfd_{stem}", 0, "real", "real", "test", "c23"))
    return rows


def validate(name, rows):
    errs = []
    if len({r["video_id"] for r in rows}) != len(rows):
        errs.append("duplicate video_id")
    if len({r["path"] for r in rows}) != len(rows):
        errs.append("duplicate path")
    miss = [r["path"] for r in rows if not os.path.exists(r["path"])]
    if miss:
        errs.append(f"{len(miss)} paths missing, e.g. {miss[0]}")
    if any(not r["video_id"].startswith(name + "_") or not r["source_video_id"].startswith(name + "_") for r in rows):
        errs.append("ids not namespaced")
    per = {}
    for r in rows:  # a source video must live in exactly one split
        per.setdefault(r["source_video_id"], set()).add(r["split"])
    multi = [k for k, v in per.items() if len(v) > 1]
    if multi:
        errs.append(f"{len(multi)} source ids span several splits, e.g. {multi[0]}")
    return errs


def main():
    os.makedirs("data/lists", exist_ok=True)
    allerr = []
    for name, fn in (("ffpp", ffpp), ("celebdf", celebdf), ("dfdc", dfdc), ("dfd", dfd)):
        rows = fn()
        errs = validate(name, rows)
        with open(f"data/lists/{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            w.writerows(rows)
        c = Counter((r["split"], r["label"]) for r in rows)
        print(f"{name}: {len(rows)} videos  (split,label)->count: {dict(sorted(c.items()))}  methods: {dict(Counter(r['method'] for r in rows))}")
        # same-source pairing coverage: fakes whose source video exists as a real in the same split
        reals = {(r["source_video_id"], r["split"]) for r in rows if r["label"] == 0}
        fakes = [r for r in rows if r["label"] == 1]
        paired = sum((r["source_video_id"], r["split"]) in reals for r in fakes)
        print(f"   fakes with a real source video in the same split: {paired}/{len(fakes)}")
        if errs:
            allerr += [f"{name}: {e}" for e in errs]
    print("PROBLEMS:", allerr or "none")
    sys.exit(1 if allerr else 0)


if __name__ == "__main__":
    main()
