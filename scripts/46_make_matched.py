"""WP1 counterfactual: build per-set resolution-matched (and compression-matched) versions of the DF40 test sets.

For each DF40 method the target side is the SMALLER of the median native (square) sides of its real and fake images.
Every image of BOTH classes is centre-cropped to a square, resampled to that target side (INTER_AREA when shrinking,
INTER_CUBIC when enlarging), optionally JPEG-encoded at quality 75, and then enlarged/shrunk to 224 with the same call.
So real and fake end with the same effective resolution, the same final resampling and (variant 'pj') the same
compression. Unlike the fixed-128 'df40m' variant, no information is thrown away below the pair's own minimum.

Variants: df40p_<method>  (pair-min resolution)      df40pj_<method>  (pair-min + JPEG q75)
Inputs : data/lists/df40_selected.csv (raw source <-> std crop), data/manifests/eval_df40_<method>.csv
Outputs: data/processed/df40p[j]/<method>/{real,fake}/*.png and data/manifests/eval_df40p[j]_<method>.csv

  python scripts/46_make_matched.py [--workers 6]
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
OUT = "data/processed"


def lp(path):
    if os.name == "nt":
        p = os.path.abspath(path)
        return p if p.startswith("\\\\?\\") else "\\\\?\\" + p
    return path


def square(img):
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s]


def resize_to(img, side):
    s = img.shape[0]
    if s == side:
        return img
    return cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA if s > side else cv2.INTER_CUBIC)


def make(task):
    src, dst, side, jpeg = task
    buf = np.fromfile(lp(src), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    if img is None:
        return False
    img = resize_to(square(img), side)
    if jpeg:
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    img = resize_to(img, 224) if side >= 224 else cv2.resize(img, (224, 224), interpolation=cv2.INTER_CUBIC)
    os.makedirs(os.path.dirname(lp(dst)), exist_ok=True)
    ok, out = cv2.imencode(".png", img)
    out.tofile(lp(dst))
    return os.path.exists(lp(dst))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--methods", nargs="*", default=None, help="only these DF40 methods (default: all)")
    a = ap.parse_args()
    sel = pd.read_csv("data/lists/df40_selected.csv")
    std2src = dict(zip(sel.std_path, sel.src_path))
    for m in sorted(sel.method.unique()):
        if a.methods and m not in a.methods:
            continue
        man = pd.read_csv(f"data/manifests/eval_df40_{m}.csv", dtype=str)
        side_real = int(np.median(np.minimum(man[man.label == "0"].orig_w.astype(int), man[man.label == "0"].orig_h.astype(int))))
        side_fake = int(np.median(np.minimum(man[man.label == "1"].orig_w.astype(int), man[man.label == "1"].orig_h.astype(int))))
        side = min(side_real, side_fake)
        for tag, jpeg in (("df40p", False), ("df40pj", True)):
            tasks, paths = [], []
            for p, lab in zip(man.path, man.label):
                src = std2src.get(p)
                if src is None:
                    paths.append(None)
                    continue
                dst = f"{OUT}/{tag}/{m}/{'fake' if lab == '1' else 'real'}/{os.path.basename(p)}"
                tasks.append((src, dst, side, jpeg))
                paths.append(dst)
            with ThreadPoolExecutor(a.workers) as ex:
                ok = dict(zip([t[1] for t in tasks], ex.map(make, tasks, chunksize=32)))
            out = man.copy()
            out["path"] = paths
            out["dataset"] = f"{tag}_{m}"
            out = out[out.path.notna() & out.path.map(lambda q: ok.get(q, False))]
            out.to_csv(f"data/manifests/eval_{tag}_{m}.csv", index=False)
            print(f"{tag}_{m:16s} target side {side:4d} (real {side_real}, fake {side_fake})  rows {len(out)}/{len(man)}", flush=True)


if __name__ == "__main__":
    main()
