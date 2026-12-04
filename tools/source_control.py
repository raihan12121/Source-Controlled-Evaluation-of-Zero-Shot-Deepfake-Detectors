"""source_control: check whether a real-vs-fake test set can be solved WITHOUT looking at the forgery.

Two commands, both working on a plain CSV with columns  path,label  (label 0 = real, 1 = fake) and optionally
video_id (frames of one video are kept in the same cross-validation fold).

  probe  : trains one gradient-boosted classifier per group of low-level features (colour, sharpness, frequency,
           compression, border-only) and on all of them, with grouped 5-fold cross-validation, and reports AUROC.
           0.5 = the set cannot be separated by that kind of cue; well above 0.5 = a shortcut is available.
  match  : writes a resolution- and compression-matched copy of the set: every image (both classes) is centre-cropped
           to a square, resampled to the smaller of the two classes' median native sizes, JPEG-encoded at the same
           quality, and resized to the output size with the same call.

  python tools/source_control.py probe --csv my_set.csv [--n 1000] [--out report.json]
  python tools/source_control.py match --csv my_set.csv --out_dir matched/ [--size 224] [--jpeg 75]

Report the probe AUROCs next to any detector AUROC on that set, and evaluate on the matched copy as well.
(Matching removes resolution/compression cues only; population differences between real and fake sources remain.)
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("leak_probes", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "47_leak_probes.py"))
lp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lp)


def cmd_probe(a):
    df = pd.read_csv(a.csv)
    df["video_id"] = df.get("video_id", pd.Series(range(len(df)))).astype(str)
    d = pd.concat([g.sample(min(len(g), a.n), random_state=0) for _, g in df.groupby("label")]).reset_index(drop=True)
    with ThreadPoolExecutor(a.workers) as ex:
        X = np.stack(list(ex.map(lp.feats, d.path, chunksize=32)))
    y, grp = d.label.to_numpy().astype(int), d.video_id.to_numpy()
    rep = {"csv": a.csv, "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum())}
    for name, sl in lp.GROUPS.items():
        rep[name] = round(lp.cv_auroc(X[:, sl], y, grp), 4)
    rep["all"] = round(lp.cv_auroc(X, y, grp), 4)
    rep["verdict"] = "clean" if rep["all"] < 0.6 else ("borderline" if rep["all"] < 0.7 else "leaky")
    print(json.dumps(rep, indent=1))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)


def _square(img):
    h, w = img.shape[:2]
    s = min(h, w)
    return img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]


def _resize(img, side):
    s = img.shape[0]
    return img if s == side else cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA if s > side else cv2.INTER_CUBIC)


def cmd_match(a):
    df = pd.read_csv(a.csv)
    sizes = []
    for p in df.path:
        im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        sizes.append(min(im.shape[:2]) if im is not None else np.nan)
    df["native"] = sizes
    side = int(min(df[df.label == 0].native.median(), df[df.label == 1].native.median()))
    os.makedirs(a.out_dir, exist_ok=True)

    def one(args):
        i, p, lab = args
        im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        im = _resize(_square(im), side)
        if a.jpeg > 0:
            im = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, a.jpeg])[1], cv2.IMREAD_COLOR)
        im = _resize(im, a.size)
        q = os.path.join(a.out_dir, f"{'fake' if lab == 1 else 'real'}_{i:07d}.png")
        cv2.imencode(".png", im)[1].tofile(q)
        return q

    with ThreadPoolExecutor(a.workers) as ex:
        out = list(ex.map(one, zip(range(len(df)), df.path, df.label)))
    m = df.drop(columns=["native"]).assign(path=out)
    m.to_csv(os.path.join(a.out_dir, "matched.csv"), index=False)
    print(f"matched {len(m)} images at native side {side} (real median {df[df.label == 0].native.median():.0f}, "
          f"fake median {df[df.label == 1].native.median():.0f}), JPEG {a.jpeg or 'off'} -> {a.out_dir}/matched.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--csv", required=True)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", default="")
    m = sub.add_parser("match")
    m.add_argument("--csv", required=True)
    m.add_argument("--out_dir", required=True)
    m.add_argument("--size", type=int, default=224)
    m.add_argument("--jpeg", type=int, default=75)
    m.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    cmd_probe(a) if a.cmd == "probe" else cmd_match(a)


if __name__ == "__main__":
    main()
