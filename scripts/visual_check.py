"""Contact sheets of random crops per (dataset, label, method) so crops can be inspected by eye.

  python scripts/visual_check.py --manifest data/processed_pilot/ffpp/manifest_part.csv --out data/visual_check --n 24
Also prints extraction statistics (detection/rejection rates, face size, sharpness quantiles).
"""
import argparse
import csv
import os
from collections import defaultdict

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--log", default=None, help="extract_log.csv (default: next to the manifest)")
    ap.add_argument("--out", default="data/visual_check")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--cols", type=int, default=8)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.manifest)))
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], "real" if r["label"] == "0" else "fake")].append(r)
    for (ds, lab), g in groups.items():
        pick = [g[i] for i in rng.choice(len(g), min(a.n, len(g)), replace=False)]
        tiles = [cv2.resize(cv2.imread(r["path"]), (112, 112), interpolation=cv2.INTER_AREA) for r in pick]
        while len(tiles) % a.cols:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)])
        p = f"{a.out}/{ds}_{lab}.png"
        cv2.imwrite(p, sheet)
        print("wrote", p, f"({len(g)} crops available)")
    lp = a.log or os.path.join(os.path.dirname(a.manifest), "extract_log.csv")
    if os.path.exists(lp):
        L = list(csv.DictReader(open(lp)))
        tot = lambda k: sum(int(r[k]) for r in L)
        s = tot("n_sampled")
        print(f"videos={len(L)} sampled_frames={s} decoded={tot('n_decoded')} saved={tot('n_saved')} "
              f"no_face={tot('n_no_face')} small={tot('n_small')} blurry={tot('n_blurry')}")
        zero = [r["video_id"] for r in L if int(r["n_saved"]) == 0]
        print(f"videos with 0 saved crops: {len(zero)} {zero[:5]}")
        print(f"seconds/video: mean {np.mean([float(r['seconds']) for r in L]):.2f}")
    fp = np.array([float(r["face_px"]) for r in rows]); lv = np.array([float(r["lap_var"]) for r in rows])
    q = lambda x: [round(float(v), 1) for v in np.percentile(x, [0, 1, 5, 50, 95])]
    print("face_px percentiles (0,1,5,50,95):", q(fp))
    print("lap_var percentiles (0,1,5,50,95):", q(lv))


if __name__ == "__main__":
    main()
