"""Phase P1 / Step 3: video list -> aligned 224x224 lossless face crops + manifest part.

Same recipe for every dataset: 32 uniformly spaced frames per video, RetinaFace (insightface buffalo_l,
detection module) on GPU, largest face, roll alignment, 1.3x margin, 224x224 PNG.
Rejection-only quality filter (face shorter side < --min_face px, Laplacian variance < --min_lapvar).
NO quality-based frame selection.

Resumable: videos already present in the output manifest are skipped.

  python scripts/02_extract_faces.py --list data/lists/ffpp.csv --out data/processed/ffpp
  pilot:  ... --limit 50 --out data/processed_pilot/ffpp          (stratified by label, seeded)
"""
import argparse
import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

import torch  # noqa: F401  (must be imported before onnxruntime so torch's CUDA DLLs are used)
import onnxruntime as ort

ort.preload_dlls()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from saneclip.data.faces import align_crop, laplacian_var, roll_angle, sample_frame_indices  # noqa: E402

MAN_COLS = ["path", "dataset", "split", "label", "video_id", "source_video_id", "method", "category", "frame_idx",
            "orig_w", "orig_h", "compression", "det_score", "face_px", "lap_var", "roll_deg"]
LOG_COLS = ["video_id", "path", "n_frames_meta", "n_sampled", "n_decoded", "n_no_face", "n_small", "n_blurry", "n_saved",
            "seconds"]


def decode_frames(path: str, k: int):
    """Sequentially decode the video and keep k uniformly spaced frames (robust to wrong frame-count metadata)."""
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = set(sample_frame_indices(n, k).tolist())
    frames, i = [], 0
    last = max(want) if want else -1
    while i <= last:
        if not cap.grab():
            break
        if i in want:
            ok, f = cap.retrieve()
            if ok:
                frames.append((i, f))
        i += 1
    cap.release()
    return n, len(want), frames


def pick_largest(faces):
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="pilot: stratified-by-label random subset of N videos")
    ap.add_argument("--min_face", type=int, default=80)
    ap.add_argument("--min_lapvar", type=float, default=0.0,
                    help="sharpness rejection threshold; DISABLED by default (pilot showed it rejects fakes more than "
                         "reals in DFDC: 8.1%% vs 1.4%%, i.e. label-correlated selection). lap_var is still logged.")
    ap.add_argument("--max_roll", type=float, default=45.0, help="no rotation if |eye-line angle| exceeds this (profile faces)")
    ap.add_argument("--det_size", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefetch", type=int, default=3)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.list)))
    if a.limit:
        rng = np.random.default_rng(a.seed)
        sel = []
        for lab in ("0", "1"):
            grp = [r for r in rows if r["label"] == lab]
            take = min(len(grp), a.limit // 2)
            sel += [grp[i] for i in rng.choice(len(grp), take, replace=False)]
        rows = sel
    os.makedirs(a.out, exist_ok=True)
    man_path, log_path = f"{a.out}/manifest_part.csv", f"{a.out}/extract_log.csv"
    done = set()
    if os.path.exists(log_path):
        done = {r["video_id"] for r in csv.DictReader(open(log_path))}
    todo = [r for r in rows if r["video_id"] not in done]
    print(f"{len(rows)} videos in list, {len(done)} already done, {len(todo)} to process", flush=True)

    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"],
                       providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(a.det_size, a.det_size))

    new_man = not os.path.exists(man_path)
    new_log = not os.path.exists(log_path)
    fm, fl = open(man_path, "a", newline=""), open(log_path, "a", newline="")
    wm, wl = csv.DictWriter(fm, fieldnames=MAN_COLS), csv.DictWriter(fl, fieldnames=LOG_COLS)
    if new_man:
        wm.writeheader()
    if new_log:
        wl.writeheader()

    dec = ThreadPoolExecutor(2)   # video decoding (cv2 releases the GIL)
    wr = ThreadPoolExecutor(4)    # PNG writing
    t_start = time.time()
    futs = [dec.submit(decode_frames, r["path"], a.frames) for r in todo[: a.prefetch]]
    nxt = a.prefetch
    saved_total = 0
    for vi, r in enumerate(todo):
        t0 = time.time()
        n_meta, n_sampled, frames = futs[vi].result()
        futs[vi] = None
        if nxt < len(todo):
            futs.append(dec.submit(decode_frames, todo[nxt]["path"], a.frames))
            nxt += 1
        vdir = f"{a.out}/{r['video_id']}"
        os.makedirs(vdir, exist_ok=True)
        no_face = small = blurry = saved = 0
        pend = []
        for fi, img in frames:
            faces = app.get(img)
            if not faces:
                no_face += 1
                continue
            f = pick_largest(faces)
            fpx = float(min(f.bbox[2] - f.bbox[0], f.bbox[3] - f.bbox[1]))
            if fpx < a.min_face:
                small += 1
                continue
            crop = align_crop(img, f.bbox, f.kps, max_roll=a.max_roll)
            lv = laplacian_var(crop)
            if a.min_lapvar > 0 and lv < a.min_lapvar:
                blurry += 1
                continue
            p = f"{vdir}/{fi:05d}.png".replace("\\", "/")
            pend.append(wr.submit(cv2.imwrite, p, crop))
            wm.writerow(dict(path=p, dataset=r["dataset"], split=r["split"], label=r["label"], video_id=r["video_id"],
                             source_video_id=r["source_video_id"], method=r["method"], category=r["category"],
                             frame_idx=fi, orig_w=img.shape[1], orig_h=img.shape[0], compression=r["compression"],
                             det_score=round(float(f.det_score), 4), face_px=round(fpx, 1), lap_var=round(lv, 2),
                             roll_deg=round(roll_angle(f.kps), 1)))
            saved += 1
        for p in pend:
            p.result()
        saved_total += saved
        wl.writerow(dict(video_id=r["video_id"], path=r["path"], n_frames_meta=n_meta, n_sampled=n_sampled,
                         n_decoded=len(frames), n_no_face=no_face, n_small=small, n_blurry=blurry, n_saved=saved,
                         seconds=round(time.time() - t0, 2)))
        fm.flush(); fl.flush()
        if (vi + 1) % 25 == 0 or vi + 1 == len(todo):
            el = time.time() - t_start
            print(f"[{vi + 1}/{len(todo)}] saved {saved_total} crops, {el / 60:.1f} min elapsed, "
                  f"ETA {el / (vi + 1) * (len(todo) - vi - 1) / 60:.1f} min", flush=True)
    fm.close(); fl.close()


if __name__ == "__main__":
    main()
