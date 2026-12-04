"""Phase 3.1 (audit item M13): re-crop the Celeb-DF test frames with each external detector's OFFICIAL crop geometry.

The paper evaluates every external detector on our 224 x 224 crops (square, 1.3 x the detector box, roll-aligned), upsampled
to the detector's input size. This script cuts, from the same raw video frames (same frame indices as eval_celebdf.csv),
  dfb  DeepfakeBench geometry (preprocessing/preprocess.py, img_align_crop): 5-point similarity alignment to the ArcFace
       template, scale 1.3, 256 x 256 at native resolution. Used by the 12 DeepfakeBench detectors, Xception,
       Forensics Adapter (256) and Effort (resized to 224 by its loader).
  sbi  Self-Blended Images geometry (src/inference/preprocess.py + utils/funcs.crop_face, phase='test'): the detector box
       widened by w/8 and h/8 on each side, not squared, resized to 380 x 380.

What is NOT official here (stated in PHASE3_RESULTS.md): the face detector and landmarks. DeepfakeBench uses dlib with the
81-point predictor (points 37, 44, 30, 49, 55), SBI uses RetinaFace-ResNet50; neither model file is on this machine, so both
crops use the insightface buffalo_l detector (bbox + 5 keypoints) that made our own crops. DeepfakeBench also drops a frame
when dlib finds no face in the aligned crop; that check is not applied. SBI keeps every face >= half the largest; we keep the
largest face only, as in our pipeline.

  python scripts/82_official_crops.py            -> data/processed_official/celebdf/{dfb,sbi}/<video>/<frame>.png
                                                    outputs/phase3/official/manifests/eval_celebdf_{dfb,sbi}.csv
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from skimage import transform as trans

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.chdir(ROOT)
OUT = "data/processed_official/celebdf"
MAN = "outputs/phase3/official/manifests"


def dfb_crop(img, kps, res=256, scale=1.3):
    """DeepfakeBench img_align_crop, copied verbatim apart from the landmark source."""
    dst = np.array([[30.2946, 51.6963], [65.5318, 51.5014], [48.0252, 71.7366], [33.5493, 92.3655], [62.7299, 92.2041]],
                   dtype=np.float32)
    dst[:, 0] += 8.0
    dst[:, 0] = dst[:, 0] * res / 112
    dst[:, 1] = dst[:, 1] * res / 112
    margin = res * (scale - 1) / 2.0
    dst += margin
    dst *= res / (res + 2 * margin)
    tform = trans.SimilarityTransform()
    tform.estimate(kps.astype(np.float32), dst)
    out = cv2.warpAffine(img, tform.params[0:2, :], (res, res))
    return cv2.resize(out, (res, res))


def sbi_crop(img, bbox, res=380):
    """SBI crop_face(crop_by_bbox=True, phase='test'): margins w/4*0.5 and h/4*0.5 on every side, then resize."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in bbox]
    w, h = x1 - x0, y1 - y0
    wm, hm = w / 8, h / 8
    ya, yb = max(0, int(y0 - hm)), min(H, int(y1 + hm) + 1)
    xa, xb = max(0, int(x0 - wm)), min(W, int(x1 + wm) + 1)
    return cv2.resize(img[ya:yb, xa:xb], (res, res))


def decode(path, idxs):
    cap = cv2.VideoCapture(path)
    want, last, out, i = set(idxs), max(idxs), {}, 0
    while i <= last:
        if not cap.grab():
            break
        if i in want:
            ok, f = cap.retrieve()
            if ok:
                out[i] = f
        i += 1
    cap.release()
    return out


def main():
    man = pd.read_csv("data/manifests/eval_celebdf.csv", dtype={"video_id": str})
    lst = pd.read_csv("data/lists/celebdf.csv", dtype={"video_id": str}).set_index("video_id")["path"]
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"],
                       providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    os.makedirs(MAN, exist_ok=True)
    vids = list(man.groupby("video_id", sort=False))
    rows = {"dfb": [], "sbi": []}
    n_noface = n_nofile = 0
    dec = ThreadPoolExecutor(3)
    wr = ThreadPoolExecutor(4)
    PRE = 6                                    # decode a few videos ahead only (full-HD frames are large)
    futs = [dec.submit(decode, lst[v], g.frame_idx.astype(int).tolist()) for v, g in vids[:PRE]]
    for k, (v, g) in enumerate(vids):
        frames = futs[k].result()
        if k + PRE < len(vids):
            v2, g2 = vids[k + PRE]
            futs.append(dec.submit(decode, lst[v2], g2.frame_idx.astype(int).tolist()))
        for _, r in g.iterrows():
            fi = int(r.frame_idx)
            img = frames.get(fi)
            if img is None:
                n_nofile += 1
                continue
            faces = app.get(img)
            if not faces:
                n_noface += 1
                continue
            f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            for kind, crop in (("dfb", dfb_crop(img, f.kps)), ("sbi", sbi_crop(img, f.bbox))):
                p = f"{OUT}/{kind}/{v}/{fi:05d}.png"
                os.makedirs(os.path.dirname(p), exist_ok=True)
                wr.submit(cv2.imwrite, p, crop)
                rows[kind].append({**r.to_dict(), "path": p, "orig_path": r.path})
        futs[k] = None
        if k % 50 == 0:
            print(f"{k}/{len(vids)} videos, no face {n_noface}, undecodable {n_nofile}", flush=True)
    wr.shutdown(wait=True)
    for kind, rr in rows.items():
        pd.DataFrame(rr).to_csv(f"{MAN}/eval_celebdf_{kind}.csv", index=False)
    print(f"done: {len(man)} manifest rows, {len(rows['dfb'])} cropped, no face {n_noface}, undecodable {n_nofile}")


if __name__ == "__main__":
    sys.exit(main())
