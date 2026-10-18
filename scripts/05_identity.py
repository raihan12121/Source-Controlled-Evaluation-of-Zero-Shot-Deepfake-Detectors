"""Phase P1 / Step 6: ArcFace identity embeddings -> PCA(64) fit on TRAIN crops only.

The identity of a crop is the identity of the face actually shown (a face-swap fake carries the swapped-in identity),
measured with ArcFace (insightface buffalo_l recognition). Our crops are loosely cropped (1.3x margin), so each crop is
padded and passed through the normal detect+align+embed path.

Outputs
  data/identity_arcface512.npz : paths, emb (float16, n x 512, L2-normalised), ok
  data/identity_pca64.npz      : paths, vecs (n x 64), ok, pca_mean, pca_components, explained_variance_ratio
(PCA is fit on rows with split == train only; other rows are projected with the same PCA.)

  python scripts/05_identity.py --manifests data/processed/ffpp/manifest_part.csv data/processed/ffpp_recon/manifest_part.csv
"""
import argparse
import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

import torch  # noqa: F401  (before onnxruntime so torch's CUDA DLLs are used)
import onnxruntime as ort

ort.preload_dlls()
from insightface.app import FaceAnalysis  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402


def read(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=["train"], help="which splits to embed (PCA is always fit on train)")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N rows")
    ap.add_argument("--out_prefix", default="data/identity")
    a = ap.parse_args()

    rows = []
    for m in a.manifests:
        rows += [r for r in csv.DictReader(open(m)) if r["split"] in a.splits]
    if a.limit:
        rows = rows[:a.limit]
    print(f"{len(rows)} crops to embed", flush=True)

    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"],
                       providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(320, 320))

    emb = np.zeros((len(rows), 512), np.float16)
    ok = np.zeros(len(rows), bool)

    def work(i):
        img = read(rows[i]["path"])
        img = cv2.copyMakeBorder(img, 48, 48, 48, 48, cv2.BORDER_REPLICATE)  # give the detector some context
        faces = app.get(img)
        if not faces:
            return i, None
        f = max(faces, key=lambda z: (z.bbox[2] - z.bbox[0]) * (z.bbox[3] - z.bbox[1]))
        return i, f.normed_embedding

    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        for n, (i, e) in enumerate(ex.map(work, range(len(rows)), chunksize=16)):
            if e is not None:
                emb[i] = e.astype(np.float16)
                ok[i] = True
            if (n + 1) % 5000 == 0:
                el = time.time() - t0
                print(f"  {n + 1}/{len(rows)}  {el / 60:.1f} min, ETA {el / (n + 1) * (len(rows) - n - 1) / 60:.1f} min", flush=True)
    paths = np.array([r["path"] for r in rows])
    print(f"faces recognised: {ok.mean():.4f}  ({(~ok).sum()} crops without a face)", flush=True)

    # --- sanity checks: same-video similarity vs different-video similarity; real vs its reconstruction
    e32 = emb.astype(np.float32)
    vid = np.array([r["video_id"] for r in rows])
    src = np.array([r["source_video_id"] for r in rows])
    rng = np.random.default_rng(0)
    idx = np.flatnonzero(ok)
    pairs = rng.choice(idx, (4000, 2))
    same_src = src[pairs[:, 0]] == src[pairs[:, 1]]
    cos = (e32[pairs[:, 0]] * e32[pairs[:, 1]]).sum(1)
    print(f"mean cosine, same source video: {cos[same_src].mean():.3f} (n={same_src.sum()})  |  different: {cos[~same_src].mean():.3f}", flush=True)

    # --- PCA fit on train rows only
    split = np.array([r["split"] for r in rows])
    fit = ok & (split == "train")
    pca = PCA(a.k, random_state=0).fit(e32[fit])
    vecs = pca.transform(e32).astype(np.float32)
    vecs[~ok] = 0.0
    print(f"PCA({a.k}) fit on {fit.sum()} train crops, explained variance {pca.explained_variance_ratio_.sum():.3f}", flush=True)

    np.savez_compressed(f"{a.out_prefix}_arcface512.npz", paths=paths, emb=emb, ok=ok)
    np.savez_compressed(f"{a.out_prefix}_pca{a.k}.npz", paths=paths, vecs=vecs, ok=ok, pca_mean=pca.mean_.astype(np.float32),
                        pca_components=pca.components_.astype(np.float32),
                        explained_variance_ratio=pca.explained_variance_ratio_.astype(np.float32))
    print("saved", f"{a.out_prefix}_arcface512.npz", f"{a.out_prefix}_pca{a.k}.npz")


if __name__ == "__main__":
    main()
