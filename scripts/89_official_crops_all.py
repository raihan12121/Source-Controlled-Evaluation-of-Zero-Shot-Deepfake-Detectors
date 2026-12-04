"""Phase 3.1, all sets: official-geometry crops (DeepfakeBench 256 and SBI 380, as in scripts/82) for every test set.

Source per set (the paper's crops are re-used as a source only where nothing better is on this machine):
  celebdfpp_*              raw video, same frame indices as the manifest (sequential decode, as in scripts/02)
  dfdcp, wild              the ORIGINAL supplied face image (DFDCP frames 256 px, WildDeepfake images 224 px), padded with
                           black by 50 % of its longer side so that the official crop can extend beyond it; the share of the
                           official crop that falls outside the supplied image is recorded (it is black, as DeepfakeBench's
                           warpAffine does at frame borders)
  dfd, dfdc, df40_*,       the paper's own 224 crop, padded the same way: the official FRAMING at our 224 resolution. The raw
  deepspeak                DFD, DFDC and DF40 data are no longer on this machine (Datasets/ holds Celeb-DF, Celeb-DF++, DFDCP,
                           WildDeepfake, FFHQ only) and the DeepSpeak videos were deleted after extraction (scripts/51).
  celebdf_calib            Celeb-DF (<= 8 frames per video) re-cut the same way from our 224 crops, to compare this
                           approximation with the true official crops from the raw videos (scripts/82, 83)
Frames: the sets with 32 frames per video (dfd, dfdc, dfdcp) are cut to <= 8 frames per video, evenly spaced in frame order;
every other set keeps all its crops. Celeb-DF was done in full by scripts/82 and is not repeated.
Detection: insightface buffalo_l, largest face (scripts/82). If no face is found in a supplied image, the box is the whole
supplied image and the 5 landmarks are the mean relative landmark layout of the successful detections ('fallback').
Crops shared by several sets (the 2,000 DF40 Celeb-DF reals, the 173 Celeb-DF++ reals) are cut once.

  python scripts/89_official_crops_all.py     -> data/processed_official/all/{dfb,sbi}/<id>.png
                                                 outputs/phase3/official_all/manifests/eval_all_{dfb,sbi}.csv
  Image-sourced crops are NOT written to disk (the drive is full): the manifests hold their geometry and
  saneclip.official_crops cuts them on the fly; only the Celeb-DF++ video-frame crops are saved as PNG.
                                                 outputs/phase3/official_all/membership.csv (crop -> set rows)
"""
import glob
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.chdir(ROOT)
spec_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, spec_dir)
import importlib.util  # noqa: E402
_s = importlib.util.spec_from_file_location("oc", os.path.join(spec_dir, "82_official_crops.py"))
oc = importlib.util.module_from_spec(_s); _s.loader.exec_module(oc)
sys.path.insert(0, os.path.join(ROOT, "src"))
from saneclip.official_crops import dfb_matrix, sbi_box  # noqa: E402

OUT = "data/processed_official/all"
MAN = "outputs/phase3/official_all"
DF40 = ("CollabDiff DiT MidJourney StyleGANXL deepfacelab heygen pixart sadtalker sd2.1 simswap styleclip whichfaceisreal SiT StyleGAN3 "
        "e4e blendface facedancer fsgan inswap uniface fomm lia tpsm wav2lip").split()
DFDCP_SUBS = ["method_A", "method_B", "original_videos"]


def thin(df, k=8):
    parts = []
    for _, g in df.groupby("video_id", sort=False):
        g = g.sort_values("frame_idx")
        parts.append(g.iloc[np.unique(np.linspace(0, len(g) - 1, min(k, len(g))).round().astype(int))])
    return pd.concat(parts)


def membership():
    rows = []
    for s in ["dfd", "dfdc", "dfdcp", "celebdf"]:
        d = pd.read_csv(f"data/manifests/eval_{s}.csv", dtype={"video_id": str})
        rows.append(thin(d).assign(set=s if s != "celebdf" else "celebdf_calib"))
    for s in ["wild", "deepspeak"] + [f"df40_{m}" for m in DF40]:
        rows.append(pd.read_csv(f"data/manifests/eval_{s}.csv", dtype={"video_id": str}).assign(set=s))
    for f in sorted(glob.glob("data/manifests/eval_celebdfpp_*.csv")):
        rows.append(pd.read_csv(f, dtype={"video_id": str}).assign(set=os.path.basename(f)[5:-4]))
    M = pd.concat(rows, ignore_index=True)[["set", "path", "video_id", "label", "frame_idx", "dataset"]]
    return M


def source_of(M):
    """orig_path -> ('video', raw path, frame) or ('image', file)."""
    vid = {}
    for f in ("celebdfpp",):
        L = pd.read_csv(f"data/lists/{f}.csv", dtype={"video_id": str})
        vid.update(dict(zip(L.video_id, L.path)))
    src = {}
    for r in M.drop_duplicates("path").itertuples():
        p = r.path
        ds = p.split("/")[2]                       # data/processed/<folder>/...
        if ds == "celebdfpp":
            src[p] = ("video", vid[r.video_id], int(r.frame_idx))
        elif ds == "dfdcp":
            rest = r.video_id[len("dfdcp_"):]
            sub = next(s for s in DFDCP_SUBS if rest.startswith(s + "_"))
            src[p] = ("image", f"Datasets/deepfake-benchmark-dfdcp/{sub}/frames/{rest[len(sub) + 1:]}/{os.path.basename(p)}")
        elif ds == "wild":
            lab = "fake" if int(r.label) else "real"
            src[p] = ("image", f"Datasets/Wild deepfake/test/{lab}/{os.path.basename(p)}")
        else:                                      # dfd, dfdc, df40, deepspeak, celebdf: our own 224 crop
            src[p] = ("image", p)
    return src


def decode(path, idxs):
    return oc.decode(path, idxs)


def read_img(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def main():
    os.makedirs(f"{MAN}/manifests", exist_ok=True)
    M = membership()
    src = source_of(M)
    M.to_csv(f"{MAN}/membership.csv", index=False)
    keys = list(src)
    print(f"{len(M)} set rows, {len(keys)} unique crops "
          f"({sum(v[0] == 'video' for v in src.values())} from video, {sum(v[0] == 'image' for v in src.values())} from images)", flush=True)
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    lab = M.drop_duplicates("path").set_index("path")[["video_id", "label"]]
    out, rel_kps = [], []
    wr = ThreadPoolExecutor(4)
    pending_fallback = []

    def emit(key, img, f, pad, fallback):
        """Image sources: store the geometry only (the crop is cut on the fly by saneclip.official_crops).
        Video sources: save the two crops as PNG (the frame cannot be re-read cheaply)."""
        H, W = img.shape[:2]
        M = dfb_matrix(f["kps"]); ya, yb, xa, xb = sbi_box(f["bbox"], H, W)
        res = dict(m00=M[0, 0], m01=M[0, 1], m02=M[0, 2], m10=M[1, 0], m11=M[1, 1], m12=M[1, 2], ya=ya, yb=yb, xa=xa, xb=xb)
        if pad:   # share of each crop that is outside the supplied image (the black padding)
            inside = np.zeros((H, W), np.uint8); y0, y1, x0, x1 = pad; inside[y0:y1, x0:x1] = 255
            ones = np.full((H, W), 255, np.uint8)
            res["outside_dfb"] = round(1 - cv2.warpAffine(inside, M, (256, 256)).mean() / max(cv2.warpAffine(ones, M, (256, 256)).mean(), 1e-6), 4)
            res["outside_sbi"] = round(1 - inside[ya:yb, xa:xb].mean() / 255, 4)
            res.update(src=src[key][1], pad=pad[0], crop_png_dfb="", crop_png_sbi="")
        else:
            h = hashlib.sha1(key.encode()).hexdigest()[:16]
            for kind, crop in (("dfb", cv2.warpAffine(img, M, (256, 256))), ("sbi", cv2.resize(img[ya:yb, xa:xb], (380, 380)))):
                p = f"{OUT}/{kind}/{h}.png"
                wr.submit(cv2.imwrite, p, crop)
                res[f"crop_png_{kind}"] = p
            res.update(src="", pad=0)
        out.append(dict(orig_path=key, video_id=lab.loc[key, "video_id"], label=int(lab.loc[key, "label"]), fallback=fallback,
                        source="video" if pad is None else ("our_crop" if src[key][1] == key else "original_image"), **res))

    for kind in ("dfb", "sbi"):
        os.makedirs(f"{OUT}/{kind}", exist_ok=True)
    # ---- images
    img_keys = [k for k in keys if src[k][0] == "image"]
    def batches():                                  # read in bounded batches (an unbounded map holds every image in memory)
        with ThreadPoolExecutor(6) as ex:
            for i in range(0, len(img_keys), 2000):
                ks = img_keys[i:i + 2000]
                yield from zip(ks, ex.map(lambda k: read_img(src[k][1]), ks))
    if True:
        for n, (k, im) in enumerate(batches()):
            if im is None:
                print("unreadable", src[k][1], flush=True); continue
            H, W = im.shape[:2]; P = int(0.5 * max(H, W))
            padded = cv2.copyMakeBorder(im, P, P, P, P, cv2.BORDER_CONSTANT, value=0)
            faces = app.get(padded)
            pad = (P, P + H, P, P + W)
            if faces:
                f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                b = f.bbox; w_, h_ = b[2] - b[0], b[3] - b[1]
                rel_kps.append((f.kps - b[:2]) / [w_, h_])
                emit(k, padded, {"bbox": f.bbox, "kps": f.kps}, pad, False)
            else:
                pending_fallback.append(k)                # re-read later, so failed images are not held in memory
            if n % 5000 == 0:
                print(f"images {n}/{len(img_keys)}, fallback so far {len(pending_fallback)}", flush=True)
    mk = np.mean(rel_kps, 0)
    for k in pending_fallback:
        im = read_img(src[k][1]); H, W = im.shape[:2]; P = int(0.5 * max(H, W))
        padded = cv2.copyMakeBorder(im, P, P, P, P, cv2.BORDER_CONSTANT, value=0)
        pad, b = (P, P + H, P, P + W), np.array([P, P, P + W, P + H], float)
        kps = b[:2] + mk * [b[2] - b[0], b[3] - b[1]]
        emit(k, padded, {"bbox": b, "kps": kps}, pad, True)
    # ---- videos
    vk = pd.DataFrame([(k, src[k][1], src[k][2]) for k in keys if src[k][0] == "video"], columns=["key", "video", "frame"])
    groups = list(vk.groupby("video", sort=False))
    dec = ThreadPoolExecutor(6); PRE = 12
    futs = [dec.submit(decode, v, g.frame.tolist()) for v, g in groups[:PRE]]
    nf = 0
    for i, (v, g) in enumerate(groups):
        frames = futs[i].result(); futs[i] = None
        if i + PRE < len(groups):
            v2, g2 = groups[i + PRE]; futs.append(dec.submit(decode, v2, g2.frame.tolist()))
        for r in g.itertuples():
            img = frames.get(r.frame)
            faces = app.get(img) if img is not None else []
            if not faces:
                nf += 1; continue
            f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            emit(r.key, img, {"bbox": f.bbox, "kps": f.kps}, None, False)
        if i % 200 == 0:
            print(f"videos {i}/{len(groups)}, frames without a face {nf}", flush=True)
    wr.shutdown(wait=True)
    O = pd.DataFrame(out)
    O.to_csv(f"{MAN}/crops.csv", index=False)
    for kind in ("dfb", "sbi"):
        O.assign(path=O.orig_path, geom_kind=kind, crop_png=O[f"crop_png_{kind}"], dataset="official", split="test", method="",
                 category="", source_video_id=O.video_id).to_csv(f"{MAN}/manifests/eval_all_{kind}.csv", index=False)
    print(f"done: {len(O)} crops, fallback {int(O.fallback.sum())}, video frames without a face {nf}")


if __name__ == "__main__":
    main()
