"""Phase 4 / E1 (paper/AUDIT_draft_v4.md, Section E): same-pipeline real-vs-real control.

Question: does a set's NON-generative processing alone (frame size, face framing, codec, bitrate, resize path) make its fakes
separable from its reals? Take the set's REAL videos, push them through the fake set's processing without any generator, crop them
with our pipeline, and run the paper's source-only probe on  original real crops  vs  processed real crops.
  probe ~ 0.5  -> the processing does not separate the classes; the set's real-vs-fake separability needs the generator.
  probe high   -> construction leakage: the processing alone is enough.

Part V (raw videos on this machine): Celeb-DF and the 21 Celeb-DF++ sets. Processing per set, measured from its fake videos (ffprobe):
  * full-frame sets (fake frame ~ source frame): re-encode the real video with the fakes' codec (h264 High / mpeg4 Simple) at the
    median fake bitrate, same resolution;
  * square sets (talking-head / reenactment outputs, 256x256 or 512x512): cut a fixed square around the face (side chosen so the
    face fills the same share of the frame as in the fakes: median face_px / frame width of the fake crops), resize to the fakes'
    size (bicubic), encode with their codec at their median bitrate.
  Frames: the same frame indices as the set's original real crops; crop = scripts/02 recipe (insightface buffalo_l, largest face,
  roll-aligned 1.3x square, 224, min face 80 px).
  Not reproduced: frame-rate changes, the generators' own pre-crop/alignment, audio, and encoder settings beyond codec+bitrate.
Part I (DF40: original images not on this machine): only sets whose real and fake NATIVE size or format differ (provenance table B).
  Approximation from our stored 224 real crops: resize to the fakes' native size (bicubic up / area down), JPEG at Q 90 and 75 when
  the fakes are JPEG (their quality is unknown), back to 224 with to224. The other 15 DF40 Celeb-DF-pool sets have the same native
  size and PNG format in both classes; their control would equal the reals, so it is not run.

Probe: the 46 features of scripts/47, HistGradientBoosting (max_iter 150), StratifiedGroupKFold(5) grouped by REAL VIDEO (a frame and
its processed copy are always in the same fold), 5 repeats; group-bootstrap 95% CI (500) and a 20-permutation null (labels permuted
within video pairs). The real-vs-fake probe of the same set is recomputed with the same code for comparison.

  python scripts/92_real_control.py [--sets celebdf celebdfpp_DaGAN ...] [--part V|I|both] [--workers 4]
Output: outputs/tables/phase4/e1_real_control.{csv,md}; crops in data/processed_phase4/e1/; params in outputs/phase4/e1/params.csv
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import torch  # noqa: F401  (before onnxruntime, as scripts/02)
import onnxruntime as ort

ort.preload_dlls()
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
os.chdir(ROOT)
sys.path.insert(0, "src")
from saneclip.data.faces import align_crop, to224  # noqa: E402

spec = importlib.util.spec_from_file_location("lp", os.path.join(HERE, "47_leak_probes.py"))
lp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lp)

CDFPP = ("AniTalker BlendFace DaGAN EDTalk EchoMimic FLOAT FSRT GHOST HifiFace HyperReenact IP_LAP InSwapper LIA LivePortrait MCNET "
         "MobileFaceSwap Real3DPortrait SadTalker SimSwap TPSMM UniFace").split()
V_SETS = ["celebdf"] + [f"celebdfpp_{m}" for m in CDFPP]
# DF40 sets with a real/fake native-size or format difference (outputs/tables/phase2/provenance_table.md, section B)
I_SETS = {"df40_pixart": (1024, None), "df40_sd2.1": (512, None), "df40_e4e": (1024, "jpg"), "df40_heygen": (256, None),
          "df40_MidJourney": (1024, None), "df40_CollabDiff": (512, None), "df40_styleclip": (1024, "jpg"),
          "df40_whichfaceisreal": (1024, None)}
CROPS = "data/processed_phase4/e1"
OUT = "outputs/tables/phase4"
PAR = "outputs/phase4/e1"
ALL = list(range(46))
NOSIZE = [i for i in ALL if i != 37]
BORDER = list(range(38, 46))


# ----------------------------------------------------------------------------------------------------------- video part
def ffprobe(path):
    o = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=codec_name,width,height,bit_rate:format=bit_rate", "-of", "json", path],
                                  capture_output=True, text=True).stdout)
    s = o["streams"][0]
    br = s.get("bit_rate") or o.get("format", {}).get("bit_rate")
    return s["codec_name"], int(s["width"]), int(s["height"]), int(br) if br else np.nan


def set_params(s, lists, man):
    """Processing signature of set s, measured from its fake videos and fake crops."""
    if s == "celebdf":
        fk = lists["celebdf"]
        fk = fk[(fk.label == 1) & fk.video_id.isin(man.video_id)]
    else:
        m = s.split("_", 1)[1]
        fk = lists["celebdfpp"]
        fk = fk[(fk.label == 1) & (fk.method == m)]
    pr = pd.DataFrame([ffprobe(p) for p in fk.path], columns=["codec", "w", "h", "br"])
    codec = pr.codec.mode().iloc[0]
    sq = bool(((pr.w == pr.h).mean() > 0.9))
    fm = man[man.label == 1]
    ratio = float(np.median(fm.face_px / fm.orig_w))
    return dict(set=s, codec=codec, square=sq, W=int(pr.w.median()), H=int(pr.h.median()), bitrate=int(pr.br.median()),
                face_ratio=round(ratio, 4), n_fake_videos=len(pr))


def encode(src, dst, p, box):
    vf = []
    if p["square"]:
        x1, y1, x2, y2 = box
        side = int(round(min(x2 - x1, y2 - y1) / p["face_ratio"]))
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        P = side  # generous black pad so the square can leave the frame
        x0, y0 = int(round(cx - side / 2)) + P, int(round(cy - side / 2)) + P
        side -= side % 2
        vf = [f"pad=iw+{2 * P}:ih+{2 * P}:{P}:{P}:black", f"crop={side}:{side}:{x0}:{y0}",
              f"scale={p['W']}:{p['H']}:flags=bicubic"]
    else:
        vf = ["scale=trunc(iw/2)*2:trunc(ih/2)*2"]
    enc = ["-c:v", "libx264", "-profile:v", "high", "-preset", "medium"] if p["codec"] == "h264" else ["-c:v", "mpeg4"]
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", src, "-an", "-vf", ",".join(vf), *enc, "-b:v", str(p["bitrate"]),
           "-pix_fmt", "yuv420p", dst]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-500:])


def read_frames(path, idx):
    want = set(int(i) for i in idx)
    cap, out, i = cv2.VideoCapture(path), {}, 0
    last = max(want)
    while i <= last and cap.grab():
        if i in want:
            ok, f = cap.retrieve()
            if ok:
                out[i] = f
        i += 1
    cap.release()
    return out


def run_video_set(s, lists, app, workers, tmp):
    man = pd.read_csv(f"data/manifests/eval_{s}.csv", dtype={"video_id": str})
    os.makedirs(PAR, exist_ok=True)
    pf = f"{PAR}/params_{s}.json"
    p = json.load(open(pf)) if os.path.exists(pf) else set_params(s, lists, man)
    json.dump(p, open(pf, "w"))
    print(p, flush=True)
    reals = man[man.label == 0]
    src_of = dict(zip(lists["all"].video_id, lists["all"].path))
    out_rows, missing = [], 0
    vids = sorted(reals.video_id.unique())
    done_csv = f"{PAR}/crops_{s}.csv"
    if os.path.exists(done_csv):
        return pd.read_csv(done_csv, dtype={"video_id": str}), p

    def job(v):
        g = reals[reals.video_id == v]
        src = src_of[v]
        box = None
        if p["square"]:
            mid = sorted(g.frame_idx)[len(g) // 2]
            f = read_frames(src, [mid]).get(mid)
            faces = app.get(f) if f is not None else []
            if not faces:
                return v, None
            box = [float(x) for x in max(faces, key=lambda q: (q.bbox[2] - q.bbox[0]) * (q.bbox[3] - q.bbox[1])).bbox]
        dst = os.path.join(tmp, f"{s}__{v}.mp4")
        encode(src, dst, p, box)
        fr = read_frames(dst, g.frame_idx)
        os.remove(dst)
        return v, fr

    with ThreadPoolExecutor(workers) as ex:
        for k, (v, fr) in enumerate(ex.map(job, vids)):
            if fr is None:
                missing += len(reals[reals.video_id == v]); continue
            odir = f"{CROPS}/{s}/{v}"
            os.makedirs(odir, exist_ok=True)
            for r in reals[reals.video_id == v].itertuples():
                img = fr.get(int(r.frame_idx))
                faces = app.get(img) if img is not None else []
                if not faces:
                    missing += 1; continue
                f = max(faces, key=lambda q: (q.bbox[2] - q.bbox[0]) * (q.bbox[3] - q.bbox[1]))
                if min(f.bbox[2] - f.bbox[0], f.bbox[3] - f.bbox[1]) < 80:
                    missing += 1; continue
                crop = align_crop(img, f.bbox, f.kps, max_roll=45.0)
                pth = f"{odir}/{int(r.frame_idx):05d}.png"
                cv2.imwrite(pth, crop)
                out_rows.append(dict(orig=r.path, proc=pth, video_id=v))
            if (k + 1) % 25 == 0:
                print(f"  {s}: {k + 1}/{len(vids)} videos, {len(out_rows)} crops, {missing} missing", flush=True)
    D = pd.DataFrame(out_rows)
    D.to_csv(done_csv, index=False)
    print(f"  {s}: {len(D)} pairs, {missing} real frames without a processed crop", flush=True)
    return D, p


# ----------------------------------------------------------------------------------------------------------- image part
def run_image_set(s, q):
    side, fmt = I_SETS[s]
    man = pd.read_csv(f"data/manifests/eval_{s}.csv", dtype={"video_id": str})
    reals = man[man.label == 0]
    reals = reals.sample(min(len(reals), 2000), random_state=0)
    tag = f"{s}_q{q}" if fmt == "jpg" else s
    odir = f"{CROPS}/{tag}"
    os.makedirs(odir, exist_ok=True)
    rows = []
    for r in reals.itertuples():
        img = cv2.imdecode(np.fromfile(r.path, np.uint8), cv2.IMREAD_COLOR)
        big = cv2.resize(img, (side, side), interpolation=cv2.INTER_CUBIC if side > 224 else cv2.INTER_AREA)
        if fmt == "jpg":
            big = cv2.imdecode(cv2.imencode(".jpg", big, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
        pth = f"{odir}/{os.path.basename(r.path)}"
        cv2.imwrite(pth, to224(big))
        rows.append(dict(orig=r.path, proc=pth, video_id=r.video_id))
    return pd.DataFrame(rows), dict(set=tag, native=side, fmt=fmt or "png", jpeg_q=q if fmt == "jpg" else None)


# ----------------------------------------------------------------------------------------------------------- probe
FEAT_CACHE = {}


def feats(paths, workers=6):
    todo = [p for p in paths if p not in FEAT_CACHE]
    with ThreadPoolExecutor(workers) as ex:
        for p, x in zip(todo, ex.map(lp.feats, todo, chunksize=32)):
            FEAT_CACHE[p] = x
    return np.stack([FEAT_CACHE[p] for p in paths])


def probe(X, y, g, rng, repeats=5, boot=500, perms=20, pair=None):
    def oof(Xc, yy, seed):
        p = np.zeros(len(yy))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(Xc, yy, g):
            p[te] = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(Xc[tr], yy[tr]).predict_proba(Xc[te])[:, 1]
        return p
    out = {}
    for name, cols in (("all", ALL), ("all_px", NOSIZE), ("border", BORDER)):
        ps = [oof(X[:, cols], y, r) for r in range(repeats)]
        pm = np.mean(ps, 0)
        out[name] = float(np.mean([roc_auc_score(y, p) for p in ps]))
        if name == "all":
            ug, inv = np.unique(g, return_inverse=True)
            idx = [np.flatnonzero(inv == i) for i in range(len(ug))]
            bs = []
            for _ in range(boot):
                ii = np.concatenate([idx[i] for i in rng.integers(0, len(ug), len(ug))])
                if len(np.unique(y[ii])) == 2:
                    bs.append(roc_auc_score(y[ii], pm[ii]))
            out["all_lo"], out["all_hi"] = np.percentile(bs, [2.5, 97.5])
            null = []
            for k in range(perms):
                if pair is not None:   # swap labels inside each original/processed pair
                    flip = rng.integers(0, 2, pair.max() + 1).astype(bool)[pair]
                    yp = np.where(flip, 1 - y, y)
                else:
                    yp = rng.permutation(y)
                null.append(roc_auc_score(yp, oof(X[:, cols], yp, 100 + k)))
            out["all_null95"] = float(np.percentile(null, 95)) if null else np.nan
            out["all_perm_p"] = (1 + sum(v >= out["all"] for v in null)) / (1 + len(null)) if null else np.nan
    return out


def compare(s, D, rng, n=2000):
    """Control probe (orig real vs processed real) and the set's real-vs-fake probe, same code."""
    D = D.sample(min(len(D), n), random_state=0).reset_index(drop=True)
    X = np.vstack([feats(D.orig.tolist()), feats(D.proc.tolist())])
    y = np.r_[np.zeros(len(D)), np.ones(len(D))].astype(int)
    g = np.r_[D.video_id, D.video_id]
    pair = np.r_[np.arange(len(D)), np.arange(len(D))]
    c = probe(X, y, g, rng, pair=pair)
    man = pd.read_csv(f"data/manifests/eval_{s.split('_q')[0]}.csv", dtype={"video_id": str, "source_video_id": str})
    sys.path.insert(0, "src")
    from saneclip.provenance import load
    try:
        M = load(s.split("_q")[0])
        grp = M.set_index("path").cv_group
    except Exception:  # noqa: BLE001
        grp = man.set_index("path").source_video_id.fillna(man.set_index("path").video_id)
    d = pd.concat([gg.sample(min(len(gg), n), random_state=0) for _, gg in man.groupby("label")]).reset_index(drop=True)
    Xr = feats(d.path.tolist())
    rf = probe(Xr, d.label.to_numpy().astype(int), grp.reindex(d.path).fillna(d.video_id).to_numpy(), rng, perms=0)
    return {**{f"control_{k}": v for k, v in c.items()}, "pairs": len(D), "real_videos": D.video_id.nunique(),
            **{f"realfake_{k}": v for k, v in rf.items() if k in ("all", "all_px", "border", "all_lo", "all_hi")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=None)
    ap.add_argument("--part", default="both", choices=["V", "I", "both"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    res_f = f"{OUT}/e1_real_control.csv"
    res = pd.read_csv(res_f) if os.path.exists(res_f) else pd.DataFrame()
    jobs = []
    if a.part in ("V", "both"):
        jobs += [("V", s) for s in (a.sets or V_SETS) if s in V_SETS]
    if a.part in ("I", "both"):
        jobs += [("I", s) for s in (a.sets or list(I_SETS)) if s in I_SETS]
    app = None
    if any(k == "V" for k, _ in jobs):
        from insightface.app import FaceAnalysis
        app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        app.prepare(ctx_id=0, det_size=(640, 640))
        cl = pd.read_csv("data/lists/celebdf.csv", dtype={"video_id": str})
        cp = pd.read_csv("data/lists/celebdfpp.csv", dtype={"video_id": str})
        lists = {"celebdf": cl, "celebdfpp": cp, "all": pd.concat([cl, cp])}
    tmp = tempfile.mkdtemp(prefix="e1_", dir="outputs/phase4")
    for kind, s in jobs:
        variants = []
        if kind == "V":
            D, p = run_video_set(s, lists, app, a.workers, tmp)
            variants.append((s, D, p))
        else:
            for q in ((90, 75) if I_SETS[s][1] == "jpg" else (None,)):
                D, p = run_image_set(s, q)
                variants.append((p["set"], D, p))
        for tag, D, p in variants:
            r = {"set": tag, "part": kind, **{k: v for k, v in p.items() if k != "set"}, **compare(tag, D, rng)}
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            res = pd.concat([res[res.set != tag] if len(res) else res, pd.DataFrame([r])])
            res.to_csv(res_f, index=False)
    write_md(res)


def write_md(R):
    R = R.copy()
    L = ["# Phase 4 / E1: same-pipeline real-vs-real control (scripts/92_real_control.py)\n",
         "Probe AUROC, 46 features, grouped 5-fold by real video, mean of 5 repeats. control = original real crops vs the same real "
         "frames after the set's non-generative processing; real-vs-fake = the set's own probe, same code. CI = group bootstrap 95%; "
         "null95 = 95th percentile of 20 label swaps within pairs.\n",
         "| set | processing | control all [95% CI] | null95 | control w/o file size | control border | real-vs-fake all [95% CI] | real-vs-fake border |",
         "|---|---|---|---|---|---|---|---|"]
    for r in R.itertuples():
        if r.part == "V":
            proc = (f"{'square ' + str(int(r.W)) + 'x' + str(int(r.H)) + ', face ' + format(r.face_ratio, '.2f') + ' of width' if r.square else 'full frame'}"
                    f", {r.codec} {int(r.bitrate) // 1000} kb/s")
        else:
            proc = f"resize to {int(r.native)}, {r.fmt}" + (f" Q{int(r.jpeg_q)}" if r.fmt == "jpg" else "") + " (approx.)"
        L.append(f"| {r.set} | {proc} | {r.control_all:.3f} [{r.control_all_lo:.3f}, {r.control_all_hi:.3f}] | {r.control_all_null95:.3f} | "
                 f"{r.control_all_px:.3f} | {r.control_border:.3f} | {r.realfake_all:.3f} [{r.realfake_all_lo:.3f}, {r.realfake_all_hi:.3f}] | "
                 f"{r.realfake_border:.3f} |")
    open(f"{OUT}/e1_real_control.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
