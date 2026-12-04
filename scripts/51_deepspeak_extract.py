"""Extract a balanced test-split subset of DeepSpeak v2 from the remote zip files WITHOUT downloading them whole.

The 25 zips (about 5 GB each, 134 GB total) are read with HTTP range requests (zip central directory first, then only
the selected video members). For every selected video we sample up to --frames frames evenly, detect/crop the face with
the project's face pipeline helpers (same 224 px crop as every other set), keep the crops and delete the video.

Selection: only the 56 identities of the OFFICIAL TEST split (annotations-split-def.csv). Fakes: --per_engine videos per
generator (6 generators). Reals: the same number as all fakes, from test identities. Reals and fakes share people and
recordings by construction, so this set is source-matched to a large degree.

  python scripts/51_deepspeak_extract.py --list          (print zip layout and member counts only)
  python scripts/51_deepspeak_extract.py --per_engine 100 --frames 8
Output: data/processed/deepspeak/{real,fake}/*.png and data/manifests/eval_deepspeak.csv
"""
import argparse
import io
import os
import sys
import zipfile

import cv2
import numpy as np
import pandas as pd
import requests
from huggingface_hub import get_token, hf_hub_url

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from saneclip.data.faces import to224  # noqa: E402

REPO = "faridlab/deepspeak_v2"
ANN = "Datasets/DeepSpeak_v2"
OUT = "data/processed/deepspeak"


class RangeFile(io.RawIOBase):
    """Read-only seekable file over an HTTP URL using Range requests (what zipfile needs)."""

    def __init__(self, url, token):
        self.url, self.h, self.pos = url, {"Authorization": f"Bearer {token}"}, 0
        r = requests.get(url, headers={**self.h, "Range": "bytes=0-0"}, allow_redirects=True, timeout=60)
        r.raise_for_status()
        self.size = int(r.headers["Content-Range"].split("/")[1])
        self.final = r.url                              # resolved CDN URL (no auth header needed afterwards)

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        r = requests.get(self.final, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}, timeout=120)
        r.raise_for_status()
        self.pos += len(r.content)
        return r.content

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def open_zip(i):
    token = get_token()
    return zipfile.ZipFile(RangeFile(hf_hub_url(REPO, f"deepspeak-v2-{i}.zip", repo_type="dataset"), token))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--per_engine", type=int, default=100)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--zips", type=int, default=25)
    a = ap.parse_args()
    if a.list:
        for i in range(a.zips):
            z = open_zip(i)
            names = [n for n in z.namelist() if n.lower().endswith((".mp4", ".mov", ".webm"))]
            print(i, len(names), names[:2], flush=True)
        return
    from insightface.app import FaceAnalysis
    from saneclip.data.faces import align_crop, laplacian_var, roll_angle, sample_frame_indices

    rng = np.random.default_rng(0)
    split = pd.read_csv(f"{ANN}/annotations-split-def.csv")
    test_ids = set(split[split.split == "test"].identity.astype(str))
    fk = pd.read_csv(f"{ANN}/annotations-fake.csv", dtype=str)
    rl = pd.read_csv(f"{ANN}/annotations-real.csv", dtype=str)
    fk = fk[fk["identity-target"].isin(test_ids) & fk["identity-source"].isin(test_ids)]
    rl = rl[rl.identity.isin(test_ids)]
    print(f"test identities {len(test_ids)}; test fakes {len(fk)}; test reals {len(rl)}", flush=True)
    pick_f = pd.concat([g.sample(min(len(g), a.per_engine), random_state=0) for _, g in fk.groupby("engine")])
    pick_r = rl.sample(min(len(rl), len(pick_f)), random_state=0)
    want = {}
    for _, r in pick_f.iterrows():
        want[f"{r.engine}/{r['video-file']}"] = dict(label=1, method=r.engine, category="fs" if r.kind == "face-swap" else "fr",
                                                     rec=r["recording-target"], ident=r["identity-target"], kind=r.kind)
    for _, r in pick_r.iterrows():
        want[f"real/{r['video-file']}"] = dict(label=0, method="real", category="real", rec=r["video-file"].split("-")[1].split(".")[0],
                                               ident=r.identity, kind="real")
    print(f"selected {len(want)} videos ({int(pick_f.shape[0])} fake, {int(pick_r.shape[0])} real)", flush=True)

    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    tmp = os.path.join(os.environ.get("TEMP", "."), "deepspeak_tmp.mp4")
    for sub in ("real", "fake"):
        os.makedirs(f"{OUT}/{sub}", exist_ok=True)
    rows, done, skipped = [], 0, 0
    man_path = "data/manifests/eval_deepspeak.csv"
    for zi in range(a.zips):
        z = open_zip(zi)
        names = [n for n in z.namelist() if n in want]
        for n in names:
            w = want[n]
            try:
                open(tmp, "wb").write(z.read(n))
                cap = cv2.VideoCapture(tmp)
                nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                keep = set(sample_frame_indices(nfr, a.frames).tolist())
                i, frames = 0, []
                while i <= (max(keep) if keep else -1):
                    if not cap.grab():
                        break
                    if i in keep:
                        ok, f = cap.retrieve()
                        if ok:
                            frames.append((i, f))
                    i += 1
                cap.release()
            except Exception as e:  # noqa: BLE001
                print("skip", n, str(e)[:80], flush=True)
                skipped += 1
                continue
            vid = "deepspeak_" + os.path.splitext(os.path.basename(n))[0]
            sub = "real" if w["label"] == 0 else "fake"
            for fi, img in frames:
                faces = app.get(img)
                if not faces:
                    continue
                f = max(faces, key=lambda q: (q.bbox[2] - q.bbox[0]) * (q.bbox[3] - q.bbox[1]))
                fpx = float(min(f.bbox[2] - f.bbox[0], f.bbox[3] - f.bbox[1]))
                if fpx < 40:
                    continue
                crop = align_crop(img, f.bbox, f.kps, max_roll=45.0)
                pth = f"{OUT}/{sub}/{vid}__{fi:05d}.png"
                cv2.imencode(".png", crop)[1].tofile(pth)
                rows.append(dict(path=pth, dataset="deepspeak", split="test", label=w["label"], video_id=vid,
                                 source_video_id=f"deepspeak_rec{w['rec']}", method=w["method"], category=w["category"], frame_idx=fi,
                                 orig_w=img.shape[1], orig_h=img.shape[0], compression="h264", det_score=round(float(f.det_score), 4),
                                 face_px=round(fpx, 1), lap_var=round(laplacian_var(crop), 2), roll_deg=round(roll_angle(f.kps), 1)))
            done += 1
            if done % 25 == 0:
                pd.DataFrame(rows).to_csv(man_path, index=False)
                print(f"zip {zi}: {done}/{len(want)} videos, {len(rows)} crops", flush=True)
        z.fp.close() if hasattr(z, "fp") and z.fp else None
    pd.DataFrame(rows).to_csv(man_path, index=False)
    if os.path.exists(tmp):
        os.remove(tmp)
    df = pd.DataFrame(rows)
    print(f"DONE {done} videos ({skipped} skipped), {len(df)} crops; real {int((df.label == 0).sum())} fake {int((df.label == 1).sum())}")


if __name__ == "__main__":
    main()
