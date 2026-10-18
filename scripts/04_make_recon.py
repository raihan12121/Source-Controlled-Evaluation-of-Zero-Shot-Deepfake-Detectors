"""Phase P1 / Step 5: reconstruction negatives and the aligned diffusion benchmark.

A real face is encoded and decoded by a latent-diffusion VAE (NO denoising, deterministic latent mean). The result has
the same content, size and format as the original; only the decoder fingerprint differs. It is labelled FAKE.

  train   : FF++ TRAIN-split real crops (224x224) -> SD-1.5 VAE (stabilityai/sd-vae-ft-mse) at 224.
            Rows pair with the real original through the same source_video_id (category 'recon').
  aligned : held-out FFHQ images (never used in training) -> SDXL VAE (stabilityai/sdxl-vae), a DIFFERENT decoder
            than training. Two test sets share the same real images:
              aligned_224 : FFHQ -> 224 first, then VAE at 224 (same pipeline as training negatives)
              aligned_512 : VAE at the native 512 px, then both real and recon -> 224 (harder: fingerprint is shrunk)

  python scripts/04_make_recon.py train
  python scripts/04_make_recon.py aligned
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import saneclip  # noqa: F401,E402  (sets USE_TF=0 before diffusers is imported)
from diffusers import AutoencoderKL  # noqa: E402

COLS = ["path", "dataset", "split", "label", "video_id", "source_video_id", "method", "category", "frame_idx",
        "orig_w", "orig_h", "compression", "det_score", "face_px", "lap_var", "roll_deg"]
OUT = "data/processed"


def load_rgb(p):
    return cv2.cvtColor(cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def save_rgb(p, rgb):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    buf.tofile(p)


@torch.no_grad()
def reconstruct(vae, batch_rgb, device):
    x = torch.from_numpy(np.stack(batch_rgb)).permute(0, 3, 1, 2).float().to(device) / 127.5 - 1.0
    y = vae.decode(vae.encode(x).latent_dist.mean).sample.clamp(-1, 1)  # deterministic: latent MEAN, no sampling
    return ((y + 1.0) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()


def row(path, dataset, split, label, vid, src, method, category, frame, w, h):
    return dict(path=path.replace("\\", "/"), dataset=dataset, split=split, label=label, video_id=vid, source_video_id=src,
                method=method, category=category, frame_idx=frame, orig_w=w, orig_h=h, compression="png",
                det_score="", face_px=min(w, h), lap_var="", roll_deg="")


def write_manifest(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}: {len(rows)} rows", flush=True)


def run_train(bs, vae_id):
    dev = "cuda"
    vae = AutoencoderKL.from_pretrained(vae_id).to(dev).eval()
    src = [r for r in csv.DictReader(open("data/processed/ffpp/manifest_part.csv")) if r["split"] == "train" and r["label"] == "0"]
    print(f"FF++ train real crops: {len(src)}", flush=True)
    rows = []
    for i in range(0, len(src), bs):
        chunk = src[i:i + bs]
        imgs = [load_rgb(r["path"]) for r in chunk]
        outs = reconstruct(vae, imgs, dev)
        for r, o in zip(chunk, outs):
            vid = "ffpp_recon_" + r["video_id"][len("ffpp_"):]
            p = f"{OUT}/ffpp_recon/{vid}/{int(r['frame_idx']):05d}.png"
            save_rgb(p, o)
            rows.append(row(p, "ffpp", "train", 1, vid, r["source_video_id"], "recon_sd15", "recon",
                            int(r["frame_idx"]), 224, 224))
        if (i // bs) % 50 == 0:
            print(f"  {i + len(chunk)}/{len(src)}", flush=True)
    write_manifest(f"{OUT}/ffpp_recon/manifest_part.csv", rows)


def run_aligned(bs, vae_id):
    dev = "cuda"
    vae = AutoencoderKL.from_pretrained(vae_id).to(dev).eval()
    files = sorted(os.listdir("Datasets/FFHQ"))
    print(f"FFHQ held-out images: {len(files)}", flush=True)
    rows224, rows512 = [], []
    for i in range(0, len(files), bs):
        names = files[i:i + bs]
        raw = [load_rgb(f"Datasets/FFHQ/{n}") for n in names]                      # 512x512
        r224 = [cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA) for x in raw]
        rec224 = reconstruct(vae, r224, dev)                                        # VAE at 224
        rec512 = reconstruct(vae, raw, dev)                                         # VAE at native 512
        rec512_224 = [cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA) for x in rec512]
        for n, a, b, c in zip(names, r224, rec224, rec512_224):
            stem = os.path.splitext(n)[0]
            sid = f"aligned_{stem}"
            pr, p2, p5 = f"{OUT}/aligned/real/{stem}.png", f"{OUT}/aligned/recon224/{stem}.png", f"{OUT}/aligned/recon512/{stem}.png"
            save_rgb(pr, a); save_rgb(p2, b); save_rgb(p5, c)
            for rows, ds, pf in ((rows224, "aligned_224", p2), (rows512, "aligned_512", p5)):
                rows.append(row(pr, ds, "test", 0, f"{ds}_real_{stem}", f"{ds}_{stem}", "real", "real", 0, 512, 512))
                rows.append(row(pf, ds, "test", 1, f"{ds}_recon_{stem}", f"{ds}_{stem}", "recon_sdxl", "recon", 0, 512, 512))
        if (i // bs) % 25 == 0:
            print(f"  {i + len(names)}/{len(files)}", flush=True)
    write_manifest(f"{OUT}/aligned/manifest_224.csv", rows224)
    write_manifest(f"{OUT}/aligned/manifest_512.csv", rows512)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["train", "aligned"])
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    if a.which == "train":
        run_train(a.bs, "stabilityai/sd-vae-ft-mse")
    else:
        run_aligned(min(a.bs, 8), "stabilityai/sdxl-vae")
