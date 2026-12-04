"""Phase 4 / E6 (paper/AUDIT_draft_v4.md, Section E): an independent reconstruction model for the reconstruction-negative claim.

Is the A2 gain a fingerprint of the SD decoder, or a generic trace of generated images? Train A2 with reconstruction negatives from
an autoencoder of ANOTHER family and test every variant on reconstructions from each autoencoder, crossed.
  autoencoders  sd15  stabilityai/sd-vae-ft-mse (KL-f8, the paper's training negatives)
                sdxl  stabilityai/sdxl-vae (the paper's aligned test set, existing crops)
                vq    CompVis/ldm-celebahq-256 VQ model (VQ-f4, 8192 codes, trained on CelebA-HQ faces; not SD)
  weights in data/models/ (vq loaded with torch.load(weights_only=True), no code from the repository is run)
Scale: the 12-epoch ViT-B/16 pilot of the paper (outputs/E3_pilot/A1, A2), 3 seeds; the 90-epoch ViT-L/14 runs are out of reach.

Steps:
  python scripts/99_recon_crossed.py --step check          SD-1.5 VAE here reproduces the stored training negatives
  python scripts/99_recon_crossed.py --step train_neg      VQ reconstructions of the FF++ train reals -> data/manifests/train_val_vq.csv
  python scripts/99_recon_crossed.py --step aligned        FFHQ aligned reals -> sd15 and vq reconstructions at 224
                                                           -> data/manifests/eval_aligned_224_{sd15,vq}.csv (sdxl = eval_aligned_224)
  bash scripts/100_e6_run.sh                               trains A2vq x 3 seeds, evaluates all variants
  python scripts/99_recon_crossed.py --step compare        -> outputs/tables/phase4/e6_recon_crossed.{md,csv}
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(HERE, ".."))
sys.path.insert(0, "src")
import saneclip  # noqa: F401,E402

OUT = "outputs/tables/phase4"
DEV = "cuda"
COLS = ["path", "dataset", "split", "label", "video_id", "source_video_id", "method", "category", "frame_idx",
        "orig_w", "orig_h", "compression", "det_score", "face_px", "lap_var", "roll_deg"]


def load_rgb(p):
    return cv2.cvtColor(cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def save_rgb(p, rgb):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    buf.tofile(p)


def load_ae(kind):
    if kind == "sd15":
        from diffusers import AutoencoderKL
        return AutoencoderKL.from_pretrained("data/models/sd-vae-ft-mse").to(DEV).eval()
    from diffusers import VQModel
    cfg = json.load(open("data/models/ldm-celebahq-256/vqvae/config.json"))
    m = VQModel.from_config(cfg)
    sd = torch.load("data/models/ldm-celebahq-256/vqvae/diffusion_pytorch_model.bin", map_location="cpu", weights_only=True)
    ren = {".query.": ".to_q.", ".key.": ".to_k.", ".value.": ".to_v.", ".proj_attn.": ".to_out.0."}   # diffusers 0.1 attention names
    for k in list(sd):
        for a, b in ren.items():
            if "attentions" in k and a in k:
                sd[k.replace(a, b)] = sd.pop(k)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all("quantize" not in k for k in missing), (missing, unexpected)
    print("vq: missing keys", missing)
    return m.to(DEV).eval()


@torch.no_grad()
def reconstruct(ae, kind, batch_rgb):
    x = torch.from_numpy(np.stack(batch_rgb)).permute(0, 3, 1, 2).float().to(DEV) / 127.5 - 1.0
    if kind == "sd15":
        y = ae.decode(ae.encode(x).latent_dist.mean).sample       # deterministic latent mean, as scripts/04
    else:
        y = ae.decode(ae.encode(x).latents).sample                # decode() quantises to the codebook
    y = y.clamp(-1, 1)
    return ((y + 1.0) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()


def check():
    tv = pd.read_csv("data/manifests/train_val.csv")
    rec = tv[tv.category == "recon"].sample(16, random_state=0)
    ae = load_ae("sd15")
    src = [p.replace("ffpp_recon/ffpp_recon_", "ffpp/ffpp_") for p in rec.path]
    out = reconstruct(ae, "sd15", [load_rgb(p) for p in src])
    d = [np.abs(o.astype(int) - load_rgb(p).astype(int)).mean() for o, p in zip(out, rec.path)]
    vq = load_ae("vq")
    o2 = reconstruct(vq, "vq", [load_rgb(p) for p in src])
    psnr = [10 * np.log10(255 ** 2 / np.mean((a.astype(float) - load_rgb(p).astype(float)) ** 2)) for a, p in zip(o2, src)]
    psnr_sd = [10 * np.log10(255 ** 2 / np.mean((a.astype(float) - load_rgb(p).astype(float)) ** 2)) for a, p in zip(out, src)]
    print(f"sd15 here vs stored negatives: mean |diff| per pixel {np.mean(d):.3f} (max {np.max(d):.3f})")
    print(f"PSNR vs the real input: sd15 {np.mean(psnr_sd):.1f} dB, vq {np.mean(psnr):.1f} dB")
    cv2.imwrite("outputs/phase4/e6_check.png", cv2.cvtColor(np.vstack([np.hstack([load_rgb(p) for p in src[:6]]), np.hstack(list(out[:6])),
                                                                     np.hstack(list(o2[:6]))]), cv2.COLOR_RGB2BGR))


def train_neg(bs=32):
    tv = pd.read_csv("data/manifests/train_val.csv", dtype={"video_id": str, "source_video_id": str})
    rec = tv[tv.category == "recon"].copy()
    rec["src"] = rec.path.str.replace("ffpp_recon/ffpp_recon_", "ffpp/ffpp_", regex=False)
    assert rec.src.map(os.path.exists).all()
    rec["new"] = rec.path.str.replace("ffpp_recon/", "ffpp_recon_vq/", regex=False)
    ae = load_ae("vq")
    todo = rec[~rec.new.map(os.path.exists)]
    for i in range(0, len(todo), bs):
        ch = todo.iloc[i:i + bs]
        for p, o in zip(ch.new, reconstruct(ae, "vq", [load_rgb(p) for p in ch.src])):
            save_rgb(p, o)
        if (i // bs) % 100 == 0:
            print(f"  {i + len(ch)}/{len(todo)}", flush=True)
    tv2 = tv.copy()
    m = tv2.category == "recon"
    tv2.loc[m, "path"] = rec.new.values
    tv2.loc[m, "method"] = "recon_vqf4"
    tv2.to_csv("data/manifests/train_val_vq.csv", index=False)
    print("wrote data/manifests/train_val_vq.csv", m.sum(), "recon rows")


def aligned(bs=32):
    base = pd.read_csv("data/manifests/eval_aligned_224.csv", dtype={"video_id": str, "source_video_id": str})
    reals = base[base.label == 0]
    for kind in ("sd15", "vq"):
        ae = load_ae(kind)
        rows = []
        for i in range(0, len(reals), bs):
            ch = reals.iloc[i:i + bs]
            outs = reconstruct(ae, kind, [load_rgb(p) for p in ch.path])
            for r, o in zip(ch.itertuples(), outs):
                stem = os.path.splitext(os.path.basename(r.path))[0]
                p = f"data/processed/aligned/recon224_{kind}/{stem}.png"
                save_rgb(p, o)
                rows.append(dict(path=p, dataset=f"aligned_224_{kind}", split="test", label=1, video_id=f"aligned_224_{kind}_recon_{stem}",
                                 source_video_id=r.source_video_id, method=f"recon_{kind}", category="recon", frame_idx=0, orig_w=512, orig_h=512,
                                 compression="png", det_score="", face_px=512, lap_var="", roll_deg=""))
        R = pd.concat([reals.assign(dataset=f"aligned_224_{kind}", video_id=reals.video_id.str.replace("aligned_224_", f"aligned_224_{kind}_")),
                       pd.DataFrame(rows)])[COLS]
        R.to_csv(f"data/manifests/eval_aligned_224_{kind}.csv", index=False)
        print(kind, "written", len(R))
        del ae; torch.cuda.empty_cache()


RUNS = {"A1 (no recon)": [f"outputs/E3_pilot/A1/seed{i}" for i in range(3)],
        "A2 sd15 negatives": [f"outputs/E3_pilot/A2/seed{i}" for i in range(3)],
        "A2 vq negatives": [f"outputs/E6/A2vq/seed{i}" for i in range(3)]}
TEST = {"sd15": "aligned_224_sd15", "sdxl": "aligned_224", "vq": "aligned_224_vq"}
DF40_GROUPS = {"synthesis": ["df40_DiT", "df40_MidJourney", "df40_StyleGANXL", "df40_pixart", "df40_sd2.1", "df40_whichfaceisreal", "df40_SiT",
                             "df40_StyleGAN3"], "editing": ["df40_CollabDiff", "df40_styleclip", "df40_e4e"]}


def compare():
    rows = []
    for name, dirs in RUNS.items():
        for i, d in enumerate(dirs):
            r = {"model": name, "seed": i}
            for k, s in {**{f"recon_{a}": b for a, b in TEST.items()}, **{s: s for g in DF40_GROUPS.values() for s in g},
                         "celebdf": "celebdf", "dfdc": "dfdc", "dfd": "dfd", "dfdcp": "dfdcp"}.items():
                f = f"{d}/eval/{s}.json"
                r[k] = json.load(open(f))["video_auroc"] if os.path.exists(f) else np.nan
            rows.append(r)
    R = pd.DataFrame(rows)
    for g, ss in DF40_GROUPS.items():
        R[g] = R[ss].mean(1)
    R["face-swap clean 4"] = R[["celebdf", "dfdc", "dfd", "dfdcp"]].mean(1)
    os.makedirs(OUT, exist_ok=True)
    R.to_csv(f"{OUT}/e6_recon_crossed.csv", index=False)
    cols = ["recon_sd15", "recon_sdxl", "recon_vq", "synthesis", "editing", "face-swap clean 4"]
    L = ["# Phase 4 / E6: reconstruction negatives from two autoencoder families, crossed (scripts/99_recon_crossed.py)\n",
         "ViT-B/16, 12 epochs (the paper's pilot scale), 3 seeds per variant. Test sets: FFHQ aligned reals vs their reconstruction by each "
         "autoencoder at 224 (sdxl = the paper's aligned_224). AUROC (single image = video). Mean over seeds [min, max]; per-seed in the CSV.\n",
         "| training negatives | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name, g in R.groupby("model", sort=False):
        L.append(f"| {name} | " + " | ".join(f"{g[c].mean():.3f} [{g[c].min():.3f}, {g[c].max():.3f}]" for c in cols) + " |")
    L += ["", "Differences to A1, mean over seeds (AUROC points; seeds are not paired, so the spread of the A1 seeds is the noise floor):\n",
          "| training negatives | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    a1 = R[R.model == "A1 (no recon)"][cols].mean()
    for name, g in R.groupby("model", sort=False):
        if name != "A1 (no recon)":
            L.append(f"| {name} | " + " | ".join(f"{100 * (g[c].mean() - a1[c]):+.1f}" for c in cols) + " |")
    open(f"{OUT}/e6_recon_crossed.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["check", "train_neg", "aligned", "compare"])
    a = ap.parse_args()
    os.makedirs("outputs/phase4", exist_ok=True)
    {"check": check, "train_neg": train_neg, "aligned": aligned, "compare": compare}[a.step]()
