"""E6 robustness + E7 calibration + E8 efficiency for trained checkpoints (GPU inference).

For each checkpoint dir: video AUROC on celebdf / dfdc / wild under test-time perturbations (JPEG 90/70/50, 0.5x
down-up resize, Gaussian blur, Gaussian noise), plus expected calibration error (ECE) and Brier score of the frame
scores on the clean images, the operating point fixed on FF++ val (TPR/FPR on each set), parameter counts and
inference throughput. Writes <dir>/robust.json (skipped if present).

  python scripts/40_robustness_calibration.py outputs/E3_pilot/A1/seed0 outputs/E3_pilot/A2/seed0 ...
"""
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import saneclip  # noqa: F401,E402
from saneclip.data.dataset import FaceDataset  # noqa: E402
from saneclip.engine import load_trainable, predict  # noqa: E402
from saneclip.metrics import video_aggregate  # noqa: E402
from saneclip.models import build_model  # noqa: E402

SETS = ["celebdf", "dfdc", "wild"]
PERTURB = ["clean", "jpeg90", "jpeg70", "jpeg50", "resize0.5", "blur1.5", "noise0.03"]
MAX_ROWS = 6000   # balanced frames per set (same sample for every checkpoint and perturbation)


def perturb(img: Image.Image, kind: str, rng: np.random.Generator) -> Image.Image:
    if kind == "clean":
        return img
    if kind.startswith("jpeg"):
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=int(kind[4:]))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind.startswith("resize"):
        s = float(kind[6:])
        w = max(16, int(img.size[0] * s))
        return img.resize((w, w), Image.BILINEAR).resize(img.size, Image.BILINEAR)
    if kind.startswith("blur"):
        return img.filter(ImageFilter.GaussianBlur(float(kind[4:])))
    if kind.startswith("noise"):
        a = np.asarray(img, dtype=np.float32) / 255.0
        a = np.clip(a + rng.normal(0, float(kind[5:]), a.shape), 0, 1)
        return Image.fromarray((a * 255 + 0.5).astype(np.uint8))
    raise ValueError(kind)


class PerturbedDataset(FaceDataset):
    def __init__(self, *a, kind="clean", **k):
        super().__init__(*a, **k)
        self.kind = kind

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(f"{self.root}{r.path}").convert("RGB")
        if img.size != (self.size, self.size):
            img = img.resize((self.size, self.size), Image.BICUBIC)
        img = perturb(img, self.kind, np.random.default_rng(i))   # deterministic per sample
        return {"image": self.to_tensor(img), "label": torch.tensor(float(r.label)), "index": i}


def ece(p, y, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def load_set(name):
    df = pd.read_csv(f"data/manifests/eval_{name}.csv", dtype={"video_id": str, "source_video_id": str})
    if len(df) > MAX_ROWS:
        df = pd.concat([g.sample(min(len(g), MAX_ROWS // 2), random_state=0) for _, g in df.groupby("label")])
    return df.reset_index(drop=True)


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sets = {n: load_set(n) for n in SETS}
    for d in sys.argv[1:]:
        outp = f"{d}/robust.json"
        if os.path.exists(outp):
            print("skip", d)
            continue
        ck = torch.load(f"{d}/best.pt", map_location=dev, weights_only=False)
        cfg = ck["cfg"]
        model = build_model(cfg)
        load_trainable(model, ck["state"])
        if model.eraser is not None:
            model.eraser.fitted = bool(ck.get("eraser_fitted", False))
        model.to(dev).eval()
        thr = json.load(open(f"{d}/train_log.json")).get("threshold_fpr5_source_val")
        res = {"ckpt": d, "robust": {}, "calibration": {}, "operating_point": {}}
        for sname, df in sets.items():
            for kind in PERTURB:
                ds = PerturbedDataset(df, train=False, size=cfg["data"]["size"], kind=kind)
                sc = predict(model, ds, dev, int(os.environ.get("ROBUST_BS", 64)), int(os.environ.get("ROBUST_WORKERS", 4)))
                _, vy, vs = video_aggregate(df.video_id.to_numpy(), df.label.to_numpy(), sc)
                from sklearn.metrics import roc_auc_score
                res["robust"][f"{sname}/{kind}"] = float(roc_auc_score(vy, vs))
                if kind == "clean":
                    y = df.label.to_numpy().astype(float)
                    res["calibration"][sname] = {"ece": ece(sc, y), "brier": float(((sc - y) ** 2).mean())}
                    if thr is not None:
                        res["operating_point"][sname] = {"video_tpr": float((vs[vy == 1] >= thr).mean()),
                                                         "video_fpr": float((vs[vy == 0] >= thr).mean())}
            print(d, sname, {k.split("/")[1]: round(v, 3) for k, v in res["robust"].items() if k.startswith(sname)}, flush=True)
        # E8: parameters and inference throughput (batch 64, bf16)
        x = torch.randn(64, 3, cfg["data"]["size"], cfg["data"]["size"], device=dev)
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            for _ in range(3):
                model(x)
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(10):
                model(x)
            torch.cuda.synchronize()
        res["efficiency"] = {"img_per_s": 640 / (time.time() - t),
                             "trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
                             "total_params": int(sum(p.numel() for p in model.parameters())),
                             "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
        json.dump(res, open(outp, "w"), indent=1)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
