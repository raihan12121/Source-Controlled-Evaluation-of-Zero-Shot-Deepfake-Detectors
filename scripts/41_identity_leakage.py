"""E4 mechanism probe: how much ArcFace identity (8 PCA components) can a held-out linear probe read from a checkpoint's
features (after the eraser if it has one)? Works for every checkpoint, so erasure and no-erasure models are comparable.
Held-out = source videos never used for fitting the probe. Writes <ckpt dir>/identity_leakage.json (GPU ridge).

  python scripts/41_identity_leakage.py outputs/E3_pilot/A1/seed0 outputs/E3_pilot/A3/seed0 ...
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import saneclip  # noqa: F401,E402
from saneclip.data.dataset import FaceDataset  # noqa: E402
from saneclip.engine import load_trainable  # noqa: E402
from saneclip.models import build_model  # noqa: E402
from saneclip.probes import ridge_fit_predict  # noqa: E402


@torch.no_grad()
def feats(model, df, dev):
    out = []
    for b in DataLoader(FaceDataset(df, train=False, size=224), batch_size=128, shuffle=False, num_workers=2):
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out.append(model.features(b["image"].to(dev)).float())
    X = torch.cat(out)
    return model.eraser(X).cpu().numpy() if model.eraser is not None and model.eraser.fitted else X.cpu().numpy()


def main():
    dev = torch.device("cuda")
    z = np.load("data/identity_pca64.npz", allow_pickle=True)
    k = 8
    ident = dict(zip(z["paths"].tolist(), z["vecs"][:, :k]))
    tv = pd.read_csv("data/manifests/train_val.csv", dtype={"video_id": str, "source_video_id": str})
    tr = tv[(tv.split == "train") & (tv.category != "recon") & tv.path.isin(ident)]
    df = pd.concat([g.sample(min(len(g), 3000), random_state=0) for _, g in tr.groupby("label")]).reset_index(drop=True)
    srcs = df.source_video_id.unique()
    held = set(np.random.default_rng(0).choice(srcs, int(0.3 * len(srcs)), replace=False))
    ih = df.source_video_id.isin(held).to_numpy()
    Z = np.stack([ident[p] for p in df.path])
    for d in sys.argv[1:]:
        ck = torch.load(f"{d}/best.pt", map_location=dev, weights_only=False)
        model = build_model(ck["cfg"])
        load_trainable(model, ck["state"])
        if model.eraser is not None:
            model.eraser.fitted = bool(ck.get("eraser_fitted", False))
        model.to(dev).eval()
        X = feats(model, df, dev)
        r2 = r2_score(Z[ih], ridge_fit_predict(X[~ih], Z[~ih], X[ih], alpha=1.0, device=dev))
        json.dump({"ckpt": d, "heldout_identity_r2_linear": float(r2), "has_eraser": model.eraser is not None},
                  open(f"{d}/identity_leakage.json", "w"))
        print(d, f"identity R2 {r2:+.4f}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
