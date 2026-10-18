"""Train one run.   python scripts/train.py --config configs/base.yaml --out outputs/<run> [--set train.seed=1 ...]

The training manifest (data/manifests/train_val.csv) holds FF++ train/val crops plus SD-VAE reconstruction negatives.
Reconstruction rows are dropped automatically when data.recon_frac == 0. ArcFace identity vectors are loaded when
'identity' is in erasure.nuisance (and erasure is enabled).
"""
import argparse
import copy
import os
import sys

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import saneclip  # noqa: F401,E402  (sets USE_TF=0)
from saneclip.data.manifest import check_leakage, validate  # noqa: E402
from saneclip.engine import train  # noqa: E402
from saneclip.models import build_model  # noqa: E402


def apply_overrides(cfg: dict, sets: list[str]) -> dict:
    cfg = copy.deepcopy(cfg)
    for s in sets:
        k, v = s.split("=", 1)
        node = cfg
        *path, last = k.split(".")
        for p in path:
            node = node[p]
        node[last] = yaml.safe_load(v)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = apply_overrides(yaml.safe_load(open(a.config)), a.set)

    df = pd.read_csv(cfg["data"]["manifest"], dtype={"video_id": str, "source_video_id": str})
    errs = validate(df) + check_leakage(df)
    if errs:
        raise SystemExit("MANIFEST PROBLEMS: " + "; ".join(errs))
    if cfg["data"]["recon_frac"] == 0:
        df = df[df.category != "recon"]
    tr, va = df[df.split == "train"], df[df.split == "val"]

    ident = None
    e = cfg.get("erasure", {})
    if e.get("enabled", False) and "identity" in e.get("nuisance", ["identity", "compression", "resolution"]):
        z = np.load(cfg["data"]["identity_npz"], allow_pickle=True)
        k = int(e.get("identity_k", 8))  # leading ArcFace-PCA components to erase (the later ones are noise, see 16_erasure_grid)
        ident = dict(zip(z["paths"].tolist(), z["vecs"][:, :k]))
        miss = int((~tr.path.isin(ident)).sum())
        if miss:
            raise SystemExit(f"{miss} training crops have no identity vector")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg)
    n_head = sum(p.numel() for p in model.head.parameters())
    print(f"train rows {len(tr)} (real {int((tr.label == 0).sum())}, fake {int((tr.label == 1).sum())}), "
          f"val rows {len(va)} | trainable: backbone {model.n_backbone_trainable:,} + head {n_head:,}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    yaml.safe_dump(cfg, open(f"{a.out}/config_resolved.yaml", "w"))
    res = train(cfg, model, tr, va, a.out, device, cfg["data"].get("root", ""), identity_vecs=ident)
    print(res)
    if res["status"] == "paused":
        sys.exit(3)  # not finished: run the same command again to resume


if __name__ == "__main__":
    main()
