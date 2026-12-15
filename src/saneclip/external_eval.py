"""Evaluate ANY frame-level scorer on the project's evaluation manifests with the SAME data, preprocessing and metrics
as our own models. Used for the published baselines (Effort, Forensics Adapter, SBI, Xception, ...).

`score_fn(images)` receives a normalised float tensor (B, 3, 224, 224) on `device` (OpenAI CLIP mean/std, exactly as our own
models see it) and returns P(fake) per image as a 1-D tensor/array.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data.dataset import FaceDataset
from .metrics import summarize

COLS = ["set", "frame_auroc", "video_auroc", "video_auroc_lo", "video_auroc_hi", "video_eer", "video_tpr_at_1fpr",
        "video_tpr_at_5fpr", "frame_ap", "n_real_videos", "n_fake_videos", "source_only_meta", "source_only_pixel"]


def all_eval_sets() -> list[str]:
    return sorted(f[len("eval_"):-4] for f in os.listdir("data/manifests") if f.startswith("eval_") and f.endswith(".csv"))


@torch.no_grad()
def score_manifest(score_fn, df: pd.DataFrame, device, batch_size: int = 64, workers: int = 2) -> np.ndarray:
    import os
    workers = min(workers, int(os.environ.get("SANECLIP_MAX_WORKERS", workers)))   # memory-commit cap (Windows)
    size = int(os.environ.get("SANECLIP_EVAL_SIZE", 224))
    if "geom_kind" in df.columns:   # Phase 3.1: official crops cut on the fly from stored geometry (saneclip.official_crops)
        from .official_crops import OfficialCropDataset
        ds = OfficialCropDataset(df, df.geom_kind.iloc[0], size)
    else:
        ds = FaceDataset(df, train=False, size=size)
    out = []
    for b in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers):
        s = score_fn(b["image"].to(device))
        out.append(torch.as_tensor(s).float().cpu())
    return torch.cat(out).numpy()


def evaluate_method(method: str, out_dir: str, score_fn, device, sets=None, batch_size: int = 64, workers: int = 2,
                    max_rows: int = 0) -> pd.DataFrame:
    """Writes <out_dir>/<set>.json and a merged summary.csv; returns the summary.

    Phase 3.1 (official-preprocessing check) overrides, all unset by default so the paper's runs are unchanged:
      SANECLIP_MANIFEST_DIR  read eval_<set>.csv from this folder instead of data/manifests
      SANECLIP_EVAL_SIZE     size the crops are resized to before score_fn (default 224)
      SANECLIP_EVAL_OUT      write to <this>/<method> instead of out_dir
    """
    man_dir = os.environ.get("SANECLIP_MANIFEST_DIR", "data/manifests")
    if os.environ.get("SANECLIP_EVAL_OUT"):
        out_dir = os.path.join(os.environ["SANECLIP_EVAL_OUT"], method)
    os.makedirs(out_dir, exist_ok=True)
    src = {}
    if os.path.exists("outputs/E1_source_only/source_only.csv"):
        src = {r["set"]: r for r in pd.read_csv("outputs/E1_source_only/source_only.csv").to_dict("records")}
    for name in sets or all_eval_sets():
        df = pd.read_csv(f"{man_dir}/eval_{name}.csv", dtype={"video_id": str, "source_video_id": str})
        if max_rows and len(df) > max_rows:
            df = pd.concat([g.sample(min(len(g), max_rows // 2), random_state=0) for _, g in df.groupby("label")])
        scores = score_manifest(score_fn, df, device, batch_size, workers)
        res = summarize(df.video_id.to_numpy(), df.label.to_numpy(), scores)
        res.update(set=name, method=method, source_only_meta=src.get(name, {}).get("auroc_meta"),
                   source_only_pixel=src.get(name, {}).get("auroc_pixel"))
        json.dump(res, open(f"{out_dir}/{name}.json", "w"), indent=1)
        df.assign(score=scores)[["path", "video_id", "label", "score"]].to_csv(f"{out_dir}/preds_{name}.csv", index=False)
        print(f"{method:14s} {name:26s} frame={res['frame_auroc']:.3f} video={res['video_auroc']:.3f} "
              f"[{res['video_auroc_lo']:.3f},{res['video_auroc_hi']:.3f}] src-only(pixel)={res['source_only_pixel']}", flush=True)
    rows = [json.load(open(f"{out_dir}/{f}")) for f in sorted(os.listdir(out_dir)) if f.endswith(".json")]
    summ = pd.DataFrame(rows)[[c for c in COLS if c in rows[0]]].sort_values("set")
    summ.to_csv(f"{out_dir}/summary.csv", index=False)
    return summ
