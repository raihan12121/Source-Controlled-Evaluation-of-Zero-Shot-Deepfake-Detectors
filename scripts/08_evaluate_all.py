"""Evaluate one checkpoint on every evaluation manifest (zero-shot) and write a results table.

  python scripts/08_evaluate_all.py --ckpt outputs/E0_base/seed0/best.pt [--sets celebdf dfdc ...] [--max_rows 0]

Per set: frame AUROC, video AUROC with a video-level bootstrap 95% CI, EER, TPR at 1% / 5% FPR, AP, and the
TPR/FPR at the operating threshold that was fixed on the FF++ VALIDATION split (never tuned on the target).
Also the source-only AUROC (E1) of that set is attached, so every number is read next to its confound level.
Output: <ckpt dir>/eval/<set>.json, preds_<set>.csv and <ckpt dir>/eval/summary.csv
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import saneclip  # noqa: F401,E402
from saneclip.engine import evaluate, load_trainable  # noqa: E402
from saneclip.metrics import video_aggregate  # noqa: E402
from saneclip.models import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sets", nargs="*", default=None, help="names without 'eval_' prefix (default: all)")
    ap.add_argument("--max_rows", type=int, default=0, help="debug: cap rows per set (balanced random sample)")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    model = build_model(cfg)  # frozen backbone = pretrained weights; the checkpoint holds only what training changed
    load_trainable(model, ck["state"])
    if model.eraser is not None:
        model.eraser.fitted = bool(ck.get("eraser_fitted", False))
    model.to(device).eval()

    out_dir = os.path.join(os.path.dirname(a.ckpt), "eval")
    os.makedirs(out_dir, exist_ok=True)
    log = json.load(open(os.path.join(os.path.dirname(a.ckpt), "train_log.json")))
    thr = log.get("threshold_fpr5_source_val")
    src = {}
    if os.path.exists("outputs/E1_source_only/source_only.csv"):
        src = {r["set"]: r for r in pd.read_csv("outputs/E1_source_only/source_only.csv").to_dict("records")}
    names = a.sets or sorted(f[len("eval_"):-4] for f in os.listdir("data/manifests") if f.startswith("eval_") and f.endswith(".csv"))
    rows = []
    for name in names:
        df = pd.read_csv(f"data/manifests/eval_{name}.csv", dtype={"video_id": str, "source_video_id": str})
        if a.max_rows and len(df) > a.max_rows:
            df = pd.concat([g.sample(min(len(g), a.max_rows // 2), random_state=0) for _, g in df.groupby("label")])
        res = evaluate(model, df, cfg, device)
        scores = res.pop("_scores")
        _, vy, vs = video_aggregate(df.video_id.to_numpy(), df.label.to_numpy(), scores)
        if thr is not None:
            res["thr_from_ffpp_val"] = thr
            res["video_tpr_at_thr"] = float((vs[vy == 1] >= thr).mean())
            res["video_fpr_at_thr"] = float((vs[vy == 0] >= thr).mean())
        res.update(set=name, source_only_meta=src.get(name, {}).get("auroc_meta"), source_only_pixel=src.get(name, {}).get("auroc_pixel"))
        json.dump(res, open(f"{out_dir}/{name}.json", "w"), indent=1)
        df.assign(score=scores)[["path", "video_id", "label", "score"]].to_csv(f"{out_dir}/preds_{name}.csv", index=False)
        rows.append(res)
        print(f"{name:26s} frame={res['frame_auroc']:.3f}  video={res['video_auroc']:.3f} "
              f"[{res['video_auroc_lo']:.3f},{res['video_auroc_hi']:.3f}]  EER={res['video_eer']:.3f}  "
              f"src-only(pixel)={res['source_only_pixel'] if res['source_only_pixel'] is not None else float('nan'):.3f}  "
              f"(n_vid {res['n_real_videos']}/{res['n_fake_videos']})", flush=True)
    cols = ["set", "frame_auroc", "video_auroc", "video_auroc_lo", "video_auroc_hi", "video_eer", "video_tpr_at_1fpr",
            "video_tpr_at_5fpr", "frame_ap", "video_tpr_at_thr", "video_fpr_at_thr", "n_real_videos", "n_fake_videos",
            "source_only_meta", "source_only_pixel"]
    # summary = every set ever evaluated for this checkpoint (merge, so a later partial run never erases earlier results)
    allrows = [json.load(open(f"{out_dir}/{f}")) for f in sorted(os.listdir(out_dir)) if f.endswith(".json")]
    pd.DataFrame(allrows)[[c for c in cols if c in allrows[0]]].sort_values("set").to_csv(f"{out_dir}/summary.csv", index=False)
    print("wrote", f"{out_dir}/summary.csv", f"({len(allrows)} sets)")


if __name__ == "__main__":
    main()
