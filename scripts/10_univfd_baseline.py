"""E0 baseline: UnivFD-style detector (Ojha et al., CVPR 2023): frozen CLIP ViT-L/14 image features + a linear probe
(and a kNN variant). NO fine-tuning of the backbone.

Same data and same evaluation harness as every other model: training sample from data/manifests/train_val.csv (FF++
train crops, no reconstruction rows), evaluation on every data/manifests/eval_*.csv, identical preprocessing
(`FaceDataset`, CLIP normalisation) and identical metrics (`saneclip.metrics.summarize`). The probe regularisation C is
chosen on FF++ validation only. Features are cached in data/features/univfd_L14/ so reruns are cheap.

  python scripts/10_univfd_baseline.py [--train_n 40000] [--sets celebdf dfdc ...]
Output: outputs/E0/univfd_L14/{linear,knn}/eval/<set>.json and summary.csv
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import saneclip  # noqa: F401,E402
from saneclip.data.dataset import FaceDataset  # noqa: E402
from saneclip.metrics import summarize, video_aggregate  # noqa: E402
from saneclip.models import load_clip_visual  # noqa: E402

FEAT_DIR = "data/features/univfd_L14"


@torch.no_grad()
def extract(visual, df, device, bs=128, workers=4):
    workers = min(workers, int(os.environ.get("SANECLIP_MAX_WORKERS", workers)))   # memory-commit cap (Windows)
    ds = FaceDataset(df, train=False, size=224)
    out = []
    for b in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            f = visual(b["image"].to(device))
        out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy().astype(np.float16))
    return np.concatenate(out)


def cached_features(visual, name, df, device):
    p = f"{FEAT_DIR}/{name}.npy"
    if os.path.exists(p):
        f = np.load(p)
        if len(f) == len(df):
            return f
    f = extract(visual, df, device)
    os.makedirs(FEAT_DIR, exist_ok=True)
    np.save(p, f)
    return f


def knn_scores(bank, bank_y, x, k=5, chunk=2048):
    """Score = fraction of fake labels among the k nearest bank samples (cosine similarity)."""
    bank_t = torch.from_numpy(bank.astype(np.float32)).cuda()
    by = torch.from_numpy(bank_y.astype(np.float32)).cuda()
    out = []
    for i in range(0, len(x), chunk):
        q = torch.from_numpy(x[i:i + chunk].astype(np.float32)).cuda()
        idx = (q @ bank_t.T).topk(k, dim=1).indices
        out.append(by[idx].mean(1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_n", type=int, default=40000)
    ap.add_argument("--sets", nargs="*", default=None)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    visual, _ = load_clip_visual("ViT-L-14", "openai")
    visual = visual.to(device).eval()

    tv = pd.read_csv("data/manifests/train_val.csv", dtype={"video_id": str, "source_video_id": str})
    tv = tv[tv.category != "recon"]
    tr_all, va = tv[tv.split == "train"], tv[tv.split == "val"]
    tr = pd.concat([g.sample(min(len(g), a.train_n // 2), random_state=0) for _, g in tr_all.groupby("label")]).sort_index()
    va = va.sample(min(len(va), 12000), random_state=0).sort_index()
    print(f"probe training sample {len(tr)} crops, validation sample {len(va)}", flush=True)
    Xtr, ytr = cached_features(visual, f"train_n{a.train_n}", tr, device).astype(np.float32), tr.label.to_numpy()
    Xva, yva = cached_features(visual, "val_12000", va, device).astype(np.float32), va.label.to_numpy()

    best_c, best_auc = None, -1
    for c in (0.1, 1.0, 10.0, 100.0, 1000.0):
        clf = LogisticRegression(C=c, max_iter=2000).fit(Xtr, ytr)
        s = clf.decision_function(Xva)
        _, vy, vs = video_aggregate(va.video_id.to_numpy(), yva, s)
        auc = roc_auc_score(vy, vs)
        print(f"  C={c:<7g} FF++ val video AUROC {auc:.4f}", flush=True)
        if auc > best_auc:
            best_c, best_auc = c, auc
    clf = LogisticRegression(C=best_c, max_iter=2000).fit(Xtr, ytr)
    print(f"chosen C={best_c} (val {best_auc:.4f})", flush=True)

    names = a.sets or sorted(f[len("eval_"):-4] for f in os.listdir("data/manifests") if f.startswith("eval_") and f.endswith(".csv"))
    src = {}
    if os.path.exists("outputs/E1_source_only/source_only.csv"):
        src = {r["set"]: r for r in pd.read_csv("outputs/E1_source_only/source_only.csv").to_dict("records")}
    for variant in ("linear", "knn"):
        os.makedirs(f"outputs/E0/univfd_L14/{variant}/eval", exist_ok=True)
    for name in names:
        df = pd.read_csv(f"data/manifests/eval_{name}.csv", dtype={"video_id": str, "source_video_id": str})
        X = cached_features(visual, f"eval_{name}", df, device)
        scores = {"linear": 1 / (1 + np.exp(-clf.decision_function(X.astype(np.float32)))),
                  "knn": knn_scores(Xtr, ytr, X)}
        line = f"{name:26s}"
        for variant, s in scores.items():
            res = summarize(df.video_id.to_numpy(), df.label.to_numpy(), s)
            res.update(set=name, source_only_meta=src.get(name, {}).get("auroc_meta"), source_only_pixel=src.get(name, {}).get("auroc_pixel"),
                       method=f"univfd_{variant}")
            json.dump(res, open(f"outputs/E0/univfd_L14/{variant}/eval/{name}.json", "w"), indent=1)
            line += f"  {variant}: frame={res['frame_auroc']:.3f} video={res['video_auroc']:.3f}"
        print(line, flush=True)
    cols = ["set", "frame_auroc", "video_auroc", "video_auroc_lo", "video_auroc_hi", "video_eer", "video_tpr_at_1fpr",
            "video_tpr_at_5fpr", "frame_ap", "n_real_videos", "n_fake_videos", "source_only_meta", "source_only_pixel"]
    for variant in ("linear", "knn"):
        d = f"outputs/E0/univfd_L14/{variant}/eval"
        rows = [json.load(open(f"{d}/{f}")) for f in sorted(os.listdir(d)) if f.endswith(".json")]
        pd.DataFrame(rows)[[c for c in cols if c in rows[0]]].sort_values("set").to_csv(f"{d}/summary.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
