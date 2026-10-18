"""E10: does a temporal head on frozen per-frame features beat plain score averaging?

For one trained frame-level checkpoint: extract the (post-eraser) L2-normalised features of every frame of (a) the FF++ VAL
videos and (b) the evaluation sets, group them per video in frame order, and compare video-level aggregators:
  mean_prob   mean of the frame probabilities (what the rest of the paper uses)
  mean_logit  mean of the frame logits
  max         max frame logit
  top25       mean of the top-25% frame logits
  attn        learned attention pooling over frames (trained on FF++ val videos only, 5 seeds)
  conv        learned 1D-conv (kernel 3) + attention pooling over the frame sequence (same training)
The learned heads are trained on VAL videos because features of TRAIN frames are already fitted by the frame model (near
separable), so a head trained there would learn nothing about test-time behaviour. No target-domain data is used.

  python scripts/42_temporal_head.py outputs/E0/B16_paired_90ep_seed0
Output: <ckpt dir>/temporal.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import saneclip  # noqa: F401,E402
from saneclip.data.dataset import FaceDataset  # noqa: E402
from saneclip.engine import load_trainable  # noqa: E402
from saneclip.models import build_model  # noqa: E402

T = 16
EVAL = ["ffpp_test", "celebdf", "dfdcp", "dfdc", "wild"]


@torch.no_grad()
def frame_feats(model, df, dev):
    out = []
    for b in DataLoader(FaceDataset(df, train=False, size=224), batch_size=128, shuffle=False, num_workers=4):
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            z = model.features(b["image"].to(dev))
            if model.eraser is not None and model.eraser.fitted:
                z = model.eraser(z)
        out.append(z.float().cpu())
    return torch.cat(out)


def to_sequences(df, F):
    """-> X (n_vid, T, d), mask (n_vid, T), y (n_vid). Frames in order, evenly subsampled to at most T."""
    xs, ms, ys = [], [], []
    d = F.shape[1]
    for _, g in df.assign(_i=np.arange(len(df))).groupby("video_id"):
        g = g.sort_values("frame_idx")
        idx = g._i.to_numpy()
        if len(idx) > T:
            idx = idx[np.linspace(0, len(idx) - 1, T).round().astype(int)]
        x = torch.zeros(T, d)
        x[: len(idx)] = F[idx]
        m = torch.zeros(T)
        m[: len(idx)] = 1
        xs.append(x), ms.append(m), ys.append(float(g.label.iloc[0]))
    return torch.stack(xs), torch.stack(ms), torch.tensor(ys)


class Head(nn.Module):
    def __init__(self, d, conv):
        super().__init__()
        self.conv = nn.Conv1d(d, d, 3, padding=1, groups=1) if conv else None
        self.att = nn.Linear(d, 1)
        self.out = nn.Linear(d, 1)

    def forward(self, x, m):
        h = x
        if self.conv is not None:
            h = h + torch.relu(self.conv(h.transpose(1, 2)).transpose(1, 2))
        a = self.att(h).squeeze(-1).masked_fill(m == 0, -1e9).softmax(-1)
        return self.out((a.unsqueeze(-1) * h).sum(1)).squeeze(-1)


def train_head(Xtr, Mtr, ytr, conv, seed, dev):
    torch.manual_seed(seed)
    h = Head(Xtr.shape[-1], conv).to(dev)
    opt = torch.optim.AdamW(h.parameters(), lr=1e-3, weight_decay=1e-2)
    X, M, y = Xtr.to(dev), Mtr.to(dev), ytr.to(dev)
    for ep in range(150):
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), 64):
            b = perm[i:i + 64]
            loss = nn.functional.binary_cross_entropy_with_logits(h(X[b], M[b]), y[b])
            opt.zero_grad(); loss.backward(); opt.step()
    return h.eval()


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for d in sys.argv[1:]:
        ck = torch.load(f"{d}/best.pt", map_location=dev, weights_only=False)
        model = build_model(ck["cfg"])
        load_trainable(model, ck["state"])
        if model.eraser is not None:
            model.eraser.fitted = bool(ck.get("eraser_fitted", False))
        model.to(dev).eval()

        tv = pd.read_csv("data/manifests/train_val.csv", dtype={"video_id": str, "source_video_id": str})
        val = tv[(tv.split == "val") & (tv.category != "recon")].reset_index(drop=True)
        Fv = frame_feats(model, val, dev)
        Xv, Mv, yv = to_sequences(val, Fv)
        print(d, "val videos", len(yv), "real", int((yv == 0).sum()), flush=True)
        heads = {k: [train_head(Xv, Mv, yv, k == "conv", s, dev) for s in range(5)] for k in ("attn", "conv")}

        res = {}
        for name in EVAL:
            df = pd.read_csv(f"data/manifests/eval_{name}.csv", dtype={"video_id": str, "source_video_id": str})
            if len(df) > 8000:   # balanced frame cap (same as the robustness script's spirit); keeps whole videos
                vids = df.groupby("video_id").label.first()
                keep = pd.concat([vids[vids == c].sample(min(int((vids == c).sum()), 400), random_state=0) for c in (0, 1)]).index
                df = df[df.video_id.isin(keep)].reset_index(drop=True)
            F = frame_feats(model, df, dev)
            X, M, y = to_sequences(df, F)
            # per-video aggregation of frame logits in the SAME subsampled sequences
            with torch.no_grad():
                L = (model.logit_scale * model.head(X.to(dev)).squeeze(-1)).cpu()   # (n, T)
            Mc = M.bool()
            neg = torch.where(Mc, L, torch.full_like(L, -1e9))
            k = (M.sum(1) * 0.25).clamp(min=1).long()
            srt = neg.sort(dim=1, descending=True).values
            top = torch.stack([srt[i, : k[i]].mean() for i in range(len(L))])
            agg = {"mean_prob": (torch.sigmoid(L) * M).sum(1) / M.sum(1),
                   "mean_logit": (L * M).sum(1) / M.sum(1),
                   "max": neg.max(1).values, "top25": top}
            for kind in ("attn", "conv"):
                with torch.no_grad():
                    agg[kind] = torch.stack([h(X.to(dev), M.to(dev)).cpu() for h in heads[kind]]).mean(0)
            res[name] = {k: float(roc_auc_score(y.numpy(), v.detach().numpy())) for k, v in agg.items()}
            res[name]["n_videos"] = int(len(y))
            print(name, {k: round(v, 3) for k, v in res[name].items()}, flush=True)
        json.dump(res, open(f"{d}/temporal.json", "w"), indent=1)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
