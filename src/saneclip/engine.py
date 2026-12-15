"""Training / evaluation engine."""
from __future__ import annotations

import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data.dataset import FaceDataset
from .data.sampler import PairedBatchSampler
from .losses import alignment_loss, leak_decorrelation_loss, uniformity_loss
from .metrics import summarize, threshold_at_fpr, video_aggregate


def subsample_videos(df, n_videos: int, seed: int = 0):
    """Fixed random subset of whole videos (keeps every frame of a chosen video). n_videos <= 0 -> all."""
    if n_videos <= 0:
        return df
    vids = df.drop_duplicates("video_id")
    keep = []
    for _, g in vids.groupby("label"):  # keep both classes represented
        keep += g.sample(min(len(g), n_videos // 2), random_state=seed).video_id.tolist()
    return df[df.video_id.isin(set(keep))]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, ds: FaceDataset, device, batch_size: int = 64, workers: int = 0) -> np.ndarray:
    workers = min(workers, int(os.environ.get("SANECLIP_MAX_WORKERS", workers)))   # Windows memory-commit limit: cap loader processes
    model.eval()
    out = []
    for b in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out.append(torch.sigmoid(model(b["image"].to(device))).float().cpu())
    return torch.cat(out).numpy()


def evaluate(model, df: pd.DataFrame, cfg: dict, device, root: str = "") -> dict:
    ds = FaceDataset(df, train=False, size=cfg["data"]["size"], root=root)
    scores = predict(model, ds, device, cfg["train"].get("eval_batch_size", 64), cfg["train"].get("workers", 0))
    res = summarize(df.video_id.to_numpy(), df.label.to_numpy(), scores)
    res["_scores"] = scores
    return res


@torch.no_grad()
def nuisance_columns(ds: FaceDataset, names) -> list[int]:
    """Column indices of the chosen nuisance concepts ('identity', 'compression', 'resolution', 'dataset')."""
    cols = []
    for n in names:
        if n not in ds.nuisance_index:
            raise ValueError(f"unknown nuisance '{n}'; choose from {list(ds.nuisance_index)}")
        if not ds.nuisance_index[n]:
            raise ValueError(f"nuisance '{n}' requested but the dataset carries no such columns (identity vectors not loaded?)")
        cols += ds.nuisance_index[n]
    return sorted(cols)


@torch.no_grad()
def refit_eraser(model, ds: FaceDataset, device, max_samples: int, class_conditional: bool, batch_size: int = 64,
                 columns=None, workers: int = 0, ridge: float = 0.0, control: str = "none"):
    """Collect L2-normalised features + the chosen nuisance columns under training augmentation, then fit LEACE."""
    if model.eraser is None:
        return None
    model.eval()
    model.eraser.fitted = False  # fit in the raw feature space
    idx = np.random.permutation(len(ds))[:max_samples]
    sub = torch.utils.data.Subset(ds, idx.tolist())
    zs, ns, ys = [], [], []
    for b in DataLoader(sub, batch_size=batch_size, shuffle=False, num_workers=workers):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            z = model.features(b["image"].to(device))
        zs.append(z.float().cpu()); ns.append(b["nuisance"]); ys.append(b["label"])
    X, Z, y = torch.cat(zs), torch.cat(ns), torch.cat(ys)
    if columns is not None:
        Z = Z[:, columns]
    if control == "random":      # E5 control: erase a random concept of the same dimensionality (should NOT help)
        Z = torch.randn_like(Z)
    elif control == "shuffled":  # E5 control: real nuisance values paired with the wrong samples
        Z = Z[torch.randperm(len(Z))]
    elif control != "none":
        raise ValueError(f"unknown erasure.control '{control}'")
    keep = Z.std(0) > 1e-6  # drop constant nuisance columns
    return model.eraser.fit(X, Z[:, keep], y.long() if class_conditional else None, ridge=ridge)


def trainable_state(model) -> dict:
    """Only what training changed: LayerNorm/head parameters and the eraser buffers (about 1 MB instead of 1.2 GB)."""
    st = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    st.update({n: b.detach().cpu() for n, b in model.named_buffers() if n.startswith("eraser")})
    return st


def load_trainable(model, state: dict) -> None:
    """Load `trainable_state` into a model whose frozen backbone already holds the pretrained weights."""
    res = model.load_state_dict(state, strict=False)
    if res.unexpected_keys:
        raise RuntimeError(f"unexpected keys in checkpoint: {res.unexpected_keys[:5]}")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    missing = [k for k in res.missing_keys if k in trainable]
    if missing:
        raise RuntimeError(f"trainable keys missing from checkpoint: {missing[:5]}")


def train(cfg: dict, model, train_df, val_df, out_dir: str, device, root: str = "", identity_vecs=None) -> dict:
    """Train with automatic resume. Returns {'status': 'done' | 'paused', ...}.

    last.pt (trainable state + optimizer + progress) is written after every epoch; if it exists the run continues from it.
    cfg train.max_minutes > 0 makes the run stop cleanly after the first epoch that ends past that wall-clock budget
    (status 'paused'); calling train again resumes. best.pt = trainable state of the best validation epoch.
    """
    t = cfg["train"]
    seed_everything(t["seed"])
    os.makedirs(out_dir, exist_ok=True)
    model.to(device)
    lcfg = cfg.get("leak", {})
    lam_leak = float(lcfg.get("lambda", 0.0)) if lcfg.get("enabled", False) else 0.0
    ds = FaceDataset(train_df, train=True, size=cfg["data"]["size"], aug=cfg["data"].get("aug"), root=root,
                     identity_vecs=identity_vecs, leak_feats=lam_leak > 0)
    sampler = PairedBatchSampler(
        train_df, t["micro_batch"], t["steps_per_epoch"] * t["accum"],
        cfg["data"]["paired_frac"], cfg["data"]["recon_frac"], t["seed"],
    )
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=t.get("workers", 0))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=t["lr_max"], betas=(0.9, 0.999), weight_decay=0.0)
    total = t["epochs"] * t["steps_per_epoch"]
    warm = t["steps_per_epoch"] * t.get("warmup_epochs", 1)

    def lr_at(s: int) -> float:
        if s < warm:
            return t["lr_min"] + (t["lr_max"] - t["lr_min"]) * s / max(1, warm)
        p = (s - warm) / max(1, total - warm)
        return t["lr_min"] + 0.5 * (t["lr_max"] - t["lr_min"]) * (1 + math.cos(math.pi * p))

    val_small = subsample_videos(val_df, t.get("val_videos", 0))
    log, best, step, start_epoch = [], -1.0, 0, 0
    last_path = f"{out_dir}/last.pt"
    if os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        load_trainable(model, ck["state"])
        opt.load_state_dict(ck["opt"])
        log, best, step, start_epoch = ck["log"], ck["best"], ck["step"], ck["epoch"] + 1
        if model.eraser is not None:
            model.eraser.fitted = bool(ck.get("eraser_fitted", False))
        print(f"resumed after epoch {ck['epoch']} (step {step}, best val {best:.4f})", flush=True)
    ecfg = cfg.get("erasure", {})
    cols = None
    if ecfg.get("enabled", True) and model.eraser is not None:
        names = ecfg.get("nuisance", ["identity", "compression", "resolution"])
        cols = nuisance_columns(ds, names)
        print(f"erasure nuisance: {names} -> {len(cols)} columns", flush=True)
    t_run = time.time()
    status = "done"
    epoch = start_epoch - 1
    for epoch in range(start_epoch, t["epochs"]):
        t_ep = time.time()
        sampler.set_epoch(epoch)
        rank = None
        if ecfg.get("enabled", True) and model.eraser is not None and epoch >= ecfg.get("start_epoch", 0):
            rank = refit_eraser(model, ds, device, ecfg.get("fit_samples", 4096),
                                ecfg.get("class_conditional", True), t.get("eval_batch_size", 64), columns=cols,
                                workers=t.get("workers", 0), ridge=ecfg.get("ridge", 0.0),
                                control=ecfg.get("control", "none"))
        model.train()
        it, run = iter(loader), {"ce": 0.0, "al": 0.0, "un": 0.0, "lk": 0.0}
        for _ in range(t["steps_per_epoch"]):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            for _ in range(t["accum"]):
                b = next(it)
                x, y = b["image"].to(device), b["label"].to(device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logit, z = model(x, return_features=True)
                ce = F.binary_cross_entropy_with_logits(logit.float(), y)
                al, un = alignment_loss(z, y.long()), uniformity_loss(z)
                lk = leak_decorrelation_loss(logit, b["leak"].to(device), y.long()) if lam_leak > 0 else ce.new_zeros(())
                loss = (ce + t["alpha"] * al + t["beta"] * un + lam_leak * lk) / t["accum"]
                loss.backward()
                run["ce"] += ce.item() / t["accum"]; run["al"] += al.item() / t["accum"]; run["un"] += un.item() / t["accum"]
                run["lk"] += lk.item() / t["accum"]
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True); step += 1
        n = t["steps_per_epoch"]
        train_s = time.time() - t_ep
        t_val = time.time()
        rec = {"epoch": epoch, "erasure_rank": rank, **{k: v / n for k, v in run.items()},
               "train_s": round(train_s, 1), "train_img_per_s": round(n * t["micro_batch"] * t["accum"] / train_s, 1)}
        # validate every `val_every` epochs (default every epoch) and always after the last one
        val = None
        if (epoch + 1) % max(1, t.get("val_every", 1)) == 0 or epoch == t["epochs"] - 1:
            val = evaluate(model, val_small, cfg, device, root)
            rec.update(val_video_auroc=val["video_auroc"], val_frame_auroc=val["frame_auroc"],
                       val_s=round(time.time() - t_val, 1), val_img_per_s=round(len(val_small) / (time.time() - t_val), 1))
        log.append(rec)
        print(json.dumps(rec), flush=True)
        fitted = bool(model.eraser is not None and model.eraser.fitted)
        if val is not None and val["video_auroc"] > best:
            best = val["video_auroc"]
            torch.save({"state": trainable_state(model), "cfg": cfg, "epoch": epoch, "eraser_fitted": fitted}, f"{out_dir}/best.pt")
        torch.save({"state": trainable_state(model), "opt": opt.state_dict(), "epoch": epoch, "step": step, "best": best,
                    "log": log, "cfg": cfg, "eraser_fitted": fitted}, last_path)
        budget = t.get("max_minutes", 0)
        if budget and (time.time() - t_run) / 60 > budget and epoch < t["epochs"] - 1:
            status = "paused"
            print(f"time budget of {budget} min reached after epoch {epoch}; paused (run again to resume)", flush=True)
            break
    if status == "paused":
        return {"status": "paused", "epoch": epoch, "best_val_video_auroc": best}
    # Operating threshold from SOURCE validation only (full validation set, best epoch)
    ck = torch.load(f"{out_dir}/best.pt", map_location=device, weights_only=False)
    load_trainable(model, ck["state"])
    if model.eraser is not None:
        model.eraser.fitted = bool(ck.get("eraser_fitted", False))
    val = evaluate(model, val_df, cfg, device, root)
    _, vy, vs = video_aggregate(val_df.video_id.to_numpy(), val_df.label.to_numpy(), val["_scores"])
    thr = threshold_at_fpr(vy, vs, 0.05)
    with open(f"{out_dir}/train_log.json", "w") as f:
        json.dump({"log": log, "best_val_video_auroc": best, "best_epoch": int(ck["epoch"]),
                   "full_val_video_auroc": val["video_auroc"], "threshold_fpr5_source_val": thr}, f, indent=2)
    return {"status": "done", "best_val_video_auroc": best, "full_val_video_auroc": val["video_auroc"], "threshold": thr}
