"""End-to-end CPU smoke test: synthetic data -> sampler -> train (with eraser refit) -> evaluate."""
import numpy as np, pandas as pd, torch, torch.nn as nn, yaml
from PIL import Image
from saneclip.engine import train, evaluate
from saneclip.models import build_model


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(3, 16, 4, 4); self.ln = nn.LayerNorm(16); self.o = nn.Linear(16, 16)
    def forward(self, x):
        h = self.c(x).mean((2, 3)); return self.o(self.ln(h))


def make(tmp, n_src=24, size=32):
    rng = np.random.default_rng(0); rows = []
    for s in range(n_src):
        sp = "train" if s < 16 else ("val" if s < 20 else "test")
        base = rng.integers(0, 255, (size, size, 3)).astype(np.float32)
        for lab, tag in [(0, "r"), (1, "f")]:
            for fi in range(3):
                a = base + rng.normal(0, 5, base.shape)
                if lab: a[:, ::2] += 40            # synthetic "forgery" artifact
                p = f"{tmp}/{tag}{s}_{fi}.png"
                Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(p)
                rows.append(dict(path=p, dataset="syn", split=sp, label=lab, video_id=f"{tag}{s}", source_video_id=f"s{s}",
                                 method="x", category="real" if lab == 0 else "fs", frame_idx=fi, orig_w=size, orig_h=size, compression="none"))
    return pd.DataFrame(rows)


def test_train_and_eval(tmp_path):
    torch.manual_seed(0)  # model init must be deterministic (it is created before train() seeds)
    df = make(str(tmp_path))
    cfg = yaml.safe_load(open("configs/base.yaml"))
    cfg["data"]["size"] = 32; cfg["data"]["recon_frac"] = 0.0
    # frozen random conv + LayerNorm + linear head needs a larger LR than the production recipe to learn in a few steps
    cfg["train"].update(epochs=4, steps_per_epoch=10, micro_batch=8, accum=1, workers=0, lr_max=3e-2, seed=0)
    cfg["erasure"]["fit_samples"] = 64
    cfg["erasure"]["nuisance"] = ["compression", "resolution"]   # the synthetic data has no identity vectors
    cfg["model"]["logit_scale"] = 1.0   # the test LR above was tuned for the plain head; production default is 10
    model = build_model(cfg, tiny_backbone=Tiny(), tiny_dim=16)
    assert model.n_backbone_trainable == 32  # LayerNorm weight+bias only
    out = train(cfg, model, df[df.split == "train"], df[df.split == "val"], str(tmp_path / "o"), torch.device("cpu"))
    assert out["best_val_video_auroc"] > 0.8
    res = evaluate(model, df[df.split == "test"], cfg, torch.device("cpu"))
    assert res["video_auroc"] > 0.8 and model.eraser.fitted


def test_pause_and_resume_gives_same_epochs_and_small_checkpoints(tmp_path):
    import os
    torch.manual_seed(0)
    df = make(str(tmp_path))
    cfg = yaml.safe_load(open("configs/base.yaml"))
    cfg["data"]["size"] = 32; cfg["data"]["recon_frac"] = 0.0
    cfg["train"].update(epochs=3, steps_per_epoch=4, micro_batch=8, accum=1, workers=0, lr_max=3e-2, seed=0, max_minutes=1e-9)
    cfg["erasure"]["fit_samples"] = 64
    cfg["erasure"]["nuisance"] = ["compression", "resolution"]   # the synthetic data has no identity vectors
    cfg["model"]["logit_scale"] = 1.0
    out = str(tmp_path / "o")
    tr, va = df[df.split == "train"], df[df.split == "val"]
    m1 = build_model(cfg, tiny_backbone=Tiny(), tiny_dim=16)
    r1 = train(cfg, m1, tr, va, out, torch.device("cpu"))
    assert r1["status"] == "paused" and r1["epoch"] == 0                      # stopped after one epoch, state saved
    assert os.path.exists(f"{out}/last.pt") and not os.path.exists(f"{out}/train_log.json")
    cfg["train"]["max_minutes"] = 0
    torch.manual_seed(0)
    m2 = build_model(cfg, tiny_backbone=Tiny(), tiny_dim=16)                  # same frozen backbone init
    r2 = train(cfg, m2, tr, va, out, torch.device("cpu"))
    assert r2["status"] == "done"
    log = __import__("json").load(open(f"{out}/train_log.json"))["log"]
    assert [r["epoch"] for r in log] == [0, 1, 2]                              # resumed, no repeated or lost epochs
    assert os.path.getsize(f"{out}/best.pt") < 200_000                        # trainable parameters only


def test_val_every_skips_validation_but_still_validates_last_epoch(tmp_path):
    torch.manual_seed(0)
    df = make(str(tmp_path))
    cfg = yaml.safe_load(open("configs/base.yaml"))
    cfg["data"]["size"] = 32; cfg["data"]["recon_frac"] = 0.0
    cfg["train"].update(epochs=5, steps_per_epoch=4, micro_batch=8, accum=1, workers=0, lr_max=3e-2, seed=0, val_every=2)
    cfg["erasure"]["fit_samples"] = 64
    cfg["erasure"]["nuisance"] = ["compression", "resolution"]
    cfg["model"]["logit_scale"] = 1.0
    out = str(tmp_path / "o")
    m = build_model(cfg, tiny_backbone=Tiny(), tiny_dim=16)
    r = train(cfg, m, df[df.split == "train"], df[df.split == "val"], out, torch.device("cpu"))
    assert r["status"] == "done"
    log = __import__("json").load(open(f"{out}/train_log.json"))["log"]
    validated = [rec["epoch"] for rec in log if "val_video_auroc" in rec]
    assert validated == [1, 3, 4]          # epochs 2 and 4 (1-based) and the final epoch
