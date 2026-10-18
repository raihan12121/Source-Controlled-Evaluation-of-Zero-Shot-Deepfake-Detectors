"""Phase P0 / Step 0: can this GPU train the chosen backbone? Reports img/s and peak VRAM for a
forward+backward step with bf16, LayerNorm-only tuning and gradient checkpointing.

  python scripts/benchmark_throughput.py --name ViT-B-16 --pretrained none --mb 16
  python scripts/benchmark_throughput.py --name ViT-L-14 --pretrained openai --mb 8

Speed does not depend on the weights, so `--pretrained none` (random init) is fine for models whose
weights are not downloaded yet.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from saneclip.models import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="ViT-B-16")
    ap.add_argument("--pretrained", default="none")
    ap.add_argument("--mb", type=int, default=16, help="micro-batch size")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--no_ckpt", action="store_true", help="disable gradient checkpointing")
    a = ap.parse_args()

    cfg = {"model": {"name": a.name, "pretrained": None if a.pretrained == "none" else a.pretrained,
                     "layernorm_only": True, "use_eraser": True}}
    model = build_model(cfg).cuda().train()
    if not a.no_ckpt and hasattr(model.backbone, "set_grad_checkpointing"):
        model.backbone.set_grad_checkpointing(True)
    x = torch.randn(a.mb, 3, 224, 224, device="cuda")
    y = (torch.rand(a.mb, device="cuda") > 0.5).float()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    torch.cuda.reset_peak_memory_stats()
    t0 = None
    for i in range(a.steps):
        if i == 3:
            torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = model(x)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit.float(), y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = time.time() - t0
    n = (a.steps - 3) * a.mb
    res = {
        "model": a.name, "micro_batch": a.mb, "grad_checkpointing": not a.no_ckpt,
        "img_per_s": round(n / dt, 1), "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "trainable_backbone_params": model.n_backbone_trainable,
    }
    print(json.dumps(res))


if __name__ == "__main__":
    main()
