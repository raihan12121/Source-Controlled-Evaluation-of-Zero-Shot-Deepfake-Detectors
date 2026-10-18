"""E0 baseline: Effort (Yan et al., ICML 2025), official FF++-trained checkpoint, evaluated on OUR crops and manifests.

Model code is taken UNMODIFIED from the official repository (external/Effort-AIGI-Detection): the SVD-residual layers are
exec'd from its source file, so no part of the architecture is re-implemented here. The checkpoint trained on
FaceForensics++ is the one released by the authors. Input: 224x224 crops, OpenAI CLIP mean/std (same as the official
config), prediction = softmax(logits)[1].

  python scripts/11_effort_eval.py [--sets celebdf dfdc ...] [--max_rows 0]
Output: outputs/E0/effort_ffpp/eval/<set>.json, summary.csv
"""
import argparse
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import saneclip  # noqa: F401,E402  (sets USE_TF=0 before transformers is imported)
from saneclip.external_eval import evaluate_method  # noqa: E402

REPO = "external/Effort-AIGI-Detection/DeepfakeBench/training/detectors/effort_detector.py"
CLIP_DIR = "external/weights/clip-vit-large-patch14"
CKPT = "external/weights/effort_ffpp.pth"


def load_official_svd_code():
    src = open(REPO, encoding="utf-8").read()
    ns = {"torch": torch, "nn": nn, "F": F, "math": math}
    exec(src[src.index("# Custom module to represent the residual"):], ns)  # SVDResidualLinear + helpers, verbatim
    return ns


class Effort(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import CLIPModel
        ns = load_official_svd_code()
        clip = CLIPModel.from_pretrained(CLIP_DIR)
        self.backbone = ns["apply_svd_residual_to_self_attn"](clip.vision_model, r=1024 - 1)  # official setting for ViT-L/14
        self.head = nn.Linear(1024, 2)

    def forward(self, x):
        return self.head(self.backbone(x)["pooler_output"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--max_rows", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    device = torch.device("cuda")
    model = Effort()
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    ck = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
    ck = {k[len("module."):] if k.startswith("module.") else k: v for k, v in ck.items()}
    res = model.load_state_dict(ck, strict=False)
    # S_r / U_r / V_r are frozen copies of the top singular components that the official code keeps only for its training
    # loss (the forward pass uses weight_main + the residual); they are rebuilt at construction and not in the checkpoint.
    missing = [k for k in res.missing_keys if not k.endswith((".S_r", ".U_r", ".V_r"))]
    print(f"checkpoint keys: {len(ck)}, missing {len(res.missing_keys)} (of which loss-only S_r/U_r/V_r: "
          f"{len(res.missing_keys) - len(missing)}), unexpected {len(res.unexpected_keys)}", flush=True)
    if missing or res.unexpected_keys:
        print("  missing (first 5):", missing[:5], " unexpected (first 5):", res.unexpected_keys[:5])
        raise SystemExit("checkpoint does not match the official architecture; refusing to evaluate")
    model.to(device).eval()

    @torch.no_grad()
    def score(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        return torch.softmax(logits.float(), dim=1)[:, 1]

    evaluate_method("effort_ffpp", "outputs/E0/effort_ffpp/eval", score, device, a.sets, a.batch_size, a.workers, a.max_rows)


if __name__ == "__main__":
    main()
