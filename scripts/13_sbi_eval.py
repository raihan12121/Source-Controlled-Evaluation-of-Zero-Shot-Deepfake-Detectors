"""E0 baseline: SBI (Shiohara & Yamasaki, CVPR 2022), the authors' official EfficientNet-B4 weights trained on FF++ c23,
evaluated on OUR crops and manifests with the same harness as every other model.

Architecture = `efficientnet_pytorch.EfficientNet` b4 with 2 classes, exactly as in the official `Detector` (the official
class downloads ImageNet weights that the checkpoint overwrites anyway, so the architecture is built from its name only).
Official inference feeds RGB in [0, 1] at 380x380 (no mean/std); we undo our CLIP normalisation and resize 224 -> 380.
Prediction = softmax(logits)[1].

  python scripts/13_sbi_eval.py [--sets ...] [--max_rows 0]
Output: outputs/E0/sbi_ffc23/eval/<set>.json, summary.csv
"""
import argparse
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import saneclip  # noqa: F401,E402
from saneclip.data.dataset import CLIP_MEAN, CLIP_STD  # noqa: E402
from saneclip.external_eval import evaluate_method  # noqa: E402

CKPT = "external/weights/sbi_ffc23.tar"


class SBIDetector(nn.Module):
    def __init__(self):
        super().__init__()
        from efficientnet_pytorch import EfficientNet
        self.net = EfficientNet.from_name("efficientnet-b4", num_classes=2)

    def forward(self, x):
        return self.net(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--max_rows", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    device = torch.device("cuda")
    model = SBIDetector()
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)["model"]
    res = model.load_state_dict(ck, strict=False)
    print(f"checkpoint keys {len(ck)}, missing {len(res.missing_keys)}, unexpected {len(res.unexpected_keys)}", flush=True)
    if res.missing_keys or res.unexpected_keys:
        print("  missing:", res.missing_keys[:5], " unexpected:", res.unexpected_keys[:5])
        raise SystemExit("checkpoint does not match the official architecture; refusing to evaluate")
    model.to(device).eval()
    mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def score(x):
        x = (x * std + mean).clamp(0, 1)                                                  # back to RGB in [0, 1]
        x = F.interpolate(x, size=(380, 380), mode="bilinear", align_corners=False)         # official input size
        return torch.softmax(model(x).float(), dim=1)[:, 1]

    evaluate_method("sbi_ffc23", "outputs/E0/sbi_ffc23/eval", score, device, a.sets, a.batch_size, a.workers, a.max_rows)


if __name__ == "__main__":
    main()
