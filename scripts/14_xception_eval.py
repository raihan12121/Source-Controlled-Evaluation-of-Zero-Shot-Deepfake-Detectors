"""E0 baseline: Xception, DeepfakeBench's released FF++-trained checkpoint (xception_best.pth), evaluated on OUR crops and
manifests with the same harness as every other model.

The network class is loaded UNMODIFIED from DeepfakeBench (external/DeepfakeBench/training/networks/xception.py); only its
registry decorator is stubbed. Official settings (config/detector/xception.yaml): mean = std = 0.5, resolution 256,
2 classes. We undo our CLIP normalisation, resize 224 -> 256 and normalise with 0.5/0.5. Prediction = softmax(logits)[1].

  python scripts/14_xception_eval.py [--sets ...] [--max_rows 0]
Output: outputs/E0/xception_ffpp/eval/<set>.json, summary.csv
"""
import argparse
import importlib.util
import os
import sys
import types

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import saneclip  # noqa: F401,E402
from saneclip.data.dataset import CLIP_MEAN, CLIP_STD  # noqa: E402
from saneclip.external_eval import evaluate_method  # noqa: E402

SRC = "external/DeepfakeBench/training/networks/xception.py"
CKPT = "external/weights/xception_best.pth"


def load_xception_class():
    class _Registry:  # stands in for DeepfakeBench's BACKBONE registry (only used as a class decorator)
        def register_module(self, module_name=None, force=False, module=None):
            return lambda cls: cls

    pkg = types.ModuleType("metrics"); reg = types.ModuleType("metrics.registry"); reg.BACKBONE = _Registry()
    sys.modules["metrics"], sys.modules["metrics.registry"] = pkg, reg
    spec = importlib.util.spec_from_file_location("db_xception", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Xception


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--max_rows", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    device = torch.device("cuda")
    model = load_xception_class()({"mode": "original", "num_classes": 2, "inc": 3, "dropout": False})
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    ck = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
    ck = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in ck.items()}
    ck = {(k[len("backbone."):] if k.startswith("backbone.") else k): v for k, v in ck.items()}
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
        x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)         # official resolution
        x = (x - 0.5) / 0.5                                                                 # official mean/std = 0.5
        logits, _ = model(x)
        return torch.softmax(logits.float(), dim=1)[:, 1]

    evaluate_method("xception_ffpp", "outputs/E0/xception_ffpp/eval", score, device, a.sets, a.batch_size, a.workers, a.max_rows)


if __name__ == "__main__":
    main()
