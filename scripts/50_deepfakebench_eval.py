"""WP5: evaluate DeepfakeBench's released FF++-trained detectors (v1.0.1 weights) on OUR crops with the common harness.

Architectures are the UNMODIFIED DeepfakeBench detector classes (external/DeepfakeBench/training/detectors), built from
their own config files. Only two things are changed around them:
  * the detector package's __init__ (which imports all 30 detectors and their optional dependencies) is replaced by a
    stub that provides the same DETECTOR registry, so only the requested detector is imported;
  * the ImageNet weights each constructor loads (config 'pretrained') are replaced by an empty state dict, because the
    released checkpoint overwrites every weight afterwards (verified: no missing trainable keys, see log).
Input: our 224 crops, un-normalised from CLIP mean/std, resized to the official 256, normalised with mean = std = 0.5.
Checkpoints are loaded with torch.load(weights_only=True) (no pickled code is executed).

  python scripts/50_deepfakebench_eval.py --detector ucf [--sets ...] [--max_rows 0]
Output: outputs/E0/dfb_<detector>/eval/<set>.json
"""
import argparse
import importlib
import os
import sys
import tempfile
import types

import torch
import torch.nn.functional as F
import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import saneclip  # noqa: F401,E402
from saneclip.data.dataset import CLIP_MEAN, CLIP_STD  # noqa: E402
from saneclip.external_eval import evaluate_method  # noqa: E402

DB = os.path.join(ROOT, "external", "DeepfakeBench", "training")
W = os.path.join(ROOT, "external", "weights", "deepfakebench")
# name -> (module file, config file, weight file)
SPEC = {"ucf": ("ucf_detector", "ucf", "ucf_best.pth"), "srm": ("srm_detector", "srm", "srm_best.pth"),
        "spsl": ("spsl_detector", "spsl", "spsl_best.pth"), "f3net": ("f3net_detector", "f3net", "f3net_best.pth"),
        "core": ("core_detector", "core", "core_best.pth"), "recce": ("recce_detector", "recce", "recce_best.pth"),
        "effnb4": ("efficientnetb4_detector", "efficientnetb4", "effnb4_best.pth"),
        "capsule": ("capsule_net_detector", "capsule_net", "capsule_best.pth"), "ffd": ("ffd_detector", "ffd", "ffd_best.pth"),
        "cnnaug": ("resnet34_detector", "resnet34", "cnnaug_best.pth"), "meso4": ("meso4_detector", "meso4", "meso4_best.pth"),
        "meso4incep": ("meso4Inception_detector", "meso4Inception", "meso4Incep_best.pth")}


def build(name):
    mod_name, cfg_name, wfile = SPEC[name]
    # detector files import SummaryWriter (training only); the real module drags in this machine's broken TensorFlow
    tb = types.ModuleType("torch.utils.tensorboard")
    tb.SummaryWriter = type("SummaryWriter", (), {"__init__": lambda self, *a, **k: None})
    sys.modules["torch.utils.tensorboard"] = tb
    # loss/__init__ imports the Multi-attention detector, which imports kornia at module level but only uses it inside
    # that detector's constructor (never built here); an empty module is enough
    sys.modules.setdefault("kornia", types.ModuleType("kornia"))
    sys.path.insert(0, DB)
    from metrics.registry import DETECTOR  # noqa: E402
    stub = types.ModuleType("detectors")
    stub.__path__ = [os.path.join(DB, "detectors")]
    stub.DETECTOR = DETECTOR
    sys.modules["detectors"] = stub
    importlib.import_module(f"detectors.{mod_name}")
    cfg = yaml.safe_load(open(os.path.join(DB, "config", "detector", f"{cfg_name}.yaml")))
    # placeholder "ImageNet" state: only conv1 (SPSL/F3Net widen it to more input channels); every weight is then
    # overwritten by the released checkpoint. EfficientNet-B4 is built from its architecture definition instead.
    empty = os.path.join(tempfile.gettempdir(), "dfb_placeholder_state.pth")
    torch.save({"conv1.weight": torch.zeros(32, 3, 3, 3)}, empty)
    if name == "effnb4":
        cfg["pretrained"] = False
    elif cfg.get("pretrained"):
        cfg["pretrained"] = empty
    cls = DETECTOR[cfg["model_name"]]
    cwd = os.getcwd()
    os.chdir(os.path.join(ROOT, "external", "DeepfakeBench"))   # FFD reads ./training/lib/component/MCT/*.png
    try:
        model = cls(cfg)
    finally:
        os.chdir(cwd)
    ck = torch.load(os.path.join(W, wfile), map_location="cpu", weights_only=True)
    ck = ck.get("state_dict", ck)
    ck = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in ck.items()}
    res = model.load_state_dict(ck, strict=False)
    trainable = {n for n, _ in model.named_parameters()}
    missing = [k for k in res.missing_keys if k in trainable]
    print(f"{name}: checkpoint keys {len(ck)}, missing params {len(missing)}, unexpected {len(res.unexpected_keys)}", flush=True)
    if missing:
        print("  missing:", missing[:8])
        raise SystemExit("checkpoint does not cover all parameters of the official architecture; refusing to evaluate")
    if res.unexpected_keys:
        print("  unexpected (ignored):", res.unexpected_keys[:8])
    return model, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True, choices=list(SPEC))
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--max_rows", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    dev = torch.device("cuda")
    model, cfg = build(a.detector)
    model.to(dev).eval()
    res = int(cfg.get("resolution", 256))
    m_in = torch.tensor(cfg.get("mean", [0.5] * 3), device=dev).view(1, 3, 1, 1)
    s_in = torch.tensor(cfg.get("std", [0.5] * 3), device=dev).view(1, 3, 1, 1)
    mean = torch.tensor(CLIP_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def score(x):
        x = (x * std + mean).clamp(0, 1)
        x = F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False)
        x = (x - m_in) / s_in
        out = model({"image": x, "label": torch.zeros(len(x), dtype=torch.long, device=dev)}, inference=True)
        p = out["prob"] if "prob" in out else torch.softmax(out["cls"].float(), dim=1)[:, 1]   # UCF returns logits only
        return p.float().view(-1)

    tag = f"dfb_{a.detector}"
    evaluate_method(tag, f"outputs/E0/{tag}/eval", score, dev, a.sets, a.batch_size, a.workers, a.max_rows)


if __name__ == "__main__":
    main()
