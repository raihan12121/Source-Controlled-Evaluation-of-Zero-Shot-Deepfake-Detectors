"""E0 baseline: Forensics Adapter (Cui et al., CVPR 2025), official FF++-trained checkpoint, evaluated on OUR crops and
manifests with the same harness as every other model.

The official code (external/ForensicsAdapter, class `model.ds.DS`) is used UNMODIFIED. Two details are handled outside it:
  * the official model hard-codes a CLIP download folder on the authors' machine; we redirect it to ~/.cache/clip (the
    same OpenAI ViT-L/14 weights that file holds);
  * at inference only the 'image' key matters for the classification output (`if_boundary` only feeds the auxiliary
    X-ray head), so a zero patch mask is supplied.
Input: our 224x224 crops resized to the official 256x256, OpenAI CLIP mean/std (as in the official config); prediction = softmax(clip_cls_output)[1].

  python scripts/12_forada_eval.py [--sets celebdf dfdc ...] [--max_rows 0]
Output: outputs/E0/forada_ffpp/eval/<set>.json, summary.csv
"""
import argparse
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import saneclip  # noqa: F401,E402
from saneclip.external_eval import evaluate_method  # noqa: E402

REPO = os.path.abspath("external/ForensicsAdapter")
CKPT = "external/weights/forada_ffpp.pth"


def build_model(device):
    sys.path.insert(0, REPO)  # the official repo uses top-level packages named model / trainer / dataset / logger
    cfg = yaml.safe_load(open(f"{REPO}/config/test.yaml", encoding="utf-8"))
    import model.ds as ds_module
    orig_load = ds_module.load
    ds_module.load = lambda name, device="cuda", jit=False, download_root=None: orig_load(
        name, device=device, jit=jit, download_root=os.path.expanduser("~/.cache/clip"))
    m = ds_module.DS(clip_name=cfg["clip_model_name"], adapter_vit_name=cfg["vit_name"], num_quires=cfg["num_quires"],
                     fusion_map=cfg["fusion_map"], mlp_dim=cfg["mlp_dim"], mlp_out_dim=cfg["mlp_out_dim"],
                     head_num=cfg["head_num"], device=device, mode="video")
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    ck = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
    ck = {k[len("module."):] if k.startswith("module.") else k: v for k, v in ck.items()}
    res = m.load_state_dict(ck, strict=False)
    print(f"checkpoint keys {len(ck)}, missing {len(res.missing_keys)}, unexpected {len(res.unexpected_keys)}", flush=True)
    if res.missing_keys or res.unexpected_keys:
        print("  missing (first 5):", res.missing_keys[:5], "\n  unexpected (first 5):", res.unexpected_keys[:5])
        raise SystemExit("checkpoint does not match the official architecture; refusing to evaluate")
    return m.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--max_rows", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    device = torch.device("cuda")
    model = build_model(device)

    @torch.no_grad()
    def score(x):
        n = x.shape[0]
        # official input resolution is 256 (config: resolution: 256); the model itself resizes to 224 for its CLIP branch
        x = torch.nn.functional.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
        if n == 1:  # the official forward squeezes the batch dimension; keep a batch of at least 2
            x = torch.cat([x, x])
        dd = {"image": x, "label": torch.zeros(len(x), dtype=torch.long, device=x.device),
              "if_boundary": torch.zeros(len(x), 256, device=x.device)}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(dd, inference=True)
        model.prob.clear(); model.label.clear(); model.correct = model.total = 0  # the official class accumulates these
        return out["prob"].float()[:n]

    evaluate_method("forada_ffpp", "outputs/E0/forada_ffpp/eval", score, device, a.sets, a.batch_size, a.workers, a.max_rows)


if __name__ == "__main__":
    main()
