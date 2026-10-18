"""Detector: LayerNorm-tuned backbone -> L2 norm -> (optional) linear eraser -> linear head."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .erasure import LinearEraser


def freeze_all_but_layernorm(module: nn.Module) -> int:
    """Freeze everything except LayerNorm affine params. Returns #trainable params."""
    for p in module.parameters():
        p.requires_grad = False
    n = 0
    for m in module.modules():
        if isinstance(m, nn.LayerNorm):
            for p in m.parameters():
                p.requires_grad = True
                n += p.numel()
    return n


def load_clip_visual(name: str = "ViT-L-14", pretrained: str | None = "openai") -> tuple[nn.Module, int]:
    import os

    if name.startswith("timm:"):   # E9: any timm ViT (e.g. DINOv2); features = pooled token embedding
        import timm

        net = timm.create_model(name[5:], pretrained=pretrained is not None, num_classes=0, img_size=224)
        return net, int(net.num_features)

    import open_clip

    # Prefer the local OpenAI checkpoint (no network) when it is cached; pretrained=None gives random init
    # (only used to measure speed/memory).
    local = os.path.expanduser(f"~/.cache/clip/{name}.pt")
    if pretrained == "openai" and os.path.isfile(local):
        pretrained = local
    model, _, _ = open_clip.create_model_and_transforms(name, pretrained=pretrained)
    visual = model.visual
    dim = getattr(visual, "output_dim", None) or visual.proj.shape[1]
    return visual, int(dim)


class SaneDetector(nn.Module):
    def __init__(self, backbone: nn.Module, feat_dim: int, use_eraser: bool = True, drop: float = 0.0,
                 logit_scale: float = 1.0):
        super().__init__()
        self.backbone = backbone
        self.feat_dim = feat_dim
        self.logit_scale = float(logit_scale)  # fixed temperature for the unit-norm features (1.0 = plain linear head)
        self.eraser = LinearEraser(feat_dim) if use_eraser else None
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(feat_dim, 1)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """L2-normalised backbone features (the space the eraser is fit in)."""
        return F.normalize(self.backbone(x).float(), dim=-1)

    def head_from_features(self, z: torch.Tensor) -> torch.Tensor:
        if self.eraser is not None:
            z = self.eraser(z)
        return self.logit_scale * self.head(self.drop(z)).squeeze(-1)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        z = self.features(x)
        logit = self.head_from_features(z)
        return (logit, z) if return_features else logit


def build_model(cfg: dict, tiny_backbone: nn.Module | None = None, tiny_dim: int | None = None) -> SaneDetector:
    m = cfg["model"]
    if tiny_backbone is not None:  # used by tests / smoke runs
        backbone, dim = tiny_backbone, tiny_dim
    else:
        backbone, dim = load_clip_visual(m["name"], m["pretrained"])
    # Gradient checkpointing: without it ViT-L activations at micro-batch 64 exceed 8 GB and Windows spills to system
    # memory (measured: 2.9 img/s instead of 35). Numerically identical, see tests/test_models.py.
    if tiny_backbone is None and m.get("grad_checkpointing", True) and hasattr(backbone, "set_grad_checkpointing"):
        backbone.set_grad_checkpointing(True)
    n_train = freeze_all_but_layernorm(backbone) if m.get("layernorm_only", True) else sum(
        p.numel() for p in backbone.parameters()
    )
    model = SaneDetector(backbone, dim, use_eraser=m.get("use_eraser", True), drop=m.get("dropout", 0.0),
                         logit_scale=m.get("logit_scale", 1.0))
    model.n_backbone_trainable = n_train
    return model
