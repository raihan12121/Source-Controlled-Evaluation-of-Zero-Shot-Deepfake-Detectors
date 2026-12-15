"""Face-crop dataset with *logged* augmentation parameters.

The logged JPEG quality / resize factor (plus dataset-of-origin and optional ArcFace PCA
vector) form the nuisance vector Z that the eraser removes from the features.
"""
from __future__ import annotations

import io
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms as T

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def hf_swap(img: Image.Image, donor: Image.Image, cutoff: float = 0.25) -> Image.Image:
    """Keep the spectrum of `img` below radius cutoff*N and take everything above it from `donor` (per channel).

    Used for frequency-matched reconstruction negatives: a VAE reconstruction keeps its low/mid-frequency decoder
    artifacts but gets the high-frequency content of the real frame it was made from, so the two no longer differ in
    high-frequency energy (the shortcut measured in WP2/WP3)."""
    a = np.asarray(img, dtype=np.float32)
    b = np.asarray(donor.resize(img.size, Image.BICUBIC), dtype=np.float32)
    h, w = a.shape[:2]
    yy, xx = np.indices((h, w))
    r = np.hypot(yy - h / 2, xx - w / 2)
    high = np.fft.ifftshift(r > cutoff * h)
    out = np.empty_like(a)
    for c in range(a.shape[2]):
        fa, fb = np.fft.fft2(a[..., c]), np.fft.fft2(b[..., c])
        out[..., c] = np.real(np.fft.ifft2(np.where(high, fb, fa)))
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))


import os as _os

# Phase 4 / E4 (paper/AUDIT_draft_v4.md): evaluation-only views of the stored crop, applied before any resize. Unset by default,
# so every earlier run is unchanged. Default band 0.115 = the part of the 1.3x-margin crop outside the face detector box
# (the box spans 1/1.3 of the side); SANECLIP_EVAL_BAND=0.2 gives the probes' `border` band of scripts/47 (which cuts into the face).
EVAL_VIEW = _os.environ.get("SANECLIP_EVAL_VIEW", "")
BAND = float(_os.environ.get("SANECLIP_EVAL_BAND", 0.115))


def eval_view(img: Image.Image, view: str) -> Image.Image:
    """'border_const': outer band (BAND of the side) set to the CLIP mean colour; 'border_blur': outer band replaced by a strong Gaussian blur of
    the image; 'center': the central (1 - 2*BAND) square (the face) cut out and resized back to the crop size (bicubic)."""
    w, h = img.size
    b = int(BAND * h)
    if view == "center":
        return img.crop((b, b, w - b, h - b)).resize((w, h), Image.BICUBIC)
    a = np.asarray(img).copy()
    if view == "border_const":
        fill = np.array([round(255 * m) for m in CLIP_MEAN], dtype=np.uint8)
    elif view == "border_blur":
        fill = np.asarray(img.filter(ImageFilter.GaussianBlur(8)))
    else:
        raise ValueError(f"unknown SANECLIP_EVAL_VIEW {view!r}")
    inner = a[b:h - b, b:w - b].copy()
    a[:] = fill
    a[b:h - b, b:w - b] = inner
    return Image.fromarray(a)


# Phase 4 / E3: evaluation-only degradation of every crop, 'jpeg:<quality>' or 'down:<factor>' (shrink by factor with INTER_AREA,
# enlarge back with bicubic, as scripts/55_inject_leak.py). Unset by default.
EVAL_DEGRADE = _os.environ.get("SANECLIP_EVAL_DEGRADE", "")


def eval_degrade(img: Image.Image, spec: str) -> Image.Image:
    kind, val = spec.split(":")
    w, h = img.size
    if kind == "jpeg":
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=int(val))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind == "down":
        import cv2
        a = np.asarray(img)
        k = max(8, int(round(w * float(val))))
        a = cv2.resize(cv2.resize(a, (k, k), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)
        return Image.fromarray(a)
    raise ValueError(f"unknown SANECLIP_EVAL_DEGRADE {spec!r}")


LEAK_FEATURES = ("log_hf_energy", "log_laplacian_var", "blockiness", "log_noise")


def lowlevel_feats(img: Image.Image) -> np.ndarray:
    """Cheap source statistics of the image the model actually sees (same family as scripts/47_leak_probes.py):
    high-frequency energy share, Laplacian variance, 8-px block-boundary strength, high-pass noise level."""
    g = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = g.shape
    p = np.abs(np.fft.fft2(g - g.mean())) ** 2
    yy, xx = np.indices((h, w))
    r = np.hypot(np.minimum(yy, h - yy), np.minimum(xx, w - xx))   # radial frequency of the un-shifted spectrum
    hf = p[r > 0.35 * h].sum() / (p.sum() + 1e-6)
    lap = (np.roll(g, 1, 0) + np.roll(g, -1, 0) + np.roll(g, 1, 1) + np.roll(g, -1, 1) - 4 * g)[1:-1, 1:-1]
    dh = np.abs(np.diff(g, axis=1))
    block = dh[:, 7::8].mean() / (dh.mean() + 1e-6)
    blur = (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] + g[1:-1, 1:-1]) / 5
    noise = np.abs(g[1:-1, 1:-1] - blur).mean()
    return np.array([np.log(hf + 1e-8), np.log(lap.var() + 1e-3), block, np.log(noise + 1e-3)], dtype=np.float32)


class FaceDataset(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool, size: int = 224, aug: dict | None = None,
                 datasets: list[str] | None = None, identity_vecs: dict | None = None,
                 root: str = "", leak_feats: bool = False):
        self.df = df.reset_index(drop=True)
        self.train, self.size, self.root = train, size, root
        self.leak_feats = leak_feats  # also return lowlevel_feats of the final image (for the decorrelation penalty)
        self.aug = aug or {}
        self.datasets = datasets or sorted(self.df.dataset.unique())
        self.identity_vecs = identity_vecs  # {path: np.ndarray(k)} cached ArcFace-PCA, optional
        self.k_id = len(next(iter(identity_vecs.values()))) if identity_vecs else 0
        d = len(self.datasets)
        # layout of the per-sample nuisance vector: [JPEG quality, resize factor, dataset one-hot, ArcFace-PCA identity]
        self.nuisance_index = {"compression": [0], "resolution": [1], "dataset": list(range(2, 2 + d)),
                               "identity": list(range(2 + d, 2 + d + self.k_id))}
        self.flip = T.RandomHorizontalFlip()
        self.jitter = T.ColorJitter(0.2, 0.2, 0.2, 0.02)
        self.affine = T.RandomAffine(degrees=5, translate=(0.03, 0.03), scale=(0.95, 1.05))
        self.to_tensor = T.Compose([T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])

    @property
    def nuisance_dim(self) -> int:
        return 2 + len(self.datasets) + self.k_id

    def __len__(self) -> int:
        return len(self.df)

    def _augment(self, img: Image.Image) -> tuple[Image.Image, float, float]:
        a = self.aug
        q, s = 1.0, 1.0  # normalised JPEG quality in [0,1] (1 = none), resize scale (1 = none)
        img = self.flip(img)
        img = self.affine(img)
        img = self.jitter(img)
        if random.random() < a.get("blur_p", 0.1):
            img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 1.5)))
        if random.random() < a.get("resize_p", 0.3):
            s = random.uniform(*a.get("resize_range", (0.4, 1.0)))
            w = max(16, int(self.size * s))
            img = img.resize((w, w), Image.BILINEAR).resize((self.size, self.size), Image.BILINEAR)
        if random.random() < a.get("jpeg_p", 0.5):
            qq = random.randint(*a.get("jpeg_range", (40, 100)))
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=qq)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
            q = qq / 100.0
        return img, q, s

    def __getitem__(self, i: int) -> dict:
        r = self.df.iloc[i]
        img = Image.open(f"{self.root}{r.path}").convert("RGB")
        if not self.train and EVAL_VIEW:
            img = eval_view(img, EVAL_VIEW)
        if not self.train and EVAL_DEGRADE:
            img = eval_degrade(img, EVAL_DEGRADE)
        if img.size != (self.size, self.size):
            img = img.resize((self.size, self.size), Image.BICUBIC)
        q = s = 1.0
        if self.train and self.aug.get("recon_hf_swap", False) and str(getattr(r, "category", "")) == "recon":
            donor = f"{self.root}{r.path}".replace("ffpp_recon/ffpp_recon_", "ffpp/ffpp_")   # the real frame it was made from
            if donor != f"{self.root}{r.path}":
                img = hf_swap(img, Image.open(donor).convert("RGB"), self.aug.get("recon_hf_cutoff", 0.25))
        if self.train:
            img, q, s = self._augment(img)
        onehot = np.zeros(len(self.datasets), dtype=np.float32)
        onehot[self.datasets.index(r.dataset)] = 1.0
        parts = [np.array([q, s], dtype=np.float32), onehot]
        if self.identity_vecs:
            parts.append(np.asarray(self.identity_vecs[r.path], dtype=np.float32))
        out = {
            "image": self.to_tensor(img),
            "label": torch.tensor(float(r.label)),
            "nuisance": torch.from_numpy(np.concatenate(parts)),
            "index": i,
        }
        if self.leak_feats:
            out["leak"] = torch.from_numpy(lowlevel_feats(img))
        return out
