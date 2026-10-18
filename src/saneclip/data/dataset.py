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


class FaceDataset(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool, size: int = 224, aug: dict | None = None,
                 datasets: list[str] | None = None, identity_vecs: dict | None = None,
                 root: str = ""):
        self.df = df.reset_index(drop=True)
        self.train, self.size, self.root = train, size, root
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
        if img.size != (self.size, self.size):
            img = img.resize((self.size, self.size), Image.BICUBIC)
        q = s = 1.0
        if self.train:
            img, q, s = self._augment(img)
        onehot = np.zeros(len(self.datasets), dtype=np.float32)
        onehot[self.datasets.index(r.dataset)] = 1.0
        parts = [np.array([q, s], dtype=np.float32), onehot]
        if self.identity_vecs:
            parts.append(np.asarray(self.identity_vecs[r.path], dtype=np.float32))
        return {
            "image": self.to_tensor(img),
            "label": torch.tensor(float(r.label)),
            "nuisance": torch.from_numpy(np.concatenate(parts)),
            "index": i,
        }
