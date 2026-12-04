"""Official crop geometries of the external detectors (Phase 3.1, scripts/82 and 89), cut on the fly.

The D: drive cannot hold ~130k extra 256 / 380 px PNGs, so scripts/89 stores only the GEOMETRY of each official crop
(source file, black padding, DeepfakeBench affine matrix, SBI box) and this dataset cuts the crop when a detector reads it.
The cut is the same arithmetic as scripts/82 (DeepfakeBench img_align_crop, SBI crop_face(phase='test')).
Rows whose source was a video frame carry a saved PNG crop instead (`crop_png`).
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

from .data.dataset import CLIP_MEAN, CLIP_STD

DFB_DST = np.array([[30.2946, 51.6963], [65.5318, 51.5014], [48.0252, 71.7366], [33.5493, 92.3655], [62.7299, 92.2041]], np.float32)


def dfb_matrix(kps, res=256, scale=1.3):
    from skimage import transform as trans
    dst = DFB_DST.copy()
    dst[:, 0] += 8.0
    dst *= res / 112
    margin = res * (scale - 1) / 2.0
    dst += margin
    dst *= res / (res + 2 * margin)
    tf = trans.SimilarityTransform()
    tf.estimate(np.asarray(kps, np.float32), dst)
    return tf.params[0:2, :]


def sbi_box(bbox, H, W):
    x0, y0, x1, y1 = [float(v) for v in bbox]
    w, h = x1 - x0, y1 - y0
    wm, hm = w / 8, h / 8
    return max(0, int(y0 - hm)), min(H, int(y1 + hm) + 1), max(0, int(x0 - wm)), min(W, int(x1 + wm) + 1)


def read_bgr(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def cut(row, kind: str) -> np.ndarray:
    """BGR official crop for one row of the scripts/89 geometry table."""
    if isinstance(row.get("crop_png"), str) and row["crop_png"]:
        return read_bgr(row["crop_png"])
    im = read_bgr(row["src"])
    P = int(row["pad"])
    im = cv2.copyMakeBorder(im, P, P, P, P, cv2.BORDER_CONSTANT, value=0)
    if kind == "dfb":
        M = np.array([[row["m00"], row["m01"], row["m02"]], [row["m10"], row["m11"], row["m12"]]], np.float64)
        return cv2.warpAffine(im, M, (256, 256))
    return cv2.resize(im[int(row["ya"]):int(row["yb"]), int(row["xa"]):int(row["xb"])], (380, 380))


class OfficialCropDataset(Dataset):
    """Same output as FaceDataset(train=False): CLIP-normalised tensor at `size` (bicubic resize if the crop differs)."""

    def __init__(self, df: pd.DataFrame, kind: str, size: int):
        self.rows = df.reset_index(drop=True).to_dict("records")
        self.kind, self.size = kind, size
        self.to_tensor = T.Compose([T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.fromarray(cv2.cvtColor(cut(r, self.kind), cv2.COLOR_BGR2RGB))
        if img.size != (self.size, self.size):
            img = img.resize((self.size, self.size), Image.BICUBIC)
        return {"image": self.to_tensor(img), "label": torch.tensor(float(r["label"])), "index": i}
