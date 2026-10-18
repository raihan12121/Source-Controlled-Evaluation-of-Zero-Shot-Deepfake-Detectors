"""Face crop geometry shared by every dataset (train and test use exactly the same code).

Recipe (matches DeepfakeBench / GenD): largest face, roll-align by the eye line, square crop of side
1.3 x max(bbox w, h) around the bbox centre, resized to 224x224 (INTER_AREA when shrinking).
"""
from __future__ import annotations

import cv2
import numpy as np


def sample_frame_indices(n_frames: int, k: int = 32) -> np.ndarray:
    """k uniformly spaced frame indices in [0, n_frames-1] (fewer if the video is shorter)."""
    if n_frames <= 0:
        return np.array([], dtype=int)
    return np.unique(np.linspace(0, n_frames - 1, min(k, n_frames)).round().astype(int))


def laplacian_var(img_bgr: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def to224(img: np.ndarray, mode: str = "std", out: int = 224, matched_px: int = 128) -> np.ndarray:
    """Bring an already-cropped face image to out x out.

    Non-square images (e.g. 178x218 CelebA-style crops) are first centre-cropped to a square (no distortion).
    mode 'std'     : shrink with INTER_AREA / enlarge with INTER_CUBIC.
    mode 'matched' : resolution-matched variant. Shrink to matched_px x matched_px (INTER_AREA) and enlarge to out
                     (INTER_CUBIC), so every image has the same effective resolution regardless of its source size.
    """
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    img = img[y0:y0 + s, x0:x0 + s]
    if mode == "matched":
        img = cv2.resize(img, (matched_px, matched_px), interpolation=cv2.INTER_AREA if s > matched_px else cv2.INTER_CUBIC)
        return cv2.resize(img, (out, out), interpolation=cv2.INTER_CUBIC)
    if s == out:
        return img.copy()
    return cv2.resize(img, (out, out), interpolation=cv2.INTER_AREA if s > out else cv2.INTER_CUBIC)


def roll_angle(kps) -> float:
    """Eye-line angle in degrees (0 = upright)."""
    le, re = np.asarray(kps[0], float), np.asarray(kps[1], float)
    return float(np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0])))


def align_crop(img: np.ndarray, bbox, kps, margin: float = 1.3, out: int = 224, max_roll: float | None = None) -> np.ndarray:
    """Roll-aligned square crop. `kps` are the 5 landmarks [left eye, right eye, nose, mouth l, mouth r].

    The crop is cut at native resolution (one affine warp, no full-frame copy) and then shrunk to `out` with
    INTER_AREA so large faces are not aliased. If `max_roll` is set and the eye-line angle exceeds it (typical of
    profile views where the eye landmarks are unreliable), the face is cropped without rotation.
    """
    x1, y1, x2, y2 = [float(v) for v in bbox]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(x2 - x1, y2 - y1) * margin
    angle = roll_angle(kps)
    if max_roll is not None and abs(angle) > max_roll:
        angle = 0.0
    s = max(int(round(side)), 8)
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)  # rotate so the eye line becomes horizontal
    M[0, 2] += s / 2.0 - cx
    M[1, 2] += s / 2.0 - cy
    crop = cv2.warpAffine(img, M, (s, s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    interp = cv2.INTER_AREA if s > out else cv2.INTER_CUBIC
    return cv2.resize(crop, (out, out), interpolation=interp)
