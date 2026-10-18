"""Unified manifest schema + leakage checks.

One CSV row per face crop. All datasets (train and eval) are described in the same schema so
every split, control and probe is derived from data, not from folder names.
"""
from __future__ import annotations

import pandas as pd

REQUIRED = [
    "path", "dataset", "split", "label", "video_id", "source_video_id",
    "method", "category", "frame_idx", "orig_w", "orig_h", "compression",
]
OPTIONAL = ["identity_id", "phash"]
SPLITS = {"train", "val", "test"}
CATEGORIES = {"real", "fs", "fr", "efs_gan", "efs_diffusion", "fe", "recon", "other"}


def validate(df: pd.DataFrame) -> list[str]:
    """Return a list of problems (empty list = OK)."""
    errs: list[str] = []
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]
    if not set(df["label"].unique()) <= {0, 1}:
        errs.append("label must be 0 (real) or 1 (fake)")
    if not set(df["split"].unique()) <= SPLITS:
        errs.append(f"bad splits: {set(df['split'].unique()) - SPLITS}")
    bad_cat = set(df["category"].unique()) - CATEGORIES
    if bad_cat:
        errs.append(f"bad categories: {bad_cat}")
    if df["path"].duplicated().any():
        errs.append("duplicate paths")
    vl = df.groupby("video_id")["label"].nunique()
    if (vl > 1).any():
        errs.append(f"{int((vl > 1).sum())} videos with mixed labels")
    return errs


def check_leakage(df: pd.DataFrame) -> list[str]:
    """Video-level / source-level / near-duplicate leakage across splits and datasets."""
    errs: list[str] = []
    for col in ("video_id", "source_video_id"):
        n = df.groupby([col])["split"].nunique()
        n = n[n > 1]
        if len(n):
            errs.append(f"{len(n)} {col} values appear in more than one split, e.g. {list(n.index[:3])}")
    if "identity_id" in df.columns and df["identity_id"].notna().any():
        t = df[df.identity_id.notna()]
        n = t.groupby("identity_id")["split"].nunique()
        n = n[n > 1]
        if len(n):
            errs.append(f"{len(n)} identities appear in more than one split")
    if "phash" in df.columns and df["phash"].notna().any():
        t = df[df.phash.notna()]
        g = t.groupby("phash").agg(ns=("split", "nunique"), nd=("dataset", "nunique"))
        bad = g[(g.ns > 1) | (g.nd > 1)]
        if len(bad):
            errs.append(f"{len(bad)} perceptual hashes shared across splits/datasets")
    return errs


def load_manifest(path: str, strict: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path)
    errs = validate(df)
    if strict and errs:
        raise ValueError("; ".join(errs))
    return df
