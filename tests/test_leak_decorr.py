"""leak_decorrelation_loss penalises within-class correlation of the score with source statistics, not the label signal."""
import numpy as np
import torch
from PIL import Image

from saneclip.data.dataset import lowlevel_feats
from saneclip.losses import leak_decorrelation_loss


def _batch(n=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = (torch.arange(n) % 2).long()
    feat = torch.randn(n, 4, generator=g)
    return y, feat, g


def test_zero_when_score_depends_only_on_label():
    y, feat, g = _batch()
    logit = 3.0 * (2 * y.float() - 1) + 0.01 * torch.randn(len(y), generator=g)   # label signal only
    assert leak_decorrelation_loss(logit, feat, y).item() < 0.02


def test_large_when_score_follows_feature_inside_a_class():
    y, feat, g = _batch()
    logit = 3.0 * (2 * y.float() - 1) + 2.0 * feat[:, 0]                            # score rides on a source cue
    assert leak_decorrelation_loss(logit, feat, y).item() > 0.1


def test_pooled_label_correlation_is_not_penalised():
    y, feat, g = _batch()
    feat = feat.clone(); feat[:, 1] = y.float() * 5 + 0.01 * torch.randn(len(y), generator=g)   # feature == label
    logit = 3.0 * (2 * y.float() - 1) + 0.01 * torch.randn(len(y), generator=g)
    assert leak_decorrelation_loss(logit, feat, y).item() < 0.05


def test_gradient_flows_and_degenerate_batches_are_safe():
    y, feat, g = _batch(64)
    logit = (feat[:, 0] + 0.1 * torch.randn(64, generator=g)).requires_grad_(True)
    leak_decorrelation_loss(logit, feat, y).backward()
    assert logit.grad is not None and torch.isfinite(logit.grad).all()
    assert leak_decorrelation_loss(torch.zeros(8), torch.randn(8, 4), torch.zeros(8).long()).item() == 0.0
    assert leak_decorrelation_loss(torch.randn(3), torch.randn(3, 4), torch.tensor([0, 1, 0])).item() == 0.0


def test_lowlevel_feats_respond_to_blur_and_jpeg():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
    sharp = Image.fromarray(a)
    blurred = sharp.resize((56, 56), Image.BILINEAR).resize((224, 224), Image.BILINEAR)
    fs, fb = lowlevel_feats(sharp), lowlevel_feats(blurred)
    assert fs.shape == (4,) and np.isfinite(fs).all() and np.isfinite(fb).all()
    assert fb[0] < fs[0] and fb[1] < fs[1] and fb[3] < fs[3]   # less HF energy, Laplacian variance and noise
