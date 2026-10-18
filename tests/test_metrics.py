import numpy as np
from saneclip.metrics import auroc, eer, tpr_at_fpr, video_aggregate, bootstrap_video_ci, summarize, threshold_at_fpr


def test_perfect_and_random():
    y = np.array([0, 0, 1, 1]); s = np.array([.1, .2, .8, .9])
    assert auroc(y, s) == 1.0 and eer(y, s) == 0.0 and tpr_at_fpr(y, s, 0.0) == 1.0
    assert auroc(np.zeros(4), s) != auroc(np.zeros(4), s)  # nan


def test_video_aggregation_and_ci():
    vids = np.repeat(np.arange(40), 5); y = np.repeat(np.arange(40) % 2, 5)
    s = y * 0.6 + np.random.default_rng(0).normal(0, .3, len(y))
    r = summarize(vids, y, s)
    assert r["n_videos"] == 40 and r["video_auroc_lo"] <= r["video_auroc"] <= r["video_auroc_hi"]
    assert r["video_auroc"] > r["frame_auroc"] - 1e-9  # averaging helps


def test_mixed_label_video_raises():
    import pytest
    with pytest.raises(ValueError):
        video_aggregate(["a", "a"], [0, 1], [.1, .2])


def test_threshold_respects_fpr():
    rng = np.random.default_rng(1); y = rng.integers(0, 2, 2000); s = rng.normal(y, 1)
    t = threshold_at_fpr(y, s, 0.05)
    assert (s[y == 0] >= t).mean() <= 0.06
