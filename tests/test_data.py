import numpy as np, pandas as pd
from saneclip.data.manifest import validate, check_leakage
from saneclip.data.sampler import PairedBatchSampler


def _df():
    rows = []
    for v in range(20):
        sp = "train" if v < 14 else ("val" if v < 17 else "test")
        rows.append(dict(path=f"r{v}", dataset="ffpp", split=sp, label=0, video_id=f"r{v}", source_video_id=f"s{v}",
                         method="real", category="real", frame_idx=0, orig_w=1, orig_h=1, compression="c23"))
        rows.append(dict(path=f"f{v}", dataset="ffpp", split=sp, label=1, video_id=f"f{v}", source_video_id=f"s{v}",
                         method="df", category="fs", frame_idx=0, orig_w=1, orig_h=1, compression="c23"))
        rows.append(dict(path=f"x{v}", dataset="ffpp", split=sp, label=1, video_id=f"x{v}", source_video_id=f"s{v}",
                         method="recon", category="recon", frame_idx=0, orig_w=1, orig_h=1, compression="c23"))
    return pd.DataFrame(rows)


def test_validate_ok_and_leak_detection():
    df = _df()
    assert validate(df) == [] and check_leakage(df) == []
    bad = df.copy(); bad.loc[bad.path == "f0", "split"] = "test"
    assert check_leakage(bad)  # source s0 now spans train/test
    bad2 = df.copy(); bad2.loc[0, "label"] = 3
    assert validate(bad2)


def test_sampler_pairs_share_source_and_balance():
    df = _df(); tr = df[df.split == "train"].reset_index(drop=True)
    s = PairedBatchSampler(tr, 16, 5, paired_frac=0.5, recon_frac=0.5, seed=0)
    batches = list(s); assert len(batches) == 5
    for b in batches:
        assert len(b) == 16
        sub = tr.iloc[b]
        assert abs((sub.label == 1).sum() - 8) <= 0
        pairs = sub.iloc[:8]
        for i in range(0, 8, 2):
            assert pairs.iloc[i].source_video_id == pairs.iloc[i + 1].source_video_id
            assert pairs.iloc[i].label == 0 and pairs.iloc[i + 1].label == 1
    assert (sum(any(tr.iloc[b].category == "recon") for b in batches)) > 0
    assert list(PairedBatchSampler(tr, 16, 5, seed=0)) == list(PairedBatchSampler(tr, 16, 5, seed=0))


def test_sampler_recon_only_when_requested():
    df = _df(); tr = df[df.split == "train"].reset_index(drop=True)
    # recon_frac = 0: never a reconstruction negative, neither in pairs nor in the unpaired part
    for paired in (0.0, 0.5):
        s = PairedBatchSampler(tr, 16, 20, paired_frac=paired, recon_frac=0.0, seed=1)
        assert not any((tr.iloc[b].category == "recon").any() for b in s)
    # recon_frac = 0.5, no pairing: roughly half of the unpaired fakes are reconstructions
    s = PairedBatchSampler(tr, 16, 200, paired_frac=0.0, recon_frac=0.5, seed=1)
    frac = np.mean([(tr.iloc[b].category == "recon").sum() / 8 for b in s])
    assert 0.4 < frac < 0.6
    # batches stay class balanced
    assert all((tr.iloc[b].label == 1).sum() == 8 for b in s)


def test_nuisance_columns_select_the_requested_concepts(tmp_path):
    import numpy as np
    from PIL import Image
    from saneclip.data.dataset import FaceDataset
    from saneclip.engine import nuisance_columns
    import pytest
    paths = []
    for i in range(3):
        p = str(tmp_path / f"{i}.png"); Image.fromarray(np.full((16, 16, 3), 100 + i, np.uint8)).save(p); paths.append(p)
    df = _df().iloc[:3].copy(); df["path"] = paths
    ident = {p: np.arange(5, dtype=np.float32) + i for i, p in enumerate(paths)}
    ds = FaceDataset(df, train=False, size=16, identity_vecs=ident)
    item = ds[0]["nuisance"]
    assert len(item) == ds.nuisance_dim == 2 + 1 + 5                               # q, s, 1 dataset, 5 identity
    assert nuisance_columns(ds, ["identity"]) == [3, 4, 5, 6, 7]
    assert nuisance_columns(ds, ["compression", "resolution"]) == [0, 1]
    assert nuisance_columns(ds, ["identity", "compression", "resolution"]) == [0, 1, 3, 4, 5, 6, 7]
    with pytest.raises(ValueError):
        nuisance_columns(ds, ["nonsense"])
    ds_noid = FaceDataset(df, train=False, size=16)
    with pytest.raises(ValueError):
        nuisance_columns(ds_noid, ["identity"])                                    # identity requested but not loaded
