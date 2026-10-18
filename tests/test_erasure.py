import torch
from saneclip.erasure import LinearEraser, fit_eraser
from sklearn.linear_model import LogisticRegression, LinearRegression


def _data(n=4000, d=32, k=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, k, generator=g)
    mix = torch.randn(k, d, generator=g)
    x = z @ mix + 0.5 * torch.randn(n, d, generator=g)
    return x, z


def test_cross_covariance_is_zero_after_erasure():
    x, z = _data()
    er = LinearEraser(32)
    er.fit(x, z)
    xe = er(x)
    cc = (xe - xe.mean(0)).T @ (z - z.mean(0)) / len(x)
    assert cc.abs().max() < 1e-3


def test_linear_probe_drops_to_chance_but_signal_orthogonal_to_z_survives():
    x, z = _data()
    y = (z[:, 0] > 0).long()
    er = LinearEraser(32); er.fit(x, z); xe = er(x)
    before = LogisticRegression(max_iter=2000).fit(x[:3000], y[:3000]).score(x[3000:], y[3000:])
    after = LogisticRegression(max_iter=2000).fit(xe[:3000], y[:3000]).score(xe[3000:], y[3000:])
    assert before > 0.9 and after < 0.58
    r2 = LinearRegression().fit(xe[:3000].numpy(), z[:3000].numpy()).score(xe[3000:].numpy(), z[3000:].numpy())
    assert r2 < 0.02


def test_unrelated_direction_preserved():
    x, z = _data()
    u = torch.randn(len(x), 1); x2 = torch.cat([x, u * 3], 1)  # extra feature independent of z
    A, mu = fit_eraser(x2, z)
    xe = x2 - (x2 - mu) @ A
    assert torch.corrcoef(torch.stack([xe[:, -1], x2[:, -1]]))[0, 1] > 0.99  # only chance-level sample correlation with z is removed


def test_within_class_does_not_erase_class_mean_difference():
    x, z = _data()
    y = (torch.rand(len(x)) > 0.5).long()
    shift = torch.zeros(32); shift[0] = 5.0
    x = x + y[:, None] * shift          # label signal independent of z
    z = z + y[:, None] * 0.0
    er = LinearEraser(32); er.fit(x, z, class_labels=y); xe = er(x)
    acc = LogisticRegression(max_iter=2000).fit(xe[:3000], y[:3000]).score(xe[3000:], y[3000:])
    assert acc > 0.95


def test_identity_before_fit():
    er = LinearEraser(8); x = torch.randn(5, 8)
    assert torch.equal(er(x), x)
