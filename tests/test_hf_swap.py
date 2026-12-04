"""hf_swap must keep the low frequencies of the reconstruction and take the high frequencies from the real frame."""
import numpy as np
from PIL import Image

from saneclip.data.dataset import hf_swap


def band_energy(a, lo, hi):
    f = np.abs(np.fft.fftshift(np.fft.fft2(a.astype(np.float64) - a.mean()))) ** 2
    yy, xx = np.indices(a.shape)
    r = np.hypot(yy - a.shape[0] / 2, xx - a.shape[1] / 2)
    return f[(r >= lo) & (r < hi)].sum()


def test_hf_swap_takes_high_band_from_donor_and_keeps_low_band():
    rng = np.random.default_rng(0)
    yy, xx = np.indices((64, 64))
    smooth = (128 + 60 * np.sin(xx / 6.0) * np.cos(yy / 7.0))           # low-frequency picture
    noisy = smooth + rng.normal(0, 25, smooth.shape)                    # same picture + high-frequency noise
    to_img = lambda a: Image.fromarray(np.clip(np.repeat(a[..., None], 3, 2), 0, 255).astype(np.uint8))
    recon, real = to_img(noisy), to_img(smooth)                         # recon has MORE high frequency than real
    out = np.asarray(hf_swap(recon, real, cutoff=0.25))[..., 0]
    hi = lambda a: band_energy(np.asarray(a)[..., 0] if a.ndim == 3 else a, 0.3 * 64, 64)
    lo = lambda a: band_energy(np.asarray(a)[..., 0] if a.ndim == 3 else a, 1, 0.2 * 64)
    r_ = np.asarray(recon); s_ = np.asarray(real)
    assert hi(out) < 0.2 * hi(r_)                    # high band now follows the (smooth) real frame
    assert abs(hi(out) - hi(s_)) < 0.5 * hi(r_)
    assert abs(lo(out) - lo(r_)) < 0.05 * lo(r_)     # low band unchanged
