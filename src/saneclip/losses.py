"""Hypersphere regularizers (Wang & Isola 2020), as used by GenD / LNCLIP-DF."""
import torch


def alignment_loss(z: torch.Tensor, y: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
    """Mean distance^alpha between same-class pairs of L2-normalised features."""
    d = torch.cdist(z, z).pow(alpha)
    same = (y[:, None] == y[None, :]) & ~torch.eye(len(y), dtype=torch.bool, device=z.device)
    if same.sum() == 0:
        return z.new_zeros(())
    return d[same].mean()


def uniformity_loss(z: torch.Tensor, t: float = 2.0) -> torch.Tensor:
    """log E[exp(-t * ||zi - zj||^2)] over all distinct pairs."""
    n = len(z)
    if n < 2:
        return z.new_zeros(())
    d2 = torch.cdist(z, z).pow(2)
    iu = torch.triu_indices(n, n, offset=1, device=z.device)
    return torch.log(torch.exp(-t * d2[iu[0], iu[1]]).mean() + 1e-12)
