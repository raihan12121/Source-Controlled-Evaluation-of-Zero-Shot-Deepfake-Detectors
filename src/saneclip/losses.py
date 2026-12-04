"""Hypersphere regularizers (Wang & Isola 2020), as used by GenD / LNCLIP-DF."""
import torch


def alignment_loss(z: torch.Tensor, y: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
    """Mean distance^alpha between same-class pairs of L2-normalised features."""
    d = torch.cdist(z, z).pow(alpha)
    same = (y[:, None] == y[None, :]) & ~torch.eye(len(y), dtype=torch.bool, device=z.device)
    if same.sum() == 0:
        return z.new_zeros(())
    return d[same].mean()


def leak_decorrelation_loss(logit: torch.Tensor, feats: torch.Tensor, y: torch.Tensor, min_n: int = 4) -> torch.Tensor:
    """Source-invariance penalty: squared within-class Pearson correlation between the logit and low-level source
    statistics (score independent of source cues given the label). Mean over classes and features.

    Within-class (not pooled) so that the legitimate real/fake signal is not penalised; a cue that separates a
    subgroup inside a class (for example reconstruction fakes with extra high-frequency energy) is."""
    terms = []
    for c in (0, 1):
        m = y == c
        if int(m.sum()) < min_n:
            continue
        a = logit[m].float()
        a = a - a.mean()
        f = feats[m].float()
        f = f - f.mean(0)
        cov = (a[:, None] * f).mean(0)
        corr = cov / (a.std(unbiased=False) * f.std(0, unbiased=False) + 1e-6)
        terms.append(corr.pow(2).mean())
    if not terms:
        return logit.new_zeros(())
    return torch.stack(terms).mean()


def uniformity_loss(z: torch.Tensor, t: float = 2.0) -> torch.Tensor:
    """log E[exp(-t * ||zi - zj||^2)] over all distinct pairs."""
    n = len(z)
    if n < 2:
        return z.new_zeros(())
    d2 = torch.cdist(z, z).pow(2)
    iu = torch.triu_indices(n, n, offset=1, device=z.device)
    return torch.log(torch.exp(-t * d2[iu[0], iu[1]]).mean() + 1e-12)
