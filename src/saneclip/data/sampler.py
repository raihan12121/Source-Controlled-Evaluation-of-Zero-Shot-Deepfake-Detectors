"""Source-aligned batch sampler.

A fraction of each batch is made of same-source (real, fake) pairs, where the fake may be a
manipulated frame or a reconstruction negative of that source. The rest is random but
class-balanced. Deterministic given (seed, epoch).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from torch.utils.data import Sampler


class PairedBatchSampler(Sampler):
    def __init__(self, df: pd.DataFrame, batch_size: int, steps_per_epoch: int,
                 paired_frac: float = 0.5, recon_frac: float = 0.2, seed: int = 0):
        assert batch_size % 2 == 0
        self.bs, self.steps, self.seed, self.epoch = batch_size, steps_per_epoch, seed, 0
        self.paired_frac, self.recon_frac = paired_frac, recon_frac
        df = df.reset_index(drop=True)
        self.real_by_src: dict = {}
        self.fake_by_src: dict = {}
        self.recon_by_src: dict = {}
        for i, (src, lab, cat) in enumerate(zip(df.source_video_id, df.label, df.category)):
            if lab == 0:
                self.real_by_src.setdefault(src, []).append(i)
            elif cat == "recon":
                self.recon_by_src.setdefault(src, []).append(i)
            else:
                self.fake_by_src.setdefault(src, []).append(i)
        self.pair_srcs = sorted(
            s for s in self.real_by_src if s in self.fake_by_src or s in self.recon_by_src
        )
        lab, cat = df.label.to_numpy(), df.category.to_numpy()
        self.reals = np.flatnonzero(lab == 0)
        self.fakes = np.flatnonzero((lab == 1) & (cat != "recon"))      # manipulated fakes
        self.fakes_recon = np.flatnonzero((lab == 1) & (cat == "recon"))  # reconstruction negatives
        if len(self.reals) == 0 or (len(self.fakes) == 0 and len(self.fakes_recon) == 0):
            raise ValueError("need both classes")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.steps

    def __iter__(self):
        rng = np.random.default_rng(self.seed * 100003 + self.epoch)
        n_pairs = int(self.bs * self.paired_frac) // 2 if self.pair_srcs else 0
        for _ in range(self.steps):
            batch: list[int] = []
            for s in rng.choice(self.pair_srcs, n_pairs, replace=True) if n_pairs else []:
                batch.append(int(rng.choice(self.real_by_src[s])))
                use_recon = s in self.recon_by_src and (
                    s not in self.fake_by_src or rng.random() < self.recon_frac
                )
                pool = self.recon_by_src[s] if use_recon else self.fake_by_src[s]
                batch.append(int(rng.choice(pool)))
            rest = (self.bs - len(batch)) // 2
            batch += rng.choice(self.reals, rest).tolist()
            # unpaired fakes: a reconstruction negative with probability recon_frac, otherwise a manipulated fake
            use_recon = (rng.random(rest) < self.recon_frac) if len(self.fakes_recon) else np.zeros(rest, bool)
            if len(self.fakes) == 0:
                use_recon[:] = True
            for r in use_recon:
                batch.append(int(rng.choice(self.fakes_recon if r else self.fakes)))
            yield batch
