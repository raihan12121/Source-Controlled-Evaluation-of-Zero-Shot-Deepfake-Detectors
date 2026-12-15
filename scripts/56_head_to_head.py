"""Which published-style claims flip? Head-to-head comparison of independent strong detectors on clean vs leaky test sets.

For every pair (A, B): mean AUROC difference (A - B) on the source-clean sets (leak < cut) and on the leaky sets (>= cut), the
number of sets A wins in each group, and the difference-of-differences (clean minus leaky) with a bootstrap over sets (5000 draws,
sets resampled within each group). A pair FLIPS when the signs of the two group means differ.
Detectors: the independent strong ones (our ViT-L/14 recipe A1, Effort, Forensics Adapter, UnivFD linear, SBI, and the best two
DeepfakeBench models) plus our reconstruction variant A2 and ViT-B/16 A1 (90 ep) as reference.

  python scripts/56_head_to_head.py [--cut 0.7]
Output: outputs/tables/head_to_head.md
"""
import argparse
import itertools

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--cut", type=float, default=0.7)
a = ap.parse_args()
A = pd.read_csv("outputs/tables/full_audit_auroc.csv", index_col=0)
leak = A.pop("leak")
DET = ["L14 A1", "L14 A2 recon", "Effort", "Forensics Adapter", "UnivFD linear", "SBI", "B16 A1 (90ep)", "DFB srm", "DFB ucf"]
clean, leaky = A.index[leak < a.cut], A.index[leak >= a.cut]
rng = np.random.default_rng(0)
rows = []
for x, y in itertools.combinations(DET, 2):
    d = (A[x] - A[y]) * 100
    dc, dl = d[clean].to_numpy(), d[leaky].to_numpy()
    bs = [dc[rng.integers(0, len(dc), len(dc))].mean() - dl[rng.integers(0, len(dl), len(dl))].mean() for _ in range(5000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    rows.append(dict(a=x, b=y, clean=dc.mean(), leaky=dl.mean(), wins_clean=int((dc > 0).sum()), wins_leaky=int((dl > 0).sum()),
                     dd=dc.mean() - dl.mean(), lo=lo, hi=hi, flip=np.sign(dc.mean()) != np.sign(dl.mean()), sig=(lo > 0) or (hi < 0)))
R = pd.DataFrame(rows)
out = [f"# Head-to-head: clean (leak < {a.cut}, n={len(clean)}) vs leaky (n={len(leaky)}) test sets", "",
       "Mean AUROC difference A - B in points. FLIP = the mean difference changes sign between the groups. "
       "'dd' = clean minus leaky difference with a 95% bootstrap interval over sets; *sig* if the interval excludes 0.", "",
       "| A | B | A-B clean | A-B leaky | A wins clean | A wins leaky | dd [95% CI] | flip | sig |", "|---|---|---|---|---|---|---|---|---|"]
for _, r in R.sort_values("dd", key=np.abs, ascending=False).iterrows():
    out.append(f"| {r.a} | {r.b} | {r.clean:+.1f} | {r.leaky:+.1f} | {r.wins_clean}/{len(clean)} | {r.wins_leaky}/{len(leaky)} | "
               f"{r.dd:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}] | {'FLIP' if r.flip else ''} | {'sig' if r.sig else ''} |")
n = len(R)
out += ["", f"{int(R.flip.sum())} of {n} pairs flip sign; {int(R.sig.sum())} of {n} have a difference-of-differences whose interval excludes 0; "
        f"{int((R.flip & R.sig).sum())} are both."]
open("outputs/tables/head_to_head.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
