"""Statistics fix: bootstrap over independent REAL-IMAGE SOURCES (clusters), not over test sets.

18 of the 24 DF40 sets reuse the same 2,000 Celeb-DF real crops, so they are not independent. Clusters (11):
  celebdf_pool = Celeb-DF + the 18 DF40 methods that use the shared Celeb-DF reals;  dfdcp;  dfdc;  dfd;  wild;  deepspeak;
  celeba_like = CollabDiff + StyleCLIP (both 178x218 reals);  MidJourney;  WhichFaceIsReal;  DeepFaceLab;  HeyGen.
Each bootstrap draw resamples clusters with replacement and keeps every set of a drawn cluster (weights = multiplicities).
Recomputes the statistics of the paper that used a set-level bootstrap and prints them next to the old intervals.
  python scripts/62_cluster_bootstrap.py [--csv outputs/tables/full_audit_auroc.csv]     Output: outputs/tables/cluster_bootstrap.md
"""
import argparse
import itertools

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="outputs/tables/full_audit_auroc.csv")
ap.add_argument("--cut", type=float, default=0.7)
ap.add_argument("--B", type=int, default=3000)
a = ap.parse_args()
A = pd.read_csv(a.csv, index_col=0)
leak = A.pop("leak")
POOL = ["DiT", "SiT", "StyleGAN3", "StyleGANXL", "blendface", "e4e", "facedancer", "fomm", "fsgan", "inswap", "lia", "pixart", "sadtalker", "sd2.1",
        "simswap", "tpsm", "uniface", "wav2lip"]
cluster = {s: s for s in A.index}
for m in POOL:
    cluster[f"df40_{m}"] = "celebdf_pool"
cluster["celebdf"] = "celebdf_pool"
cluster["df40_CollabDiff"] = cluster["df40_styleclip"] = "celeba_like"
clusters = sorted(set(cluster.values()))
members = {c: [s for s in A.index if cluster[s] == c] for c in clusters}
rng = np.random.default_rng(0)
sets = list(A.index)
pos = {s: i for i, s in enumerate(sets)}
leaky = (leak.to_numpy() >= a.cut)


def draw():
    """Weights per set from one cluster resample; None if the draw has no clean or no leaky set."""
    w = np.zeros(len(sets))
    for c in rng.choice(clusters, len(clusters)):
        for s in members[c]:
            w[pos[s]] += 1
    return w if (w[~leaky].sum() > 0 and w[leaky].sum() > 0) else None


def wmean(M, w, mask):                      # M: detectors x sets
    ww = w * mask
    return (M * ww).sum(1) / ww.sum()


def rho(x, y):
    return float(np.corrcoef(pd.Series(x).rank(), pd.Series(y).rank())[0, 1])


M = A.to_numpy().T                          # detectors x sets
dets = list(A.columns)
top9 = [i for i, d in enumerate(dets) if A[d].mean() >= 0.74]
out = [f"# Cluster bootstrap over {len(clusters)} independent real-image sources ({a.B} draws)", "",
       "Clusters: " + "; ".join(f"{c} ({len(m)} sets)" for c, m in members.items()), ""]


def ci(bs):
    bs = np.array([b for b in bs if not np.isnan(b)])
    return np.percentile(bs, [2.5, 97.5])


# 1. clean vs leaky rank agreement
one = np.ones(len(sets))
r_all = rho(wmean(M, one, ~leaky), wmean(M, one, leaky)); r_top = rho(wmean(M[top9], one, ~leaky), wmean(M[top9], one, leaky))
b_all, b_top = [], []
for _ in range(a.B):
    w = draw()
    if w is None:
        continue
    b_all.append(rho(wmean(M, w, ~leaky), wmean(M, w, leaky))); b_top.append(rho(wmean(M[top9], w, ~leaky), wmean(M[top9], w, leaky)))
out += ["## 1. Rank agreement between clean and leaky sets (Spearman)", "", "| detectors | estimate | set-level CI (old) | cluster CI (new) |", "|---|---|---|---|"]
old = {"all": "[0.74, 0.89]", "top": "[0.03, 0.63]"}
for name, r, b, o in (("all 24", r_all, b_all, old["all"]), (f"{len(top9)} strongest", r_top, b_top, old["top"])):
    lo, hi = ci(b)
    out.append(f"| {name} | {r:.2f} | {o} | [{lo:.2f}, {hi:.2f}] |")


# 2. leak dependence (weighted two-way fixed effects, reference = L14 A1)
def fe(Mw, w, lk, ref):
    D, S = Mw.shape
    keep = w > 0
    Mw, w, lk = Mw[:, keep], w[keep], lk[keep]
    D, S = Mw.shape
    others = [d for d in range(D) if d != ref]
    X = np.zeros((D * S, D + S + len(others))); y = np.zeros(D * S); sw = np.zeros(D * S); k = 0
    for d in range(D):
        for s in range(S):
            X[k, d] = 1; X[k, D + s] = 1
            if d != ref:
                X[k, D + S + others.index(d)] = lk[s]
            y[k] = Mw[d, s]; sw[k] = np.sqrt(w[s]); k += 1
    coef = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    return coef[D + S:]


ref = dets.index("L14 A1")
est = fe(M, one, leak.to_numpy(), ref) * 10
bs = []
for _ in range(1000):
    w = draw()
    if w is not None and (w > 0).sum() > 6:
        bs.append(fe(M, w, leak.to_numpy(), ref) * 10)
bs = np.array(bs)
others = [d for i, d in enumerate(dets) if i != ref]
OLD = {"UnivFD linear": "[+2.29, +5.41]", "UnivFD kNN": "[+0.59, +3.72]", "L14 A2 recon": "[+0.49, +2.96]", "Forensics Adapter": "[-4.24, -1.41]"}
out += ["", "## 2. Leak dependence: extra AUROC points per +0.1 leak relative to L14 A1", "", "| detector | estimate | set-level CI (old) | cluster CI (new) | cluster CI excludes 0 |", "|---|---|---|---|---|"]
for i, d in enumerate(others):
    lo, hi = np.percentile(bs[:, i], [2.5, 97.5])
    if d in OLD or lo > 0 or hi < 0:
        out.append(f"| {d} | {est[i]:+.2f} | {OLD.get(d, 'excl. 0' if False else '-')} | [{lo:+.2f}, {hi:+.2f}] | {'yes' if lo > 0 or hi < 0 else 'no'} |")
out.append(f"\n{sum(1 for i in range(len(others)) if np.percentile(bs[:, i], 2.5) > 0 or np.percentile(bs[:, i], 97.5) < 0)} of {len(others)} detectors have a cluster interval that excludes 0.")

# 3. head-to-head
DET9 = ["L14 A1", "L14 A2 recon", "Effort", "Forensics Adapter", "UnivFD linear", "SBI", "B16 A1 (90ep)", "DFB srm", "DFB ucf"]
rows = []
for x, y in itertools.combinations(DET9, 2):
    d = (A[x] - A[y]).to_numpy() * 100
    dc, dl = d[~leaky].mean(), d[leaky].mean()
    bsd = []
    for _ in range(2000):
        w = draw()
        if w is None:
            continue
        bsd.append((d * w * ~leaky).sum() / (w * ~leaky).sum() - (d * w * leaky).sum() / (w * leaky).sum())
    lo, hi = ci(bsd)
    rows.append((x, y, dc, dl, dc - dl, lo, hi, np.sign(dc) != np.sign(dl), lo > 0 or hi < 0))
R = pd.DataFrame(rows, columns="a b clean leaky dd lo hi flip sig".split())
out += ["", "## 3. Head-to-head: pairs of strong detectors (clean minus leaky difference)", "",
        f"{int(R.flip.sum())} of {len(R)} pairs flip sign; {int(R.sig.sum())} of {len(R)} have a cluster interval excluding 0; {int((R.flip & R.sig).sum())} both (set-level: 12, 21, 10).", "",
        "| A | B | clean | leaky | clean minus leaky [cluster 95% CI] | flip | sig |", "|---|---|---|---|---|---|---|"]
for _, r in R[R.sig | R.flip].sort_values("dd", key=np.abs, ascending=False).iterrows():
    out.append(f"| {r.a} | {r.b} | {r.clean:+.1f} | {r.leaky:+.1f} | {r.dd:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}] | {'FLIP' if r.flip else ''} | {'sig' if r.sig else ''} |")

# 4. reconstruction negatives by family
FAM = {"celebdf": "face-swap", "dfdcp": "face-swap", "dfdc": "face-swap", "dfd": "face-swap", "wild": "wild", "deepspeak": "wild"}
for m, f in {"deepfacelab": "face-swap", "simswap": "face-swap", "blendface": "face-swap", "facedancer": "face-swap", "fsgan": "face-swap", "inswap": "face-swap",
             "uniface": "face-swap", "heygen": "reenact", "sadtalker": "reenact", "fomm": "reenact", "lia": "reenact", "tpsm": "reenact", "wav2lip": "reenact",
             "CollabDiff": "editing", "styleclip": "editing", "e4e": "editing"}.items():
    FAM[f"df40_{m}"] = f
for s in A.index:
    FAM.setdefault(s, "synthesis")
dA = ((A["L14 A2 recon"] - A["L14 A1"]) * 100).to_numpy()
fam = np.array([FAM[s] for s in A.index])
out += ["", "## 4. Reconstruction negatives (ViT-L/14 A2 minus A1), mean over sets per family", "", "| family | sets | mean | cluster 95% CI |", "|---|---|---|---|"]
for f in ["editing", "synthesis", "face-swap", "reenact", "wild"]:
    mask = fam == f
    bsf = []
    for _ in range(2000):
        c = rng.choice(clusters, len(clusters)); w = np.zeros(len(sets))
        for cc in c:
            for s in members[cc]:
                w[pos[s]] += 1
        if (w * mask).sum() > 0:
            bsf.append((dA * w * mask).sum() / (w * mask).sum())
    lo, hi = ci(bsf)
    out.append(f"| {f} | {int(mask.sum())} | {dA[mask].mean():+.1f} | [{lo:+.1f}, {hi:+.1f}] |")
open("outputs/tables/cluster_bootstrap.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
