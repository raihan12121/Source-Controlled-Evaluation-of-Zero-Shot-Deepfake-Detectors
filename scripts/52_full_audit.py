"""Final audit over every detector and evaluation set (run after the queue has finished; tolerant of missing cells).

Detectors (up to 33): ours ViT-L/14 A1 / A2 (3 seeds each), ViT-B/16 A1 90 epochs, ViT-B/16 A1 / A2 / A2f (12 epochs, 3 seeds),
Effort, Forensics Adapter, SBI, Xception, UnivFD linear / kNN, and the 12 DeepfakeBench detectors.
Sets: Celeb-DF, DFDCP, DFDC, DFD, WildDeepfake, DeepSpeak, 24 DF40 methods (original + three matched variants).

Output: outputs/tables/full_audit.md and full_audit_auroc.csv
  1. detector x set AUROC matrix with each set's leak            4. leak dependence (two-way fixed effects, set-bootstrap)
  2. clean vs leaky rank agreement at several cuts               5. counterfactual (original vs matched variants)
  3. within-family rank agreement (face-swap / reenactment / synthesis)   6. A1 vs A2 vs A2f on every set
"""
import json
import os

import numpy as np
import pandas as pd

DF40 = ["CollabDiff", "DiT", "MidJourney", "StyleGANXL", "deepfacelab", "heygen", "pixart", "sadtalker", "sd2.1", "simswap", "styleclip",
        "whichfaceisreal", "SiT", "StyleGAN3", "e4e", "blendface", "facedancer", "fsgan", "inswap", "uniface", "fomm", "lia", "tpsm", "wav2lip"]
FAMILY = {"deepfacelab": "swap", "simswap": "swap", "blendface": "swap", "facedancer": "swap", "fsgan": "swap", "inswap": "swap", "uniface": "swap",
          "heygen": "reenact", "sadtalker": "reenact", "fomm": "reenact", "lia": "reenact", "tpsm": "reenact", "wav2lip": "reenact",
          "DiT": "synth", "StyleGANXL": "synth", "sd2.1": "synth", "MidJourney": "synth", "pixart": "synth", "whichfaceisreal": "synth",
          "SiT": "synth", "StyleGAN3": "synth", "CollabDiff": "edit", "styleclip": "edit", "e4e": "edit"}
for s in ("celebdf", "dfdcp", "dfdc", "dfd"):
    FAMILY[s] = "swap"
E0 = "outputs/E0"
DFB = ["ucf", "srm", "spsl", "f3net", "core", "recce", "effnb4", "capsule", "ffd", "cnnaug", "meso4", "meso4incep"]
DET = {"L14 A1": [f"{E0}/L14_paired_90ep_seed0", f"{E0}/L14_A1_90ep_seed1", f"{E0}/L14_A1_90ep_seed2"],
       "L14 A2 recon": [f"{E0}/L14_recon_90ep_seed0", f"{E0}/L14_A2_90ep_seed1", f"{E0}/L14_A2_90ep_seed2"],
       "B16 A1 (90ep)": [f"{E0}/B16_paired_90ep_seed0"],
       "B16 A1 (12ep)": [f"outputs/E3_pilot/A1/seed{i}" for i in range(3)], "B16 A2 (12ep)": [f"outputs/E3_pilot/A2/seed{i}" for i in range(3)],
       "B16 A2f (12ep)": [f"outputs/E3_pilot/A2F/seed{i}" for i in range(3)],
       "Effort": [f"{E0}/effort_ffpp"], "Forensics Adapter": [f"{E0}/forada_ffpp"], "SBI": [f"{E0}/sbi_ffc23"], "Xception (DFB-ckpt)": [f"{E0}/xception_ffpp"],
       "UnivFD linear": [f"{E0}/univfd_L14/linear"], "UnivFD kNN": [f"{E0}/univfd_L14/knn"],
       **{f"DFB {d}": [f"{E0}/dfb_{d}"] for d in DFB}}
ORIG = ["celebdf", "dfdcp", "dfdc", "dfd", "wild", "deepspeak"] + [f"df40_{m}" for m in DF40]
VARS = {"": "original", "m_": "128 px", "p_": "pair-min", "pj_": "pair-min + JPEG"}


def auc(dirs, s):
    v = [json.load(open(f"{d}/eval/{s}.json"))["video_auroc"] for d in dirs if os.path.exists(f"{d}/eval/{s}.json")]
    return float(np.mean(v)) if v else np.nan


def vname(var, m):
    return f"df40{var.rstrip('_')}_{m}"


leak = pd.read_csv("outputs/E1_source_only/leak_probes.csv").set_index("set")["all"]
dets = list(DET)
A = pd.DataFrame({d: {s: auc(DET[d], s) for s in ORIG} for d in dets})                      # sets x detectors
full_dets = [d for d in dets if A[d].notna().all()]
sets_ok = [s for s in ORIG if s in leak.index and A.loc[s].notna().all()]
out = ["# Full audit", "", f"{len(dets)} detectors configured, {len(full_dets)} with every original set evaluated; {len(sets_ok)} of {len(ORIG)} sets complete.", ""]
miss = A.isna().sum()
out.append("Missing cells per detector: " + (", ".join(f"{d} {int(n)}" for d, n in miss.items() if n) or "none") + "\n")

out += ["## 1. AUROC matrix (rows = sets sorted by leak; columns = detectors)", "", "| set | leak | " + " | ".join(dets) + " |", "|---|---|" + "---|" * len(dets)]
for s in sorted(ORIG, key=lambda x: leak.get(x, 9)):
    out.append(f"| {s.replace('df40_', 'DF40 ')} | {leak.get(s, np.nan):.2f} | " + " | ".join(f"{A.loc[s, d]:.3f}" for d in dets) + " |")
A.assign(leak=leak.reindex(A.index)).to_csv("outputs/tables/full_audit_auroc.csv")


def rk(v):
    return pd.Series(v).rank(ascending=False).to_numpy()


def rho(a, b):
    return float(np.corrcoef(rk(a), rk(b))[0, 1])


M = A.loc[sets_ok, full_dets].to_numpy().T                                                   # detectors x sets
lk = leak.reindex(sets_ok).to_numpy()
rng = np.random.default_rng(0)
out += ["", "## 2. Rank agreement between clean and leaky sets (Spearman over detectors; bootstrap over sets)", "", "| cut | n clean | n leaky | Spearman | 95% CI |", "|---|---|---|---|---|"]
for cut in (0.6, 0.7, 0.8, 0.85, 0.9):
    c, l = np.flatnonzero(lk < cut), np.flatnonzero(lk >= cut)
    if len(c) < 2 or len(l) < 2:
        continue
    bs = [rho(M[:, rng.choice(c, len(c))].mean(1), M[:, rng.choice(l, len(l))].mean(1)) for _ in range(2000)]
    out.append(f"| {cut} | {len(c)} | {len(l)} | {rho(M[:, c].mean(1), M[:, l].mean(1)):.2f} | [{np.nanpercentile(bs, 2.5):.2f}, {np.nanpercentile(bs, 97.5):.2f}] |")

out += ["", "## 3. Within-family rank agreement (cleaner half vs leakier half of each family)", "", "| family | n sets | sets (leak) | Spearman |", "|---|---|---|---|"]
for fam in ("swap", "reenact", "synth", "edit"):
    idx = sorted([j for j, s in enumerate(sets_ok) if FAMILY.get(s.replace("df40_", "")) == fam], key=lambda j: lk[j])
    if len(idx) < 4:
        out.append(f"| {fam} | {len(idx)} | too few sets | n/a |")
        continue
    h = len(idx) // 2
    out.append(f"| {fam} | {len(idx)} | " + ", ".join(f"{sets_ok[j].replace('df40_', '')} {lk[j]:.2f}" for j in idx) + f" | {rho(M[:, idx[:h]].mean(1), M[:, idx[h:]].mean(1)):.2f} |")


def fe(Am, lkv, ref=0):
    D, S = Am.shape
    # explicit construction (clearer): columns = detector dummies, set dummies, interaction for every non-reference detector
    cols = D + S + (D - 1)
    X = np.zeros((D * S, cols)); y = np.zeros(D * S); k = 0
    others = [d for d in range(D) if d != ref]
    for d in range(D):
        for s in range(S):
            X[k, d] = 1; X[k, D + s] = 1
            if d != ref:
                X[k, D + S + others.index(d)] = lkv[s]
            y[k] = Am[d, s]; k += 1
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    return coef[D + S:]


ref = full_dets.index("L14 A1") if "L14 A1" in full_dets else 0
c0 = fe(M, lk, ref)
bs = np.array([fe(M[:, ix], lk[ix], ref) for ix in (rng.integers(0, len(lk), len(lk)) for _ in range(1000)) if len(np.unique(ix)) > 5])
out += ["", f"## 4. Leak dependence: extra AUROC points per +0.1 leak relative to {full_dets[ref]} (set effects absorbed; bootstrap over sets)", "",
        "| detector | interaction | 95% CI | excludes 0 |", "|---|---|---|---|"]
others = [d for i, d in enumerate(full_dets) if i != ref]
for i, d in enumerate(others):
    lo, hi = np.percentile(bs[:, i], [2.5, 97.5]) * 10
    out.append(f"| {d} | {c0[i] * 10:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {'yes' if lo > 0 or hi < 0 else 'no'} |")

out += ["", "## 5. Counterfactual: DF40 original vs matched variants", ""]
cm = [m for m in DF40 if all(not np.isnan(auc(DET["L14 A1"], vname(v, m))) for v in VARS)]
out.append(f"Methods with all four variants evaluated for L14 A1: {len(cm)} of {len(DF40)}.\n")
if len(cm) >= 6:
    V = {v: np.array([[auc(DET[d], vname(v, m)) for m in cm] for d in full_dets]) for v in VARS}
    ok = ~np.isnan(np.stack(list(V.values()))).any(axis=(0, 2))
    names = [d for d, o in zip(full_dets, ok) if o]
    V = {v: V[v][ok] for v in VARS}
    out += ["| variant | Kendall tau vs original | mean abs change per detector (points) |", "|---|---|---|"]
    for v in list(VARS)[1:]:
        a, b = V[""].mean(1), V[v].mean(1)
        n = len(a)
        tau = sum(np.sign(a[i] - a[j]) * np.sign(b[i] - b[j]) for i in range(n) for j in range(i + 1, n)) / (n * (n - 1) / 2)
        out.append(f"| {VARS[v]} | {tau:.2f} | {np.abs(V[v] - V['']).mean() * 100:.1f} |")
    out += ["", f"Detectors included: {len(names)}."]

out += ["", "## 6. Reconstruction negatives on every set (ViT-L/14 A2 minus A1, 3 seeds; ViT-B/16 A2 and A2f minus A1)", "",
        "| set | leak | L14 A2-A1 | B16 A2-A1 | B16 A2f-A1 |", "|---|---|---|---|---|"]
for s in sorted(ORIG, key=lambda x: leak.get(x, 9)):
    d1 = (A.loc[s, "L14 A2 recon"] - A.loc[s, "L14 A1"]) * 100
    d2 = (A.loc[s, "B16 A2 (12ep)"] - A.loc[s, "B16 A1 (12ep)"]) * 100
    d3 = (A.loc[s, "B16 A2f (12ep)"] - A.loc[s, "B16 A1 (12ep)"]) * 100
    out.append(f"| {s.replace('df40_', 'DF40 ')} | {leak.get(s, np.nan):.2f} | {d1:+.1f} | {d2:+.1f} | {d3:+.1f} |")
open("outputs/tables/full_audit.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out[:6])); print("...\n" + "\n".join(out[-45:]))
