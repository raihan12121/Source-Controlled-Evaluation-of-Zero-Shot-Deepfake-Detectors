"""Phase 1.7 (paper/AUDIT_draft_v4.md, M8): Table 2 recomputed on the full detector x DF40 matrix, separating the sets each
matched variant actually changed.

A matched set counts as 'changed' unless its decoded pixels equal the original's for every one of 40 sampled crops
(20 per class). For 256 x 256 real and fake the pair-min variant resamples 256 -> 256 and is expected to be identical.
Reports per variant: Kendall tau of the detector ranking (mean AUROC over sets) and mean |change| per detector-set cell,
over all 24 methods and over the changed ones only, plus the 15 largest single-cell changes over the whole matrix.
  python scripts/74_counterfactual_v2.py        Output: outputs/tables/phase1/counterfactual_v2.md, counterfactual_cells.csv
"""
import json, os
import cv2, numpy as np, pandas as pd
DF40 = ("CollabDiff DiT MidJourney StyleGANXL deepfacelab heygen pixart sadtalker sd2.1 simswap styleclip whichfaceisreal SiT StyleGAN3 "
        "e4e blendface facedancer fsgan inswap uniface fomm lia tpsm wav2lip").split()
E0 = "outputs/E0"; DFB = "ucf srm spsl f3net core recce effnb4 capsule ffd cnnaug meso4 meso4incep".split()
DET = {"L14 A1": [f"{E0}/L14_paired_90ep_seed0", f"{E0}/L14_A1_90ep_seed1", f"{E0}/L14_A1_90ep_seed2"],
       "L14 A2 recon": [f"{E0}/L14_recon_90ep_seed0", f"{E0}/L14_A2_90ep_seed1", f"{E0}/L14_A2_90ep_seed2"],
       "B16 A1 (90ep)": [f"{E0}/B16_paired_90ep_seed0"],
       "B16 A1 (12ep)": [f"outputs/E3_pilot/A1/seed{i}" for i in range(3)], "B16 A2 (12ep)": [f"outputs/E3_pilot/A2/seed{i}" for i in range(3)],
       "B16 A2f (12ep)": [f"outputs/E3_pilot/A2F/seed{i}" for i in range(3)],
       "Effort": [f"{E0}/effort_ffpp"], "Forensics Adapter": [f"{E0}/forada_ffpp"], "SBI": [f"{E0}/sbi_ffc23"], "Xception (DFB-ckpt)": [f"{E0}/xception_ffpp"],
       "UnivFD linear": [f"{E0}/univfd_L14/linear"], "UnivFD kNN": [f"{E0}/univfd_L14/knn"], **{f"DFB {d}": [f"{E0}/dfb_{d}"] for d in DFB}}
VARS = {"df40": "original", "df40m": "128 px", "df40p": "pair-min", "df40pj": "pair-min + JPEG 75"}


def auc(dirs, s):
    v = [json.load(open(f"{d}/eval/{s}.json"))["video_auroc"] for d in dirs if os.path.exists(f"{d}/eval/{s}.json")]
    return float(np.mean(v)) if len(v) == len(dirs) else np.nan


def img(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def same_pixels(m, v):
    o = pd.read_csv(f"data/manifests/eval_df40_{m}.csv"); n = pd.read_csv(f"data/manifests/eval_{v}_{m}.csv")
    base = lambda p: os.path.basename(p.replace("\\", "/"))                                   # noqa: E731
    nk = {(y, base(p)): p for p, y in zip(n.path, n.label)}
    smp = pd.concat([g.sample(min(20, len(g)), random_state=0) for _, g in o.groupby("label")])
    for p, y in zip(smp.path, smp.label):
        q = nk.get((y, base(p)))
        if q is None:
            return False
        a, b = img(p), img(q)
        if a is None or b is None or a.shape != b.shape or not np.array_equal(a, b):
            return False
    return True


A = {v: pd.DataFrame({d: {m: auc(DET[d], f"{v}_{m}") for m in DF40} for d in DET}) for v in VARS}
dets = [d for d in DET if all(A[v][d].notna().all() for v in VARS)]
changed = {v: [m for m in DF40 if not same_pixels(m, v)] for v in list(VARS)[1:]}
md = ["# Counterfactual re-analysis (Table 2), full matrix", "", f"Detectors with every cell: {len(dets)} ({', '.join(d for d in DET if d not in dets) or 'none'} missing).", ""]
for v in list(VARS)[1:]:
    md.append(f"- {VARS[v]}: {len(changed[v])} of 24 methods changed; unchanged (pixel-identical sample): {', '.join(m for m in DF40 if m not in changed[v]) or 'none'}")


def tau(a, b):
    n = len(a); s = sum(np.sign(a[i] - a[j]) * np.sign(b[i] - b[j]) for i in range(n) for j in range(i + 1, n)); return s / (n * (n - 1) / 2)


md += ["", "| variant | sets | Kendall tau (all 24 sets) | mean abs change (all) | sets changed | Kendall tau (changed only) | mean abs change (changed only) |",
       "|---|---|---|---|---|---|---|"]
cells = []
for v in list(VARS)[1:]:
    O, V = A["df40"][dets], A[v][dets]
    c = changed[v]
    md.append(f"| {VARS[v]} | 24 | {tau(O.mean().values, V.mean().values):.2f} | {(V - O).abs().values.mean() * 100:.1f} | {len(c)} | "
              f"{tau(O.loc[c].mean().values, V.loc[c].mean().values):.2f} | {(V.loc[c] - O.loc[c]).abs().values.mean() * 100:.1f} |")
    for m in DF40:
        for d in dets:
            cells.append(dict(variant=VARS[v], method=m, detector=d, original=O.loc[m, d], matched=V.loc[m, d], change=(V.loc[m, d] - O.loc[m, d]) * 100,
                              set_changed=m in c))
C = pd.DataFrame(cells); C.to_csv("outputs/tables/phase1/counterfactual_cells.csv", index=False)
md += ["", "## 15 largest single-cell changes (AUROC points), all variants, all detectors", "", "| variant | method | detector | original | matched | change |", "|---|---|---|---|---|---|"]
for _, r in C.reindex(C.change.abs().sort_values(ascending=False).index).head(15).iterrows():
    md.append(f"| {r.variant} | {r.method} | {r.detector} | {r.original:.3f} | {r.matched:.3f} | {r.change:+.1f} |")
md += ["", "## Largest change per variant", ""]
for v in list(VARS)[1:]:
    r = C[C.variant == VARS[v]].loc[lambda x: x.change.abs().idxmax()]
    md.append(f"- {VARS[v]}: {r.detector} on {r.method}, {r.change:+.1f}")
open("outputs/tables/phase1/counterfactual_v2.md", "w", encoding="utf-8").write("\n".join(md) + "\n"); print("\n".join(md))
