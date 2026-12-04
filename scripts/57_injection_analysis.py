"""Causal test: how does each detector's AUROC change when only ONE class of a clean set is degraded?

Sets: Celeb-DF, DFDCP, DFD, DFDC (clean, base probe AUROC 0.49-0.59). Variants (scripts/55_inject_leak.py): base, real_down,
fake_down (112 px then back to 224), real_jpeg, fake_jpeg (JPEG q40). For each detector and variant: video AUROC averaged over the four
sets, and the change against base. A detector that relies on resolution/compression shifts its score when only one class is degraded:
degrading only the fakes should RAISE AUROC if lower quality is read as "fake", degrading only the reals should LOWER it (reals now look
fake). The response is the sum of the two effects for the same intervention (fake_x - real_x) / 2 = 'shortcut response'.
Bootstrap: over the four sets (n = 4, so intervals are wide; reported for transparency) and the per-set values are in the CSV.

  python scripts/57_injection_analysis.py
Output: outputs/tables/injection.md and injection_auroc.csv
"""
import json
import os

import numpy as np
import pandas as pd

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
SETS = ["celebdf", "dfdcp", "dfd", "dfdc"]
VARS = ["base", "real_down", "fake_down", "real_jpeg", "fake_jpeg"]


def auc(dirs, s):
    v = [json.load(open(f"{d}/eval/{s}.json"))["video_auroc"] for d in dirs if os.path.exists(f"{d}/eval/{s}.json")]
    return float(np.mean(v)) if len(v) == len(dirs) else np.nan


rows = []
for d, dirs in DET.items():
    for s in SETS:
        for v in VARS:
            rows.append(dict(detector=d, set=s, variant=v, auroc=auc(dirs, f"inj_{s}_{v}")))
L = pd.DataFrame(rows)
L.to_csv("outputs/tables/injection_auroc.csv", index=False)
P = L.pivot_table(index=["detector", "set"], columns="variant", values="auroc")
P = P.dropna()
dets = [d for d in DET if d in P.index.get_level_values(0)]
out = ["# Injection test: AUROC change when only one class is degraded", "",
       f"{len(dets)} of {len(DET)} detectors evaluated on all 4 clean sets x 5 variants. Values are mean video AUROC over Celeb-DF, DFDCP, DFD, DFDC.",
       "Change = variant minus base, in AUROC points. 'shortcut response' = (fake_x - real_x) / 2 for resolution (down) and compression (jpeg): "
       "positive = lower quality is read as 'fake'.", "",
       "| detector | base | real_down | fake_down | real_jpeg | fake_jpeg | response (resolution) | response (JPEG) |", "|---|---|---|---|---|---|---|---|"]
res = {}
for d in dets:
    m = P.loc[d].mean()
    ch = {v: (m[v] - m["base"]) * 100 for v in VARS[1:]}
    rr, rj = (ch["fake_down"] - ch["real_down"]) / 2, (ch["fake_jpeg"] - ch["real_jpeg"]) / 2
    res[d] = (rr, rj, m["base"])
    out.append(f"| {d} | {m['base']:.3f} | {ch['real_down']:+.1f} | {ch['fake_down']:+.1f} | {ch['real_jpeg']:+.1f} | {ch['fake_jpeg']:+.1f} | {rr:+.1f} | {rj:+.1f} |")
big = [d for d in dets if abs(res[d][0]) >= 5 or abs(res[d][1]) >= 5]
out += ["", f"{len(big)} of {len(dets)} detectors have a response of 5 AUROC points or more for at least one intervention: " + (", ".join(big) or "none") + "."]
# sets-level consistency: sign of the response in each of the 4 sets
cons = []
for d in dets:
    for kind, (a, b) in {"resolution": ("fake_down", "real_down"), "JPEG": ("fake_jpeg", "real_jpeg")}.items():
        r = [(P.loc[(d, s), a] - P.loc[(d, s), b]) / 2 * 100 for s in SETS]
        if abs(np.mean(r)) >= 5 and (np.sign(r) == np.sign(np.mean(r))).all():
            cons.append(f"{d} ({kind}, {np.mean(r):+.1f}, same sign in 4/4 sets)")
out += ["", "Responses of 5 points or more with the same sign in all four sets: " + ("; ".join(cons) or "none") + "."]
open("outputs/tables/injection.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
