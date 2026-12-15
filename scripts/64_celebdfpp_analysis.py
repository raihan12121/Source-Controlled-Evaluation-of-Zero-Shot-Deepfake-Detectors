"""Celeb-DF++ analysis: frame AUROC of every detector (saved predictions) on the 21 per-method sets, next to each set's leak.
Clean = leak (all-feature source-only AUROC) < 0.70. Output: outputs/tables/celebdfpp_auroc.csv, celebdfpp.md"""
import importlib.util, os, sys, itertools
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
E0 = "outputs/E0"
DFB = ["ucf", "srm", "spsl", "f3net", "core", "recce", "effnb4", "capsule", "ffd", "cnnaug", "meso4", "meso4incep"]
DET = {"L14 A1": [f"{E0}/L14_paired_90ep_seed0", f"{E0}/L14_A1_90ep_seed1", f"{E0}/L14_A1_90ep_seed2"],
       "L14 A2 recon": [f"{E0}/L14_recon_90ep_seed0", f"{E0}/L14_A2_90ep_seed1", f"{E0}/L14_A2_90ep_seed2"],
       "B16 A1 (90ep)": [f"{E0}/B16_paired_90ep_seed0"],
       "B16 A1 (12ep)": [f"outputs/E3_pilot/A1/seed{i}" for i in range(3)], "B16 A2 (12ep)": [f"outputs/E3_pilot/A2/seed{i}" for i in range(3)],
       "B16 A2f (12ep)": [f"outputs/E3_pilot/A2F/seed{i}" for i in range(3)],
       "Effort": [f"{E0}/effort_ffpp"], "Forensics Adapter": [f"{E0}/forada_ffpp"], "SBI": [f"{E0}/sbi_ffc23"], "Xception (DFB-ckpt)": [f"{E0}/xception_ffpp"],
       **{f"DFB {d}": [f"{E0}/dfb_{d}"] for d in DFB}}
sets = sorted(open("outputs/celebdfpp_sets.txt").read().split()); sets = [s for s in sets if s != "celebdfpp"]
leak = pd.read_csv("outputs/E1_source_only/leak_probes.csv").set_index("set")["all"]
rows = {}
for d, dirs in DET.items():
    for s in sets:
        v = []
        for p in dirs:
            f = f"{p}/eval/preds_{s}.csv"
            if os.path.exists(f):
                x = pd.read_csv(f).drop_duplicates("path"); v.append(roc_auc_score(x.label, x.score))
        rows[(d, s)] = np.mean(v) if v else np.nan
A = pd.Series(rows).unstack().T       # sets x detectors
A["leak"] = leak.reindex(A.index); A.to_csv("outputs/tables/celebdfpp_auroc.csv")
print("detectors with data:", int(A.drop(columns="leak").notna().all().sum()), "of", A.shape[1] - 1, "| missing:", list(A.columns[A.isna().any()]))
clean = A.leak < 0.7; print("clean sets:", int(clean.sum()), "leaky:", int((~clean).sum()))
M = A.drop(columns="leak")
t = pd.DataFrame({"clean mean": M[clean].mean(), "leaky mean": M[~clean].mean()}); t["gap"] = t["leaky mean"] - t["clean mean"]
print((t * 100).round(1).sort_values("clean mean", ascending=False).to_string())
rho = lambda a, b: np.corrcoef(a.rank(), b.rank())[0, 1]
print("rank agreement clean vs leaky (all detectors):", round(rho(t["clean mean"], t["leaky mean"]), 2))
top = t["clean mean"].sort_values().index[-9:]; print("9 strongest:", round(rho(t.loc[top, "clean mean"], t.loc[top, "leaky mean"]), 2))
print("pairs (A-B) clean vs leaky:")
for a, b in [("Forensics Adapter", "Effort"), ("Forensics Adapter", "L14 A1"), ("L14 A1", "L14 A2 recon"), ("SBI", "DFB srm"), ("Effort", "L14 A1")]:
    print(f"  {a} - {b}: clean {100*(M.loc[clean,a]-M.loc[clean,b]).mean():+.1f}  leaky {100*(M.loc[~clean,a]-M.loc[~clean,b]).mean():+.1f}")
print("\nper-set (leak, L14 A1, Effort, Forensics Adapter, SBI):"); print((A[["leak", "L14 A1", "Effort", "Forensics Adapter", "SBI"]]).round(2).sort_values("leak").to_string())
