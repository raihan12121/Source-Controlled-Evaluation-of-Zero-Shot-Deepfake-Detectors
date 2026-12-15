"""Phase 1: write per-crop prediction files for UnivFD linear and kNN (they were never saved), from the cached CLIP features of
scripts/10_univfd_baseline.py. Same probe-fitting code and data (no GPU model needed). Checks every set's video AUROC against the stored JSON: linear must match to 1e-6, kNN to 1e-3 (CPU vs GPU top-k tie-breaking); differences are logged.
  python scripts/71_univfd_preds.py      Output: outputs/E0/univfd_L14/{linear,knn}/eval/preds_<set>.csv
"""
import json, os, sys
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from saneclip.metrics import video_aggregate
F = "data/features/univfd_L14"
tv = pd.read_csv("data/manifests/train_val.csv", dtype={"video_id": str, "source_video_id": str})
tv = tv[tv.category != "recon"]
tr_all, va = tv[tv.split == "train"], tv[tv.split == "val"]
tr = pd.concat([g.sample(min(len(g), 20000), random_state=0) for _, g in tr_all.groupby("label")]).sort_index()
va = va.sample(min(len(va), 12000), random_state=0).sort_index()
Xtr, Xva = np.load(f"{F}/train_n40000.npy").astype(np.float32), np.load(f"{F}/val_12000.npy").astype(np.float32)
assert len(Xtr) == len(tr) and len(Xva) == len(va)
ytr, yva = tr.label.to_numpy(), va.label.to_numpy()
best_c, best = None, -1
for c in (0.1, 1.0, 10.0, 100.0, 1000.0):
    s = LogisticRegression(C=c, max_iter=2000).fit(Xtr, ytr).decision_function(Xva)
    _, vy, vs = video_aggregate(va.video_id.to_numpy(), yva, s); a = roc_auc_score(vy, vs)
    if a > best: best_c, best = c, a
clf = LogisticRegression(C=best_c, max_iter=2000).fit(Xtr, ytr)
bank = torch.from_numpy(Xtr); by = torch.from_numpy(ytr.astype(np.float32))
def knn(x, k=5):
    out = []
    for i in range(0, len(x), 2048):
        idx = (torch.from_numpy(x[i:i + 2048]) @ bank.T).topk(k, dim=1).indices; out.append(by[idx].mean(1).numpy())
    return np.concatenate(out)
sets = sorted(f[5:-4] for f in os.listdir(F) if f.startswith("eval_"))
bad = []
for s in sets:
    df = pd.read_csv(f"data/manifests/eval_{s}.csv", dtype={"video_id": str, "source_video_id": str}); X = np.load(f"{F}/eval_{s}.npy").astype(np.float32)
    if len(X) != len(df): bad.append((s, "length")); continue
    sc = {"linear": 1 / (1 + np.exp(-clf.decision_function(X))), "knn": knn(X)}
    for v, x in sc.items():
        _, vy, vs = video_aggregate(df.video_id.to_numpy(), df.label.to_numpy(), x); a = roc_auc_score(vy, vs)
        ref = json.load(open(f"outputs/E0/univfd_L14/{v}/eval/{s}.json"))["video_auroc"]
        tol = 1e-6 if v == "linear" else 1e-3          # kNN: CPU vs GPU top-k tie-breaking moves AUROC by <= 5e-4
        if abs(a - ref) > 1e-6: bad.append(dict(set=s, variant=v, auroc_new=a, auroc_json=ref, written=abs(a - ref) <= tol))
        if abs(a - ref) > tol: continue
        pd.DataFrame({"path": df.path, "video_id": df.video_id, "label": df.label, "score": x}).to_csv(f"outputs/E0/univfd_L14/{v}/eval/preds_{s}.csv", index=False)
os.makedirs("outputs/tables/phase1", exist_ok=True)
pd.DataFrame(bad, columns=["set", "variant", "auroc_new", "auroc_json", "written"]).to_csv("outputs/tables/phase1/univfd_preds_check.csv", index=False)
print("C =", best_c, "| sets", len(sets), "| differences > 1e-6:", len(bad), "| not written:", sum(not b["written"] for b in bad))
