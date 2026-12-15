"""How much does FF++ identity overlap between splits inflate the in-domain (FF++ validation/test) AUROC?
Per REAL video of the FF++ val and test split: max cosine similarity of its (middle-frame) face to any FF++ TRAIN face (ArcFace).
Videos with max cosine >= 0.45 are 'overlapping'. The in-domain AUROC of a trained model is recomputed on the test set with all rows
whose source video is an overlapping real video removed, and compared with the full set.   python scripts/60_ffpp_identity_effect.py
"""
import os, sys, json
import cv2, numpy as np, pandas as pd, torch
from insightface.app import FaceAnalysis
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from saneclip.metrics import video_aggregate
from sklearn.metrics import roc_auc_score
z = np.load("data/identity_arcface512.npz", allow_pickle=True); ok = z["ok"]
T = torch.nn.functional.normalize(torch.from_numpy(z["emb"][ok].astype(np.float32)), dim=1).cuda()
app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"], providers=["CUDAExecutionProvider", "CPUExecutionProvider"]); app.prepare(ctx_id=0, det_size=(320, 320))
def emb(p):
    img = cv2.copyMakeBorder(cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR), 48, 48, 48, 48, cv2.BORDER_REPLICATE); f = app.get(img)
    return max(f, key=lambda q: (q.bbox[2]-q.bbox[0])*(q.bbox[3]-q.bbox[1])).normed_embedding if f else None
tv = pd.read_csv("data/manifests/train_val.csv", dtype=str); te = pd.read_csv("data/manifests/eval_ffpp_test.csv", dtype=str)
out = []
for name, df in (("val", tv[tv.split == "val"]), ("test", te)):
    r = df[df.label == "0"]
    for v, g in r.groupby("video_id"):
        e = emb(g.path.iloc[len(g)//2])
        if e is not None:
            out.append(dict(split=name, video_id=v, source_video_id=g.source_video_id.iloc[0], max_cos=(T @ torch.from_numpy(e).cuda()).max().item()))
S = pd.DataFrame(out); S.to_csv("outputs/tables/ffpp_identity_overlap_videos.csv", index=False)
for sp in ("val", "test"):
    s = S[S.split == sp]; print(sp, "real videos", len(s), "| max_cos>=0.45:", int((s.max_cos >= .45).sum()), f"({(s.max_cos >= .45).mean():.1%})", "| >=0.35:", int((s.max_cos >= .35).sum()))
ov = set(S[(S.split == "test") & (S.max_cos >= .45)].source_video_id)
res = {}
for name, d in (("L14 A1 seed0", "outputs/E0/L14_paired_90ep_seed0"), ("L14 A2 seed0", "outputs/E0/L14_recon_90ep_seed0"), ("B16 A1 90ep", "outputs/E0/B16_paired_90ep_seed0")):
    p = pd.read_csv(f"{d}/eval/preds_ffpp_test.csv", dtype={"video_id": str}); m = te.set_index("path")
    p["src"] = m.source_video_id.reindex(p.path).to_numpy()
    def vauc(x):
        _, y, sc = video_aggregate(x.video_id.to_numpy(), x.label.to_numpy(), x.score.to_numpy()); return roc_auc_score(y, sc), len(y)
    a_all, n_all = vauc(p); a_cl, n_cl = vauc(p[~p.src.isin(ov)])
    print(f"{name:14s} FF++ test video AUROC all {a_all:.4f} (n={n_all}) | without overlapping identities {a_cl:.4f} (n={n_cl}) | change {(a_cl-a_all)*100:+.2f} points")
