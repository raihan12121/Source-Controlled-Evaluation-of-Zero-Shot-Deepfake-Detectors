"""Phase 3.3 (audit item M11): validate the ArcFace same-person threshold and report an identity-disjoint FF++ in-domain test.

A. Threshold validation on sets with KNOWN identities (labels from the file names, not from ArcFace):
     Celeb-DF real videos shared by DF40 (Celeb__id<N>_<video>; 59 people) and DFD real videos (dfd_<actor>__<scene>; two-person
     scenes, where the largest face can be either actor, are left out, and the duplicated actor numbers of Phase 2 are merged).
   One middle crop per video, the same embedding call as scripts/59 and 60 (buffalo_l, 48-px replicate border). For every pair
   of videos: cosine, same person or not. Reported: share of same-person pairs >= t (sensitivity), share of different-person
   pairs >= t (false-match rate per pair) for t in 0.25 / 0.35 / 0.45, and the max-over-gallery false-match rate, which is what
   scripts/59 and 60 actually use (max over ~129k FF++ train faces). The latter is estimated from the external real sets, whose
   people are known not to be in FF++ (different datasets, Phase 2: no shared images).
B. The "80 % of FF++ train reals match another train video" reference row of identity_overlap.md: script 59 excluded only crops
   with the SAME source_video_id. In FF++, the Deepfakes and FaceSwap fake <x>_<y> has source x but shows the face of y, so the
   person of real video y is still in the gallery under another source id. Recomputed here excluding every crop that carries the
   person (real y, recon y, F2F/NT y_*, DF/FS *_y).
C. Identity-disjoint FF++ test: a test real video "overlaps" when its max cosine to the train crops that carry a train person is
   >= 0.45 (0.35 as a sensitivity). Every test video that shows an overlapping person (real s; fakes s_* and *_s) is removed.
   Video-level AUROC on the full and the disjoint test, for every detector with FF++ test predictions; percentile CI by resampling
   the 70 FF++ test pairs (the connected units: real a, real b, fakes a_b and b_a), B = 2000.

  python scripts/85_identity_threshold.py      -> outputs/tables/phase3/identity_threshold.md, identity_pairs.csv,
                                                  ffpp_identity_disjoint.csv
"""
import os
import re
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from insightface.app import FaceAnalysis
from sklearn.metrics import roc_auc_score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.chdir(ROOT)
sys.path.insert(0, "src")
from saneclip.metrics import video_aggregate  # noqa: E402
from saneclip.provenance import DFD_SHARED_ACTORS, DFD_SHARED_SCENES  # noqa: E402

OUT = "outputs/tables/phase3"
os.makedirs(OUT, exist_ok=True)
THR = (0.25, 0.35, 0.45)
B = 2000
app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"], providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(320, 320))


def emb(p):
    img = cv2.copyMakeBorder(cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR), 48, 48, 48, 48, cv2.BORDER_REPLICATE)
    f = app.get(img)
    return max(f, key=lambda q: (q.bbox[2] - q.bbox[0]) * (q.bbox[3] - q.bbox[1])).normed_embedding if f else None


def middle(df):
    return df.groupby("video_id").path.agg(lambda s: sorted(s)[len(s) // 2])


def main():
    lines = ["# Phase 3.3: ArcFace threshold and identity-disjoint FF++ test (scripts/85)\n"]
    # ---------------- A. labelled identities ----------------
    lab = []
    d = pd.read_csv("data/manifests/eval_df40_simswap.csv", dtype=str)
    for v, p in middle(d[(d.label == "0") & d.path.str.contains("Celeb__id")]).items():
        lab.append(("celebdf", "cdf" + re.search(r"Celeb__id(\d+)_", p)[1], p))
    d = pd.read_csv("data/manifests/eval_dfd.csv", dtype=str)
    for v, p in middle(d[d.label == "0"]).items():
        m = re.search(r"dfd_(?:real_)?(\d+)__(.+)$", v)
        if m[2] in DFD_SHARED_SCENES:
            continue
        lab.append(("dfd", "dfd" + DFD_SHARED_ACTORS.get(m[1], m[1]), p))
    E, keep = [], []
    for k, (ds, pid, p) in enumerate(lab):
        e = emb(p)
        if e is not None:
            E.append(e); keep.append(k)
    E = np.stack(E); L = pd.DataFrame([lab[k] for k in keep], columns=["set", "person", "path"])
    pr = []
    for ds in ("celebdf", "dfd"):
        idx = np.flatnonzero(L.set == ds)
        S = E[idx] @ E[idx].T
        same = (L.person.to_numpy()[idx][:, None] == L.person.to_numpy()[idx][None, :])
        iu = np.triu_indices(len(idx), 1)
        s, sm = S[iu], same[iu]
        # rank-1: is a video's nearest other video the same person?
        S2 = S.copy(); np.fill_diagonal(S2, -1)
        nn = S2.argmax(1); has_mate = same.sum(1) > 1
        r1 = float((same[np.arange(len(idx)), nn])[has_mate].mean())
        ths = np.unique(s)
        far = np.array([(s[~sm] >= t).mean() for t in ths[::max(1, len(ths) // 2000)]])
        frr = np.array([(s[sm] < t).mean() for t in ths[::max(1, len(ths) // 2000)]])
        eer_t = ths[::max(1, len(ths) // 2000)][np.argmin(np.abs(far - frr))]
        for t in THR:
            pr.append(dict(set=ds, videos=len(idx), people=L.person[idx].nunique(), same_pairs=int(sm.sum()), diff_pairs=int((~sm).sum()),
                           threshold=t, same_person_ge_t=round((s[sm] >= t).mean(), 3), diff_person_ge_t=round((s[~sm] >= t).mean(), 4),
                           eer_threshold=round(float(eer_t), 3), rank1_same_person=round(r1, 3),
                           same_median=round(float(np.median(s[sm])), 3), diff_p99=round(float(np.percentile(s[~sm], 99)), 3),
                           diff_max=round(float(s[~sm].max()), 3)))
    P = pd.DataFrame(pr)
    P.to_csv(f"{OUT}/identity_pairs.csv", index=False)
    lines += ["## A. Threshold on labelled identities (one middle crop per video, all pairs of videos)\n", P.to_markdown(index=False), ""]
    # max-over-gallery false-match rate: external reals (people not in FF++) against the FF++ train gallery
    z = np.load("data/identity_arcface512.npz", allow_pickle=True); ok = z["ok"]
    Tg = torch.nn.functional.normalize(torch.from_numpy(z["emb"][ok].astype(np.float32)), dim=1).cuda()
    gl = np.array([max(((Tg @ torch.from_numpy(e).cuda()).max().item()), -1) for e in E])
    lines += ["Max-over-gallery false matches (the statistic of scripts/59 and 60): these labelled videos are people from other datasets, "
              "matched against all 129k FF++ train faces.\n",
              pd.DataFrame([dict(set=ds, videos=int((L.set == ds).sum()), **{f"share_ge_{t}": round(float((gl[L.set == ds] >= t).mean()), 3) for t in THR},
                                 p99=round(float(np.percentile(gl[L.set == ds], 99)), 3), max=round(float(gl[L.set == ds].max()), 3))
                            for ds in ("celebdf", "dfd")]).to_markdown(index=False), ""]
    # ---------------- B. the 80 % reference ----------------
    tm = pd.read_csv("data/manifests/train_val.csv", dtype=str).set_index("path")
    gp = z["paths"][ok]
    vid = tm.video_id.reindex(gp).to_numpy(); meth = tm.method.reindex(gp).to_numpy(); src = tm.source_video_id.reindex(gp).to_numpy()

    def carries(v, m, s):
        mm = re.match(r"ffpp_(Deepfakes|FaceSwap|Face2Face|NeuralTextures)_(\d+)_(\d+)$", v)
        if mm:
            return "ffpp_" + (mm[3] if mm[1] in ("Deepfakes", "FaceSwap") else mm[2])
        return s
    person = np.array([carries(v, m, s) for v, m, s in zip(vid, meth, src)])
    involves = [set(re.findall(r"_(\d{3})", v)) for v in vid]
    tr = tm[(tm.split == "train") & (tm.category == "real")].reset_index()
    rng = np.random.default_rng(0)
    vids = rng.permutation(tr.video_id.unique())[:150]
    ref = []
    is_real = (meth == "real")
    for v in vids:
        g = tr[tr.video_id == v]; s0 = g.source_video_id.iloc[0]; num = s0.split("_")[1]
        e = emb(g.path.sort_values().iloc[len(g) // 2])
        if e is None:
            continue
        sc = (Tg @ torch.from_numpy(e).cuda()).cpu().numpy()
        a = sc.copy(); a[src == s0] = -1                                    # script 59's rule
        b = sc.copy(); b[(person == s0) | np.array([num in x for x in involves])] = -1   # every crop showing or involving the person
        c = np.where(is_real & (src != s0), sc, -1)                         # other REAL videos only
        ref.append(dict(video=v, rule59=a.max(), excl_person=b.max(), other_reals=c.max()))
    R = pd.DataFrame(ref)
    lines += ["## B. FF++ train reals vs other train videos (the 80 % reference row)\n",
              pd.DataFrame([dict(gallery=k, n=len(R), **{f"share_ge_{t}": round(float((R[k] >= t).mean()), 3) for t in THR},
                                 median=round(float(R[k].median()), 3)) for k in ("rule59", "excl_person", "other_reals")]).to_markdown(index=False),
              "\nrule59 = exclude crops with the same source_video_id (script 59); excl_person = also exclude DF/FS fakes *_y that show the "
              "person and any fake that involves the video number; other_reals = only real crops of other videos.\n"]
    # ---------------- C. identity-disjoint FF++ test ----------------
    te = pd.read_csv("data/manifests/eval_ffpp_test.csv", dtype=str)
    rows = []
    for v, p in middle(te[te.label == "0"]).items():
        e = emb(p)
        if e is None:
            continue
        sc = (Tg @ torch.from_numpy(e).cuda()).cpu().numpy()
        rows.append(dict(video_id=v, num=v.split("_")[-1], max_all=sc.max(), max_reals=sc[is_real].max()))
    O = pd.DataFrame(rows)
    O.to_csv(f"{OUT}/ffpp_test_identity_maxcos.csv", index=False)
    nums = lambda v: set(re.findall(r"_(\d{3})", v))  # noqa: E731
    te["nums"] = te.video_id.map(nums)
    pair = {}
    for v in te.video_id.unique():                      # connected units: {a, b} of a pair
        n = sorted(nums(v))
        if len(n) == 2:
            pair[n[0]] = pair[n[1]] = "-".join(n)
    te["unit"] = te.nums.map(lambda s: pair.get(sorted(s)[0], sorted(s)[0]))
    dets = {}
    for d_ in sorted(os.listdir("outputs/E0")):
        f = f"outputs/E0/{d_}/eval/preds_ffpp_test.csv"
        if os.path.exists(f):
            dets[d_] = f
    for k in ("A1", "A2", "A2F"):
        for i in range(3):
            f = f"outputs/E3_pilot/{k}/seed{i}/eval/preds_ffpp_test.csv"
            if os.path.exists(f):
                dets[f"E3_B16_{k}_seed{i}"] = f
    res = []
    for rule, thr in (("all train crops", 0.45), ("all train crops", 0.35), ("train reals only", 0.45)):
        col = "max_all" if rule == "all train crops" else "max_reals"
        flagged = set(O[O[col] >= thr].num)
        drop = te.nums.map(lambda s: bool(s & flagged))
        units = te.unit.unique()
        for name, f in dets.items():
            p = pd.read_csv(f, dtype={"video_id": str}).drop_duplicates("path")
            p = p.merge(te[["path", "unit"]], on="path", how="left")
            p["drop"] = p.path.map(dict(zip(te.path, drop)))
            vid_, y, s = video_aggregate(p.video_id.to_numpy(), p.label.to_numpy(), p.score.to_numpy())
            V = pd.DataFrame(dict(video_id=vid_, y=y, s=s)).merge(p.drop_duplicates("video_id")[["video_id", "unit", "drop"]], on="video_id")
            a_all = roc_auc_score(V.y, V.s); Vd = V[~V["drop"].astype(bool)]; a_d = roc_auc_score(Vd.y, Vd.s)
            bu = {u: g for u, g in V.groupby("unit")}
            br = np.random.default_rng(1)
            bs = []
            for _ in range(B):
                W = pd.concat([bu[u] for u in br.choice(units, len(units))])
                Wd = W[~W["drop"].astype(bool)]
                if W.y.nunique() == 2 and Wd.y.nunique() == 2:
                    bs.append((roc_auc_score(W.y, W.s), roc_auc_score(Wd.y, Wd.s)))
            bs = np.array(bs)
            ci = lambda x: f"[{np.percentile(x, 2.5):.4f}, {np.percentile(x, 97.5):.4f}]"  # noqa: E731
            res.append(dict(rule=rule, threshold=thr, flagged_people=len(flagged), detector=name, videos_all=len(V), videos_disjoint=len(Vd),
                            auroc_all=round(a_all, 4), auroc_disjoint=round(a_d, 4), change_points=round(100 * (a_d - a_all), 2),
                            change_ci=f"[{100 * np.percentile(bs[:, 1] - bs[:, 0], 2.5):+.2f}, {100 * np.percentile(bs[:, 1] - bs[:, 0], 97.5):+.2f}]",
                            auroc_all_ci=ci(bs[:, 0]), auroc_disjoint_ci=ci(bs[:, 1])))
            print(res[-1], flush=True)
    C = pd.DataFrame(res)
    C.to_csv(f"{OUT}/ffpp_identity_disjoint.csv", index=False)
    lines += ["## C. Identity-disjoint FF++ test (video level)\n",
              f"FF++ test real videos embedded: {len(O)}. Flagged at 0.45 (all train crops): {int((O.max_all >= .45).sum())}; at 0.35: "
              f"{int((O.max_all >= .35).sum())}; at 0.45 against train reals only: {int((O.max_reals >= .45).sum())}.\n",
              C.to_markdown(index=False)]
    open(f"{OUT}/identity_threshold.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("done")


if __name__ == "__main__":
    main()
