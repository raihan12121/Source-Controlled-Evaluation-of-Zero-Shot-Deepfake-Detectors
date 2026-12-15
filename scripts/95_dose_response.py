"""Phase 4 / E3 (paper/AUDIT_draft_v4.md, Section E): dose-response and a symmetric control for the one-class injection (Section 5.6).

Sets: the four clean sets of scripts/55 (Celeb-DF, DFDCP, DFD, DFDC). Frames: 150 real + 150 fake videos per set, 4 evenly spaced
frames each, drawn from the scripts/55 subsample (seed 0). Doses: JPEG quality 95, 85, 75, 60, 40 and downscale factor 0.75, 0.5,
0.33 (shrink with INTER_AREA, enlarge with bicubic). Each crop is scored ONCE per dose with every crop degraded
(src/saneclip/data/dataset.py, SANECLIP_EVAL_DEGRADE); the three arms are assembled from those scores:
  reals only   degraded reals + base fakes
  fakes only   base reals + degraded fakes
  both         degraded reals + degraded fakes   (the symmetric control: no asymmetry between the classes)
Reading: if 'both' ~ base while the one-class arms move monotonically with the dose, the response is caused by the ASYMMETRY (a
shortcut on quality). If 'both' also moves, the detector is quality-sensitive in itself.
Intervals: paired video bootstrap within set and class (B = 500); pooled over sets by averaging the per-set differences.

  bash scripts/96_e3_run.sh   (pool, scoring of every dose by every detector, then --step compare)
Output: outputs/tables/phase4/e3_dose.{md,csv}
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(HERE, ".."))
spec = importlib.util.spec_from_file_location("ve", os.path.join(HERE, "93_view_eval.py"))
ve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ve)

E3 = "outputs/phase4/e3"
MAN = f"{E3}/manifests/eval_e3pool.csv"
OUT = "outputs/tables/phase4"
SETS = ["celebdf", "dfdcp", "dfd", "dfdc"]
DOSES = ["jpeg:95", "jpeg:85", "jpeg:75", "jpeg:60", "jpeg:40", "down:0.75", "down:0.5", "down:0.33"]
B = 500


def tag(spec):
    return "none" if not spec else spec.replace(":", "")


def pool():
    rng = np.random.default_rng(0)
    parts = []
    for s in SETS:
        b = pd.read_csv(f"data/manifests/eval_inj_{s}_base.csv", dtype={"video_id": str, "source_video_id": str})
        # the scripts/55 base copies are byte-identical PNGs of the original crops; score the originals
        orig = pd.read_csv(f"data/manifests/eval_{s}.csv", dtype={"video_id": str, "source_video_id": str})
        keep = []
        for lab in (0, 1):
            vids = sorted(b[b.label == lab].video_id.unique())
            for v in rng.permutation(vids)[:150]:
                g = orig[orig.video_id == v].sort_values("frame_idx")
                g = g[g.frame_idx.isin(b[b.video_id == v].frame_idx)]
                keep.append(g.iloc[np.unique(np.linspace(0, len(g) - 1, min(4, len(g))).round().astype(int))])
        parts.append(pd.concat(keep).assign(set=s))
    P = pd.concat(parts).reset_index(drop=True)
    os.makedirs(os.path.dirname(MAN), exist_ok=True)
    P.to_csv(MAN, index=False)
    print(P.groupby(["set", "label"]).agg(frames=("path", "size"), videos=("video_id", "nunique")).to_string())


def vauc(y, s, vid):
    v = pd.DataFrame({"v": vid, "y": y, "s": s}).groupby("v").agg(y=("y", "first"), s=("s", "mean"))
    return v


def compare():
    P = pd.read_csv(MAN, dtype={"video_id": str})
    dets = {**{k: f"{ve.os.path.basename(v) if 'E0' in v else 'E3_' + v.split('/')[-2] + '_' + v.split('/')[-1]}" for k, v in ve.OWN.items()},
            **{k: f"univfd_{v}" for k, v in ve.UNIVFD.items()}, **ve.EXT}
    rng = np.random.default_rng(0)
    rows = []
    for name, t in dets.items():
        S = {}
        for spec in [""] + DOSES:
            f = f"{E3}/{tag(spec)}/{t}/preds_e3pool.csv"
            if os.path.exists(f):
                S[spec] = P[["path"]].merge(pd.read_csv(f).drop_duplicates("path")[["path", "score"]], on="path", how="left").score.to_numpy()
        if "" not in S:
            continue
        for s in SETS:
            m = (P.set == s).to_numpy()
            y, vid = P.label.to_numpy()[m], P.video_id.to_numpy()[m]
            vids = pd.Series(vid).drop_duplicates()
            vy = pd.Series(y, index=vid).groupby(level=0).first().reindex(vids).to_numpy()
            agg = {k: pd.Series(x[m], index=vid).groupby(level=0).mean().reindex(vids).to_numpy() for k, x in S.items()}
            base = agg[""]
            i0, i1 = np.flatnonzero(vy == 0), np.flatnonzero(vy == 1)
            boots = [np.concatenate([rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]) for _ in range(B)]
            a_base = roc_auc_score(vy, base)
            for spec in DOSES:
                if spec not in agg:
                    continue
                deg = agg[spec]
                arms = {"reals": np.where(vy == 0, deg, base), "fakes": np.where(vy == 1, deg, base), "both": deg}
                for arm, sc in arms.items():
                    d = 100 * (roc_auc_score(vy, sc) - a_base)
                    bd = [100 * (roc_auc_score(vy[ii], sc[ii]) - roc_auc_score(vy[ii], base[ii])) for ii in boots]
                    lo, hi = np.percentile(bd, [2.5, 97.5])
                    rows.append(dict(detector=name, set=s, dose=spec, kind=spec.split(":")[0], level=float(spec.split(":")[1]), arm=arm,
                                     base=a_base, d=d, lo=lo, hi=hi))
        print(name, "done", flush=True)
    R = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    R.to_csv(f"{OUT}/e3_dose.csv", index=False)
    write_md(R)


def write_md(R):
    M = R.groupby(["detector", "kind", "level", "arm"], sort=False).d.mean().unstack("arm").reset_index()
    L = ["# Phase 4 / E3: dose-response and symmetric control of the one-class injection (scripts/95_dose_response.py)\n",
         "Video AUROC change against base (points), mean over the four clean sets; per-set values with paired-bootstrap 95% CIs in "
         "e3_dose.csv. reals = only reals degraded, fakes = only fakes degraded, both = every crop degraded.\n"]
    for kind, levels in (("jpeg", [95, 85, 75, 60, 40]), ("down", [0.75, 0.5, 0.33])):
        L += [f"## {'JPEG quality' if kind == 'jpeg' else 'downscale factor'}\n",
              "| detector | " + " | ".join(f"{l} reals / fakes / both" for l in levels) + " | monotone (Spearman, fakes arm) |",
              "|---|" + "---|" * (len(levels) + 1)]
        for det, g in M[M.kind == kind].groupby("detector", sort=False):
            g = g.set_index("level")
            cells = [f"{g.loc[l, 'reals']:+.1f} / {g.loc[l, 'fakes']:+.1f} / {g.loc[l, 'both']:+.1f}" if l in g.index else "-" for l in levels]
            sev = [-l if kind == "jpeg" else -l for l in levels]   # larger = stronger degradation
            fk = [g.loc[l, "fakes"] if l in g.index else np.nan for l in levels]
            rho = pd.Series(sev).corr(pd.Series(fk), method="spearman")
            L.append(f"| {det} | " + " | ".join(cells) + f" | {rho:+.2f} |")
        L.append("")
    # summary at the strongest dose of each kind
    L += ["## Asymmetry vs symmetric control at the strongest dose (JPEG 40, factor 0.33)\n",
          "shortcut response = (fakes - reals) / 2; symmetric = both. A shortcut on quality shows a large response with |both| small.\n",
          "| detector | JPEG 40: response / both | 0.33: response / both |", "|---|---|---|"]
    for det, g in M.groupby("detector", sort=False):
        c = []
        for kind, l in (("jpeg", 40.0), ("down", 0.33)):
            r = g[(g.kind == kind) & (g.level == l)]
            c.append(f"{((r.fakes - r.reals) / 2).iloc[0]:+.1f} / {r.both.iloc[0]:+.1f}" if len(r) else "-")
        L.append(f"| {det} | {c[0]} | {c[1]} |")
    open(f"{OUT}/e3_dose.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["pool", "own", "univfd", "compare"])
    a = ap.parse_args()
    spec = os.environ.get("SANECLIP_EVAL_DEGRADE", "")
    if a.step == "pool":
        pool()
    elif a.step == "compare":
        compare()
    else:
        (ve.own if a.step == "own" else ve.univfd)(f"{E3}/{tag(spec)}", MAN)
