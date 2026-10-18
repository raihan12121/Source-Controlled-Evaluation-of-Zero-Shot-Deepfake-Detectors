"""T8: baseline comparison table, generated ONLY from saved result files (no hand-typed numbers except the published
reference values that are printed in their own, clearly labelled rows).

Reads outputs/E0/<model>/eval/<set>.json (and outputs/E0/univfd_L14/<variant>/eval) and writes
  outputs/tables/T8_baselines.csv   one row per (model, set): video AUROC, 95% CI, frame AUROC, EER, source-only AUROC
  outputs/tables/T8_baselines.md    wide table: rows = models, columns = key sets (video AUROC with CI)

  python scripts/20_make_t8.py
"""
import json
import os

import pandas as pd

MODELS = {  # label -> eval directory
    "Ours E0 ViT-L/14, paired": "outputs/E0/L14_paired_seed0/eval",
    "Ours E0 ViT-L/14, unpaired": "outputs/E0/L14_unpaired_seed0/eval",
    "Effort (official FF++ ckpt)": "outputs/E0/effort_ffpp/eval",
    "Forensics Adapter (official FF++ ckpt)": "outputs/E0/forada_ffpp/eval",
    "UnivFD-style, frozen CLIP + linear": "outputs/E0/univfd_L14/linear/eval",
    "UnivFD-style, frozen CLIP + kNN": "outputs/E0/univfd_L14/knn/eval",
    "SBI (official FFc23 weights)": "outputs/E0/sbi_ffc23/eval",
    "Xception (DeepfakeBench FF++ ckpt)": "outputs/E0/xception_ffpp/eval",
}
KEY = ["ffpp_test", "ffpp_faceshifter", "celebdf", "dfdcp", "dfdc", "wild", "aligned_224", "aligned_512"]
# published reference values (video-level AUROC, FF++-trained, authors' own preprocessing and protocol)
PUBLISHED = {
    "GenD, CLIP ViT-L/14 (published)": {"celebdf": 0.960, "dfdc": 0.871},
    "Effort (published)": {"celebdf": 0.956, "dfdc": 0.843},
    "Forensics Adapter (published)": {"celebdf": 0.957, "dfdc": 0.872},
}


def main():
    rows = []
    for label, d in MODELS.items():
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".json"):
                r = json.load(open(f"{d}/{f}"))
                rows.append(dict(model=label, set=r["set"], video_auroc=r["video_auroc"], ci_lo=r["video_auroc_lo"],
                                 ci_hi=r["video_auroc_hi"], frame_auroc=r["frame_auroc"], eer=r["video_eer"],
                                 n_real_videos=r["n_real_videos"], n_fake_videos=r["n_fake_videos"],
                                 source_only_pixel=r.get("source_only_pixel")))
    df = pd.DataFrame(rows)
    os.makedirs("outputs/tables", exist_ok=True)
    df.to_csv("outputs/tables/T8_baselines.csv", index=False)

    def cell(r):
        return f"{r.video_auroc:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]"

    lines = ["| Model | " + " | ".join(KEY) + " |", "|---|" + "---|" * len(KEY)]
    for m in df.model.unique():
        sub = df[df.model == m].set_index("set")
        lines.append(f"| {m} | " + " | ".join(cell(sub.loc[k]) if k in sub.index else "n/a" for k in KEY) + " |")
    for m, vals in PUBLISHED.items():
        lines.append(f"| *{m}* | " + " | ".join(f"{vals[k]:.3f}" if k in vals else "n/a" for k in KEY) + " |")
    src = df.drop_duplicates("set").set_index("set").source_only_pixel
    lines.append("| *source-only AUROC (pixel statistics, E1)* | " + " | ".join(f"{src[k]:.3f}" if k in src.index else "n/a" for k in KEY) + " |")
    md = "\n".join(lines)
    open("outputs/tables/T8_baselines.md", "w").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
