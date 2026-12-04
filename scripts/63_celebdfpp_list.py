"""Build the video list for Celeb-DF++ (Datasets/Celeb-DF-v3): official TEST videos only.
Fakes: --per_method videos per generator (seeded). Reals: all official test reals (identical to Celeb-DF v2 reals).
Output: data/lists/celebdfpp.csv (format of scripts/02_extract_faces.py).  Then:
  python scripts/02_extract_faces.py --list data/lists/celebdfpp.csv --out data/processed/celebdfpp --frames 8
"""
import argparse, os
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--per_method", type=int, default=40); a = ap.parse_args()
R = "Datasets/Celeb-DF-v3"; rng = np.random.default_rng(0); rows = []
for ln in open(f"{R}/List_of_testing_videos.txt"):
    lab, rel = ln.strip().split(maxsplit=1); rel = rel.replace("\\", "/")
    rows.append((int(lab), rel))
fk, rl = {}, []
for lab, rel in rows:
    p = rel.split("/")
    if p[0] == "Celeb-synthesis":
        fk.setdefault((p[1], p[2]), []).append(rel)
    else:
        rl.append(rel)
out = []
def add(rel, label, method, cat):
    vid = "celebdfpp_" + rel.replace("/", "_").replace(".mp4", "")
    out.append(dict(dataset="celebdfpp", path=f"{R}/{rel}", kind="video", video_id=vid, source_video_id=vid, label=label, method=method,
                    category=cat, split="test", compression="unknown"))
for (cat, m), v in sorted(fk.items()):
    if m == "Celeb-DF-v2":
        continue                                  # original Celeb-DF fakes are already the 'celebdf' set
    for rel in rng.permutation(v)[: a.per_method]:
        add(rel, 1, m, cat)
for rel in rl:
    add(rel, 0, "real", "real")
df = pd.DataFrame(out); os.makedirs("data/lists", exist_ok=True); df.to_csv("data/lists/celebdfpp.csv", index=False)
print(df.groupby(["label", "category"]).size(), df.method.nunique(), "methods;", len(df), "videos")
