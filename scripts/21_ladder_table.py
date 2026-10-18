"""E3 ladder table generated from saved result files: rows = variants, columns = key sets (video AUROC), plus deltas vs A1.

  python scripts/21_ladder_table.py [--root outputs/E3_pilot] [--seed 0]
Writes outputs/tables/E3_<root name>_seed<seed>.md
"""
import argparse
import json
import os

KEY = ["ffpp_test", "ffpp_faceshifter", "celebdf", "dfdcp", "dfdc", "wild", "aligned_224", "aligned_512"]
NAMES = {"A0": "A0 unpaired base", "A1": "A1 + pairing", "A2": "A2 + reconstruction negatives", "A3": "A3 + identity erasure (global)",
         "A4": "A4 + compression/resolution erasure", "A5": "A5 + class-conditional (full method)"}

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="outputs/E3_pilot")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
res = {}
for v in NAMES:
    d = f"{a.root}/{v}/seed{a.seed}/eval"
    if os.path.isdir(d) and all(os.path.exists(f"{d}/{s}.json") for s in KEY):
        res[v] = {s: json.load(open(f"{d}/{s}.json")) for s in KEY}
lines = ["| Variant | " + " | ".join(KEY) + " |", "|---|" + "---|" * len(KEY)]
for v, r in res.items():
    lines.append(f"| {NAMES[v]} | " + " | ".join(f"{r[s]['video_auroc']:.3f}" for s in KEY) + " |")
if "A1" in res:
    lines += ["", "Difference to A1 (percentage points):", "", "| Variant | " + " | ".join(KEY) + " |", "|---|" + "---|" * len(KEY)]
    for v, r in res.items():
        if v != "A1":
            lines.append(f"| {NAMES[v]} | " + " | ".join(f"{100 * (r[s]['video_auroc'] - res['A1'][s]['video_auroc']):+.1f}" for s in KEY) + " |")
md = "\n".join(lines)
os.makedirs("outputs/tables", exist_ok=True)
open(f"outputs/tables/E3_{os.path.basename(a.root)}_seed{a.seed}.md", "w").write(md + "\n")
print(md)
