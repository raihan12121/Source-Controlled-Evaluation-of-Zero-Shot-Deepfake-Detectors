"""Phase 1.1: summarise the provenance columns of src/saneclip/provenance.py for the 30 test sets.
Output: outputs/tables/phase1/provenance_units.csv (per set and class: crops, eval units, boot units, CV groups, share with known source)."""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from saneclip.provenance import load
DF40 = "CollabDiff DiT MidJourney StyleGANXL deepfacelab heygen pixart sadtalker sd2.1 simswap styleclip whichfaceisreal SiT StyleGAN3 e4e blendface facedancer fsgan inswap uniface fomm lia tpsm wav2lip".split()
SETS = ["celebdf", "dfdcp", "dfdc", "dfd", "wild", "deepspeak"] + [f"df40_{m}" for m in DF40]
os.makedirs("outputs/tables/phase1", exist_ok=True)
rows = []
for s in SETS:
    d = load(s)
    for y, g in d.groupby("label"):
        rows.append(dict(set=s, label=y, crops=len(g), eval_units=g.eval_unit.nunique(), boot_units=g.boot_unit.nunique(),
                         cv_groups=g.cv_group.nunique(), known=round(g.provenance_known.mean(), 3)))
    shared = len(set(d[d.label == 0].cv_group) & set(d[d.label == 1].cv_group))
    rows[-1]["groups_shared_by_both_classes"] = shared
    rows[-1]["cv_groups_total"] = d.cv_group.nunique()
R = pd.DataFrame(rows); R.to_csv("outputs/tables/phase1/provenance_units.csv", index=False); print(R.to_string(index=False))
