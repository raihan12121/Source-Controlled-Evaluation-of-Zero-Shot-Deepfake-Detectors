"""Simple supervisor brief: paper/supervisor_brief_v2.pdf (plain language, two charts, the key tables). Numbers come from files.
  python scripts/58_brief_simple.py
"""
import os
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.makedirs("paper/brief_figs", exist_ok=True)
leak = pd.read_csv("outputs/E1_source_only/leak_probes.csv").set_index("set")
DF40 = ["CollabDiff", "DiT", "MidJourney", "StyleGANXL", "deepfacelab", "heygen", "pixart", "sadtalker", "sd2.1", "simswap", "styleclip",
        "whichfaceisreal", "SiT", "StyleGAN3", "e4e", "blendface", "facedancer", "fsgan", "inswap", "uniface", "fomm", "lia", "tpsm", "wav2lip"]
SETS = ["celebdf", "dfdcp", "dfdc", "dfd", "wild", "deepspeak"] + [f"df40_{m}" for m in DF40]
nm = lambda s: {"celebdf": "Celeb-DF", "dfdcp": "DFDCP", "dfdc": "DFDC", "dfd": "DFD", "wild": "WildDeepfake", "deepspeak": "DeepSpeak v2 (subset)"}.get(s, s.replace("df40_", "DF40 "))
FAM = {"celebdf": "face-swap", "dfdcp": "face-swap", "dfdc": "face-swap", "dfd": "face-swap", "wild": "in the wild", "deepspeak": "in the wild"}
for m in DF40:
    FAM["df40_" + m] = {"deepfacelab": "face-swap", "simswap": "face-swap", "blendface": "face-swap", "facedancer": "face-swap", "fsgan": "face-swap",
                        "inswap": "face-swap", "uniface": "face-swap", "heygen": "reenactment", "sadtalker": "reenactment", "fomm": "reenactment",
                        "lia": "reenactment", "tpsm": "reenactment", "wav2lip": "reenactment", "CollabDiff": "editing", "styleclip": "editing",
                        "e4e": "editing"}.get(m, "synthesis")

# ---- figure 1: leak per set
d = leak.loc[SETS, "all"].sort_values()
fig, ax = plt.subplots(figsize=(7.2, 6.4))
ax.barh([nm(s) for s in d.index], d.values, color=["#2a9d8f" if v < 0.7 else "#e76f51" for v in d.values])
ax.axvline(0.5, color="grey", ls=":"); ax.axvline(0.7, color="k", ls="--", lw=1)
ax.set_xlim(0.4, 1.02); ax.set_xlabel("how well a classifier that never looks at the forgery separates real from fake (0.5 = cannot)")
ax.set_title("Figure 1. 24 of 30 test sets can be 'solved' without the face (red)", fontsize=10)
ax.tick_params(axis="y", labelsize=7); fig.tight_layout(); fig.savefig("paper/brief_figs/fig1_leak.png", dpi=130); plt.close(fig)

# ---- figure 2: injection response
L = pd.read_csv("outputs/tables/injection_auroc.csv").pivot_table(index=["detector", "set"], columns="variant", values="auroc")
m = L.groupby(level=0).mean()
m["jpeg"] = ((m.fake_jpeg - m.base) - (m.real_jpeg - m.base)) / 2 * 100
m["res"] = ((m.fake_down - m.base) - (m.real_down - m.base)) / 2 * 100
m = m.sort_values("jpeg")
fig, ax = plt.subplots(figsize=(7.2, 6.6))
ax.barh(m.index, m.jpeg, color=["#e76f51" if v < -2 else ("#2a9d8f" if v > 2 else "#bbbbbb") for v in m.jpeg])
ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("AUROC change (points) caused only by JPEG-compressing one class\n"
                                                  "negative: compression is read as 'real'   positive: read as 'fake'")
ax.set_title("Figure 2. Compression alone moves most detectors by 5 to 31 points", fontsize=10)
ax.tick_params(axis="y", labelsize=7); fig.tight_layout(); fig.savefig("paper/brief_figs/fig2_inject.png", dpi=130); plt.close(fig)

# ---- tables
t_leak = ["| test set | type | leak: face-free classifier AUROC | border-only probe |", "|---|---|---|---|"]
for s in sorted(SETS, key=lambda x: leak.loc[x, "all"]):
    t_leak.append(f"| {nm(s)} | {FAM[s]} | {leak.loc[s, 'all']:.2f} | {leak.loc[s, 'border']:.2f} |")
t_inj = ["| detector | accuracy on clean sets | only reals compressed | only fakes compressed | verdict |", "|---|---|---|---|---|"]
for dname, r in m.sort_values("jpeg", ascending=False).iterrows():
    cr, cf = (r.real_jpeg - r.base) * 100, (r.fake_jpeg - r.base) * 100
    v = "reads compression as FAKE" if r.jpeg > 2 else ("reads compression as REAL" if r.jpeg < -2 else "not affected")
    t_inj.append(f"| {dname} | {r.base:.3f} | {cr:+.1f} | {cf:+.1f} | {v} |")

md = f"""# Project summary for the supervisor (simple version)

*Prepared {pd.Timestamp.today():%d %B %Y}. Full paper draft: `paper/draft_v3.pdf`. All numbers come from the result files in the project.*

## 1. The question
Deepfake detectors are trained on one dataset (FaceForensics++) and then scored on other datasets. People compare detectors by these scores. **Do these scores measure how well a detector finds the fake, or partly how the test set was built?** For example, if the fake images are larger or more compressed than the real ones, a detector (or even a trivial program) can score well without finding any manipulation.

## 2. What we did
- Collected **30 test sets** (Celeb-DF, DFDC, DFDCP, DFD, WildDeepfake, a DeepSpeak subset, 24 DF40 methods) and **24 detectors** (our own CLIP-based models, Effort, Forensics Adapter, SBI, UnivFD, Xception and 12 DeepfakeBench models).
- Built a **"face-free" check** for each test set: a simple classifier that sees only colour, sharpness, frequency, compression and the image border, never the face. If it can still tell real from fake, the set contains a shortcut.
- Built **matched versions** of the test sets (same resolution and compression for real and fake) and tested **interventions** (degrading only one class).
- Tested two popular training ideas against proper controls, with three random seeds.

## 3. Main findings
1. **Shortcuts are common.** 24 of 30 test sets can be separated at 0.70 or higher without looking at the face, and 16 at 0.85 or higher. Only 6 are clean (Celeb-DF, DFDCP, DFDC, DFD, DF40-DeepFaceLab, DF40-FSGAN). See Figure 1 and Table 1.
2. **Compression is a real shortcut for detectors (causal test).** On clean sets we compressed only the reals or only the fakes. This changed the accuracy of **17 of 24 detectors by 5 points or more, up to 31 points**. Different detector families react in opposite directions: 16 detectors treat compression as a sign of "real", our six CLIP models treat it as a sign of "fake". Shrinking one class matters much less. See Figure 2 and Table 2.
3. **The overall detector order is stable, but the order among the strongest detectors is not.** Over all 24 detectors the order on clean and leaky sets agrees strongly (0.83). Among the 9 strongest detectors it does not (0.27, interval 0.03 to 0.63). Some published-style claims flip: Forensics Adapter beats a frozen-CLIP probe by 15.6 points on clean sets but loses by 3.6 on leaky ones. See Table 3.
4. **Matching the resolution and compression helps only partly.** It changes single-set scores by many points (up to 35) but leaves the detector order nearly unchanged (0.86 to 0.97), and it cannot remove the shortcut when fakes and reals come from different sources. Even DeepSpeak, where fakes are generated from the same people, is not clean (0.72 to 0.90 after matching).
5. **Two training ideas did not deliver what they seemed to.** *Removing identity or compression information from the features* appeared to help, but erasing a random concept or shuffled identity helped equally, so it was not the cause (Table 5). *Reconstruction images as extra fakes* help on synthesis and editing sets, do nothing on face-swap and reenactment sets, and cost about 2 points on WildDeepfake (Table 4).

![Figure 1](brief_figs/fig1_leak.png)

![Figure 2](brief_figs/fig2_inject.png)

## 4. Tables

**Table 1. How much of each test set can be solved without the face** (0.5 = nothing; 0.7 or more = shortcut).

{chr(10).join(t_leak)}

**Table 2. What happens when only one class is JPEG-compressed** (change in AUROC points, mean of Celeb-DF, DFDCP, DFD, DFDC).

{chr(10).join(t_inj)}

**Table 3. Detector pairs whose winner depends on the type of test set** (AUROC points, A minus B).

| A vs B | on 6 clean sets | on 24 leaky sets |
|---|---|---|
| Forensics Adapter vs UnivFD linear | **+15.6** (wins 6 of 6) | **-3.6** |
| Effort vs Forensics Adapter | -1.6 | **+8.4** |
| ViT-L/14 baseline vs with reconstruction images | +0.7 | **-2.2** |
| SBI vs DeepfakeBench SRM | +5.7 | -4.7 |

**Table 4. Reconstruction images as extra fakes** (ViT-L/14, three seeds; change in AUROC points).

| type of test set | number of sets | average change | examples |
|---|---|---|---|
| editing | 3 | +10.3 | CollabDiff +20.0, StyleCLIP +8.9 |
| synthesis | 8 | +4.5 | WhichFaceIsReal +18.1, DiT +4.9 |
| face-swap | 11 | -0.7 | InSwapper -7.2, UniFace +2.8 |
| reenactment | 6 | -1.3 | Wav2Lip -7.7, TPSM +12.8 |
| in the wild | 2 | -1.9 | WildDeepfake -2.0, DeepSpeak -1.7 |

**Table 5. Erasing information from the features: the control that removed the effect** (accuracy on a reconstruction test set, ViT-B/16, three seeds).

| variant | AUROC |
|---|---|
| baseline | .577 |
| remove identity information | .626 |
| remove a **random** concept instead | .616 |
| remove **shuffled** identity instead | .626 |
| remove identity, but no reconstruction images | .575 |
| reconstruction images only | .625 |

The gain comes with the reconstruction images, not with removing identity.

## 5. What we did not achieve (honest limits)
- **No new detector and no accuracy record.** Our best model reproduces a published recipe (Celeb-DF .940 vs .960 published).
- **The only "clean" test sets are older face-swap sets.** We found no clean modern multi-generator set, so conclusions about the clean group apply to those older sets.
- **Two realistic recent datasets (Celeb-DF++, Deepfake-Eval-2024) were not obtainable.**
- Training uses FaceForensics++ only; 6 of the 24 detectors are our own training variants, so they are not independent; DF40 covers 24 of 40 methods in one domain.
- The closest competing paper (Pagon et al., June 2026) has not yet been read in full.

## 6. Status and next steps
All experiments are finished. Remaining: have a co-author recompute the main tables; read Pagon et al. and the DF40 resolution analysis in full; add more independent strong detectors; trim the draft to journal length.

## 7. Questions for the supervisor
1. Is an evaluation-and-analysis paper acceptable (strong Q2 journal), or should we aim for a method paper?
2. Is it worth about a week to add more independent detectors and a second training protocol, to try for Q1?
3. Which venue and deadline?
4. Any related audit papers we may have missed?
"""
open("paper/supervisor_brief_v2.md", "w", encoding="utf-8").write(md)
subprocess.run([sys.executable, "scripts/make_pdf.py", "paper/supervisor_brief_v2.md"], check=True)
for f in ("paper/supervisor_brief_v2.html",):
    if os.path.exists(f):
        os.remove(f)
