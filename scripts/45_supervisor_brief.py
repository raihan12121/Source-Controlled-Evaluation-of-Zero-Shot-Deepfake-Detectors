"""Build paper/supervisor_brief.pdf: one-page summary, the key tables, the confusion-matrix grids, open weaknesses, questions.
All numbers are pulled from files (draft tables, T8, T_audit, source_only.csv); only the framing text is written here.
  python scripts/45_supervisor_brief.py
"""
import base64
import csv
import os
import re
import subprocess

import markdown

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
P = lambda *a: os.path.join(R, *a)
draft = open(P("paper", "draft.md"), encoding="utf-8").read()


def tables_in(text):
    """Markdown tables (list of strings) found in text, in order."""
    out, cur = [], []
    for line in text.split("\n"):
        if line.startswith("|"):
            cur.append(line)
        elif cur:
            out.append("\n".join(cur)); cur = []
    if cur:
        out.append("\n".join(cur))
    return out


sec6 = draft[draft.index("## 6. Controlled tests"):draft.index("## 7. Supporting analyses")]
t6 = tables_in(sec6)                     # [controls table, three-seed A1 vs A2 table]
audit = open(P("outputs", "tables", "T_audit.md"), encoding="utf-8").read()
audit_tabs = tables_in(audit)            # [per-set, rank agreement, rank at 0.7 cut]
t8 = open(P("outputs", "tables", "T8_baselines.md"), encoding="utf-8").read().strip()

rows = list(csv.DictReader(open(P("outputs", "E1_source_only", "source_only.csv"))))
keep = [r for r in rows if not r["set"].startswith("df40m_")]
so = "| set | real / fake frames | metadata-only AUROC | pixel-statistics AUROC | verdict |\n|---|---|---|---|---|\n" + "\n".join(
    f"| {r['set']} | {r['n_real']} / {r['n_fake']} | {float(r['auroc_meta']):.2f} | {float(r['auroc_pixel']):.2f} | {r['flag']} |" for r in keep)


def img(path, width):
    b = base64.b64encode(open(path, "rb").read()).decode()
    return f'<img src="data:image/png;base64,{b}" style="width:{width};display:block;margin:6pt auto;">'


summary = """
# Supervisor brief: source-controlled evaluation of zero-shot deepfake detectors
*Draft v0.1, prepared 2026-10-18. Everything here comes from files in the project; the full paper draft is `paper/draft.pdf`.*

## One-page summary
**Question.** Cross-dataset deepfake results are quoted as one AUROC per benchmark. Do those numbers measure forgery detection, or partly the data source? And do two common training ideas (nuisance erasure, reconstruction negatives) really help?

**What we did.** A from-scratch pipeline (FF++ c23 training only, 21 evaluation sets). Baseline = the published GenD recipe (CLIP with only LayerNorm tuned; ViT-B/16 and ViT-L/14, 90 epochs, 3 seeds for ViT-L). Five external detectors run on our crops. A source-only classifier (never sees the face) run on every evaluation set. Controlled ablations (random-concept and shuffled-identity erasure, erasure without reconstruction negatives).

**Findings.**
1. A source-only classifier reaches AUROC 0.82 to 0.995 on 11 of 12 DF40 subsets and on WildDeepfake; Celeb-DF, DFDCP, DFD and DeepFaceLab are clean (0.44 to 0.57). Table 1.
2. Detector ranking between source-clean and source-leaky sets is only moderately stable (Spearman 0.55, 95% interval 0.28 to 0.77 over 9 detectors). Table 2. Caveat: the two groups also differ in generator family.
3. Nuisance erasure is not what produces its apparent gain: random-concept and shuffled-identity erasure match it, and removing the reconstruction negatives removes the gain. Table 3.
4. Reconstruction negatives (3 seeds, ViT-L/14): +4.6 / +9.3 on the reconstruction benchmark (224 / 512 px), +20.0 CollabDiff, +18.1 WhichFaceIsReal, +8.9 StyleCLIP; no net change on source-clean sets; consistent losses on FaceShifter (-3.0), WildDeepfake (-2.0), HeyGen (-2.5), SadTalker (-7.4). The sets that gain are source-leaky. Table 4.
5. More training (90 vs 12 epochs) raises FF++ accuracy, not cross-dataset accuracy. Temporal heads do not beat mean-probability averaging. OpenAI CLIP is far better than DINOv2 or LAION CLIP under the same recipe.

**What we are NOT claiming.** A new state of the art. Our ViT-L/14 baseline reproduces GenD (Celeb-DF .940 vs published .960; DFDC .882 vs .871).

## Honest weaknesses
- No accuracy advantage and no positive method; the contribution is evaluative.
- The audit is not causal: leakage and generator family are mixed in the leaky group; we have not re-encoded the leaky sets identically to show the leak disappears.
- Novelty overlap: reconstruction negatives are the Aligned Datasets idea (ICLR 2025) applied to faces; GenD already reports that same-source pairing avoids shortcuts; bias audits exist for image and audio-visual datasets. The novelty search was limited.
- The "aligned" benchmark is built by us with the same VAE family as the training negatives.
- External detectors run on our crops, one seed; five references are cited from memory (see `paper/references.md`).
- Training health is good: FF++ validation AUROC .985 to .989 in every seed, seed spread at most 0.004 on the clean test sets.

## Questions for the supervisor
1. Is an audit-plus-controls paper acceptable (Q2 journal or workshop)? Or should we aim for a method paper, which needs new ideas?
2. Is it worth about a week to make the audit causal (re-encode the leaky sets with an identical pipeline) and to add more detectors and a released protocol, to aim higher?
3. Target venue and deadline?
4. Related audits we may have missed?
"""

body = summary
body += "\n\n## Table 1. Source-only control per evaluation set (E1)\nAUROC of a gradient-boosted classifier that sees only metadata, or only low-level pixel statistics, never the face. Near 0.5 = the set cannot be solved without the face. The two aligned sets are fingerprint tests by construction.\n\n" + so
body += "\n\n## Table 2. Detector ranking on source-clean vs source-leaky sets (cut = source-only AUROC 0.7)\n\n" + audit_tabs[2] + "\n\nRank agreement (Spearman over the nine detectors, bootstrap over sets):\n\n" + audit_tabs[1]
body += "\n\n## Table 3. Controlled ablation of nuisance erasure (ViT-B/16, 12 epochs, 3 seeds, mean ± std, video AUROC)\n\n" + t6[0]
body += "\n\n## Table 4. Reconstruction negatives, ViT-L/14, 90 epochs, 3 seeds each (A2 minus A1 in AUROC points)\n\n" + t6[1]
body += "\n\n## Table 5. Baselines on the key sets (video AUROC with 95% CI over videos)\n\n" + t8
html_body = markdown.markdown(body, extensions=["tables", "sane_lists"])
html_body += "<h2>Figure 1. Confusion matrices (video level, threshold fixed on FF++ validation at 5% FPR; rows = true class)</h2>"
html_body += "<p>ViT-L/14 without reconstruction negatives (A1), seed 0:</p>" + img(P("outputs", "figures", "confusion", "L14_A1_seed0", "_grid.png"), "100%")
html_body += "<p>ViT-L/14 with reconstruction negatives (A2), seed 0:</p>" + img(P("outputs", "figures", "confusion", "L14_A2_seed0", "_grid.png"), "100%")
html_body += "<p>All 154 images and the counts: <code>outputs/figures/confusion/</code>, <code>_summary.csv</code>.</p>"

css = """@page { size: A4; margin: 15mm 14mm; }
body { font-family: Georgia, serif; font-size: 10pt; line-height: 1.38; color: #111; }
h1 { font-size: 17pt; margin: 0 0 4pt; } h2 { font-size: 12.5pt; margin: 14pt 0 4pt; border-bottom: 1px solid #bbb; page-break-after: avoid; }
p { margin: 4pt 0; } table { border-collapse: collapse; margin: 6pt 0; font-size: 7.6pt; width: 100%; page-break-inside: avoid; }
th, td { border: 1px solid #999; padding: 1.5pt 3pt; text-align: left; } th { background: #eee; }
code { font-family: Consolas, monospace; font-size: 8.5pt; background: #f2f2f2; } ul, ol { margin: 3pt 0 3pt 16pt; padding: 0; }"""
html_path, pdf_path = P("paper", "supervisor_brief.html"), P("paper", "supervisor_brief.pdf")
open(html_path, "w", encoding="utf-8").write(f"<!doctype html><html><head><meta charset='utf-8'><title>Supervisor brief</title><style>{css}</style></head><body>{html_body}</body></html>")
chrome = next(p for p in (r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe") if os.path.exists(p))
subprocess.run([chrome, "--headless=new", "--disable-gpu", f"--user-data-dir={os.path.join(os.environ.get('TEMP', '.'), 'pdf_profile')}", "--no-pdf-header-footer",
                f"--print-to-pdf={os.path.abspath(pdf_path)}", "file:///" + os.path.abspath(html_path).replace("\\", "/")], check=True, timeout=180, capture_output=True)
print("wrote", os.path.abspath(pdf_path), os.path.getsize(pdf_path) // 1024, "KB")
