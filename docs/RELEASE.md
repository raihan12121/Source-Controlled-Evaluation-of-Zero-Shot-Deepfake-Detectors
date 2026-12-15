# Release plan and reporting template (WP6)

## What will be released
| item | location | notes |
|---|---|---|
| Source-control tool | `tools/source_control.py` | `probe` (per-feature-group source-only AUROC) and `match` (resolution + compression matched copy). Depends on `scripts/47_leak_probes.py`. |
| Leak probes for all 57 evaluated set variants | `outputs/E1_source_only/leak_probes.csv`, `source_only.csv` | |
| Matched-set builder for DF40 | `scripts/46_make_matched.py` | needs the original DF40 files (not redistributed) |
| Evaluation manifests | `data/manifests/*.csv` | paths and labels only; no images are redistributed |
| Checkpoints | `outputs/E0/*/best.pt`, `outputs/E3_pilot/*/seed*/best.pt` | trainable parameters only (about 1 MB each); need the public OpenAI CLIP weights |
| All per-set results | `outputs/E0/*/eval/*.json`, `preds_*.csv` | video AUROC, CIs, operating points |
| Analysis scripts | `scripts/43_audit_table.py`, `48_counterfactual.py`, `49_leak_dependence.py`, `44_confusion_matrices.py` | regenerate every table in the paper |
| Full step log | `docs/MASTER_PIPELINE.md` | includes corrections of earlier single-seed claims |

Before release: check the licence of every dataset (FF++, Celeb-DF, DFDC, DFDCP, DFD, WildDeepfake, DF40, FFHQ); do not redistribute faces; remove absolute local paths from manifests; add a LICENSE for the code.

## Reporting template for a cross-dataset result
For every test set report:
1. Detector AUROC (video level) with a bootstrap CI over videos.
2. The set's source-only AUROC per feature group (`tools/source_control.py probe`) and its verdict (clean < 0.6, borderline 0.6-0.7, leaky >= 0.7).
3. AUROC on the matched copy (`tools/source_control.py match`), and the change.
4. Number of seeds for trained models, and the threshold used for any TPR/FPR (fixed on source validation, never on the target).
Summaries over many sets should be given separately for clean and leaky sets.
