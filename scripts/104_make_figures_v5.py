"""Figures for draft v5: Fig. 1 (study pipeline) and Fig. 2 (architecture of our detectors).

Every detail drawn here was checked against the code and the saved run configs:
  src/saneclip/models.py   (CLIP visual encoder, freeze_all_but_layernorm, L2 norm, linear head x logit_scale)
  src/saneclip/engine.py   (BCE + alpha*alignment + beta*uniformity; Adam; grad clip 1.0)
  src/saneclip/losses.py   (alignment alpha=2, uniformity t=2 on the L2-normalised features)
  src/saneclip/data/dataset.py and scripts/04_make_recon.py (SD-1.5 VAE reconstructions; hf_swap cutoff 0.25)
  outputs/E0/*/config_resolved.yaml (use_eraser false, logit_scale 10, paired_frac 0.5, recon_frac 0.2 for A2)
  outputs/E0/*/train_log.json (trainable params 103,169 for ViT-L/14 and 40,449 for ViT-B/16, head included)
Writes paper/figures/fig{1,2}_*.svg, and .pdf (via headless Chrome) for the LaTeX version.
"""
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

FONT = "Arial, Helvetica, sans-serif"
C = {"data": "#e8eef7", "probe": "#fdf0dc", "det": "#e6f2e6", "ana": "#f1e8f5", "frozen": "#e4e4e4",
     "train": "#ffd9a8", "loss": "#fde2e2", "edge": "#3a3a3a"}


class SVG:
    def __init__(self, w, h):
        self.w, self.h, self.items = w, h, []

    def box(self, x, y, w, h, title, lines=(), fill="#fff", size=13, dash=False, bold_title=True, align="middle"):
        d = ' stroke-dasharray="5,3"' if dash else ""
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" '
                          f'stroke="{C["edge"]}" stroke-width="1.2"{d}/>')
        rows = ([(title, True)] if title else []) + [(l, False) for l in lines]
        lh = size * 1.3
        y0 = y + h / 2 - (len(rows) - 1) * lh / 2 + size * 0.35
        tx = x + w / 2 if align == "middle" else x + 10
        for i, (t, b) in enumerate(rows):
            fw = "bold" if (b and bold_title) else "normal"
            fs = size if b else size - 1
            self.items.append(f'<text x="{tx}" y="{y0 + i * lh:.1f}" text-anchor="{"middle" if align == "middle" else "start"}" '
                              f'font-family="{FONT}" font-size="{fs}" font-weight="{fw}">{escape(t)}</text>')

    def text(self, x, y, t, size=12, anchor="middle", weight="normal", italic=False, color="#222"):
        st = ' font-style="italic"' if italic else ""
        self.items.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="{FONT}" font-size="{size}" '
                          f'font-weight="{weight}" fill="{color}"{st}>{escape(t)}</text>')

    def arrow(self, pts, dash=False):
        p = " ".join(f"{a},{b}" for a, b in pts)
        d = ' stroke-dasharray="5,3"' if dash else ""
        self.items.append(f'<polyline points="{p}" fill="none" stroke="{C["edge"]}" stroke-width="1.4"{d} '
                          f'marker-end="url(#ah)"/>')

    def line(self, pts):
        p = " ".join(f"{a},{b}" for a, b in pts)
        self.items.append(f'<polyline points="{p}" fill="none" stroke="{C["edge"]}" stroke-width="1.4"/>')

    def svg(self):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}">'
                '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{C["edge"]}"/></marker></defs>'
                f'<rect width="{self.w}" height="{self.h}" fill="#fff"/>')
        return head + "".join(self.items) + "</svg>"


def fig1():
    s = SVG(1000, 470)
    # inputs
    s.box(15, 150, 165, 110, "Test sets", ["30 sets (Celeb-DF, DFDC,", "DFDCP, DFD, WildDeepfake,", "DeepSpeak, 24 DF40)",
                                            "+ 21 Celeb-DF++ sets"], C["data"], size=13)
    s.box(215, 160, 150, 90, "Face crops", ["one face detector,", "aligned, 224 × 224", "(§3.1–3.2)"], C["data"])
    s.arrow([(180, 205), (213, 205)])
    # upper lane: separability
    s.box(410, 20, 175, 80, "Low-level statistics", ["46 per crop: colour, sharpness,", "spectrum, compression,",
                                                     "outer band (§4.1)"], C["probe"], size=13)
    s.box(410, 120, 175, 80, "Real-vs-real control", ["reals re-encoded like the", "set's fakes, probed against",
                                                     "their originals (§4.3)"], C["probe"], size=13)
    s.box(630, 50, 175, 110, "Separability probe", ["gradient boosting,", "identity-grouped CV", "→ per-set AUROC",
                                                   "real vs fake (§4.2)"], C["probe"], size=13)
    s.arrow([(365, 190), (388, 190), (388, 60), (408, 60)])
    s.arrow([(388, 160), (408, 160)])
    s.arrow([(585, 60), (607, 60), (607, 90), (628, 90)])
    s.arrow([(585, 160), (607, 160), (607, 125), (628, 125)])
    # lower lane: detectors
    s.box(410, 250, 175, 90, "24 detectors", ["6 ours + 18 external,", "all trained on FF++ only", "(§3.3–3.4, Fig. 2)"],
          C["det"], size=13)
    s.box(630, 255, 175, 80, "Video AUROC", ["per detector and set", "(mean frame probability,", "§3.5)"], C["det"], size=13)
    s.arrow([(365, 220), (388, 220), (388, 295), (408, 295)])
    s.arrow([(585, 295), (628, 295)])
    # merge into analyses
    s.line([(805, 105), (850, 105), (850, 200)])
    s.line([(805, 295), (850, 295), (850, 200)])
    s.arrow([(850, 200), (880, 200)])
    s.text(915, 192, "combine", size=12, italic=True)
    s.text(915, 208, "per set", size=12, italic=True)
    s.line([(950, 200), (985, 200), (985, 375), (500, 375)])
    for cx in (175, 500, 825):
        s.arrow([(cx, 375), (cx, 393)])
    s.line([(175, 375), (825, 375)])
    s.box(15, 395, 320, 70, "Detector sensitivity (§5)", ["one-class degradation with dose and symmetric arm;",
                                                           "context outside the face masked"], C["ana"], size=13)
    s.box(345, 395, 310, 70, "Separability-controlled re-evaluation (§6)", ["rank agreement, matched DF40 copies,",
                                                                           "propensity matching, continuous covariate"],
          C["ana"], size=13)
    s.box(665, 395, 320, 70, "Training-component controls (§7)", ["nuisance erasure; reconstruction negatives",
                                                                  "from two crossed autoencoder families"], C["ana"], size=13)
    return s


def fig2():
    s = SVG(1000, 430)
    # training batch
    s.text(115, 22, "Training batch (FF++ c23 train split)", size=13, weight="bold")
    s.box(15, 35, 200, 46, "real crop", ["224 × 224"], C["data"], size=12)
    s.box(15, 91, 200, 56, "fake crop", ["same source video as the real", "(half of each batch is such pairs)"],
          C["data"], size=12)
    s.box(15, 157, 200, 66, "A2: reconstruction", ["the fake of a pair replaced, p = 0.2,", "by an SD-1.5 VAE",
                                                  "reconstruction of a real crop"], C["data"], size=12, dash=True)
    s.box(15, 233, 200, 56, "A2f: frequency-matched", ["reconstruction with the real crop's", "frequencies > 0.25 Nyquist"],
          C["data"], size=12, dash=True)
    s.line([(215, 58), (235, 58), (235, 261), (215, 261)])
    s.line([(215, 119), (235, 119)])
    s.line([(215, 190), (235, 190)])
    s.arrow([(235, 150), (258, 150)])
    # augmentation
    s.box(260, 95, 120, 110, "Augmentation", ["JPEG q 40–100", "(p 0.5)", "resize ×0.4–1", "(p 0.3)", "blur (p 0.1)"],
          C["data"], size=12)
    s.arrow([(380, 150), (408, 150)])
    # encoder
    s.items.append(f'<rect x="410" y="35" width="230" height="262" rx="8" fill="{C["frozen"]}" stroke="{C["edge"]}" stroke-width="1.4"/>')
    s.text(525, 56, "CLIP ViT image encoder", size=14, weight="bold")
    s.text(525, 73, "ViT-L/14 or ViT-B/16, OpenAI weights", size=12)
    def row(y, left, right, lw, left_trained):
        # two cells in one row: [left] -> [right]; trained cells orange, frozen cells grey
        s.box(425, y, lw, 26, "", [left], C["train"] if left_trained else "#f4f4f4", size=12)
        s.box(425 + lw + 12, y, 200 - lw - 12, 26, "", [right], "#f4f4f4" if left_trained else C["train"], size=12)
        s.arrow([(425 + lw, y + 13), (425 + lw + 11, y + 13)])

    row(85, "patch embedding", "LayerNorm", 112, False)
    s.box(425, 119, 200, 98, "", [], "#f4f4f4")
    s.text(525, 136, "× 24 (L/14) or × 12 (B/16) blocks", size=11, italic=True)
    for y, mod in ((146, "attention"), (180, "MLP")):
        s.box(433, y, 74, 26, "", ["LayerNorm"], C["train"], size=12)
        s.box(519, y, 98, 26, "", [mod], "#f4f4f4", size=12)
        s.arrow([(507, y + 13), (518, y + 13)])
    row(225, "LayerNorm", "projection", 88, True)
    s.text(525, 272, "orange: trained (LayerNorm γ, β)", size=12, weight="bold", color="#a35400")
    s.text(525, 287, "grey: frozen", size=12, weight="bold", color="#555")
    s.arrow([(640, 150), (668, 150)])
    # head
    s.box(670, 115, 140, 70, "L2 normalise", ["z on the unit sphere", "(768-d L/14, 512-d B/16)"], "#fff", size=12)
    s.arrow([(810, 150), (838, 150)])
    s.box(840, 105, 145, 90, "Linear head", ["logit = 10 · (wᵀz + b)", "(fixed scale 10)", "→ sigmoid → p(fake)"],
          C["train"], size=12)
    # losses
    s.box(670, 245, 140, 66, "Alignment ×0.1", ["+ uniformity ×0.5", "on z (hypersphere", "regularisers)"],
          C["loss"], size=12)
    s.box(840, 245, 145, 66, "Binary", ["cross-entropy", "on the logit"], C["loss"], size=12)
    s.arrow([(740, 185), (740, 243)], dash=True)
    s.arrow([(912, 195), (912, 243)], dash=True)
    s.box(670, 335, 315, 50, "", ["L = BCE + 0.1 · L_align + 0.5 · L_unif", "Adam, lr 3·10⁻⁴ → 10⁻⁵, batch 2 × 64"],
          "#fff", size=13)
    s.line([(740, 311), (740, 323), (912, 323), (912, 311)])
    s.arrow([(826, 323), (826, 333)])
    # trainable counts & inference
    s.box(15, 320, 625, 90, "", [
        "Trainable parameters: 103,169 (ViT-L/14) or 40,449 (ViT-B/16), i.e. the LayerNorm affine parameters plus",
        "the linear head; every other weight keeps its OpenAI CLIP value. No eraser is used in these models",
        "(nuisance erasure is a separate experiment, §7.1). Test time: frame probabilities averaged per video.",
    ], "#fff", size=13, align="start")
    return s


def to_pdf(svg_path: Path, w: int, h: int):
    html = svg_path.with_suffix(".print.html")
    html.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>@page{{size:{w}px {h}px;margin:0}}"
                    f"html,body{{margin:0;padding:0}}svg{{display:block}}</style></head><body>"
                    f"{svg_path.read_text(encoding='utf8')}</body></html>", encoding="utf8")
    pdf = svg_path.with_suffix(".pdf")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True)
    html.unlink()
    return pdf


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, f in (("fig1_pipeline", fig1), ("fig2_architecture", fig2)):
        s = f()
        p = OUT / f"{name}.svg"
        p.write_text(s.svg(), encoding="utf8")
        pdf = to_pdf(p, s.w, s.h)
        print("written", p.relative_to(ROOT), pdf.relative_to(ROOT))


if __name__ == "__main__":
    main()
