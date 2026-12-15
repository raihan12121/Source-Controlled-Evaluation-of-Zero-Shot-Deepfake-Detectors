"""Convert paper/draft_v5.html into a two-column IEEE-style LaTeX source.

The text and numbers come unchanged from draft_v5.html (built by
scripts/102_make_draft_v5.py); this script only changes the layout.
Output: paper/latex/draft_v5.tex  (compile with pdflatex, e.g. on Overleaf).
"""
import re
from pathlib import Path
from bs4 import BeautifulSoup, NavigableString, Tag

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "paper" / "draft_v5.html"
OUT = ROOT / "paper" / "latex" / "draft_v5.tex"

UNI = {
    "±": r"$\pm$", "α": r"$\alpha$", "τ": r"$\tau$", "γ": r"$\gamma$", "β": r"$\beta$", "ß": r"{\ss}", "ö": r'{\"o}', "ü": r'{\"u}',
    "⁴": r"\textsuperscript{4}", "⁵": r"\textsuperscript{5}", "⁶": r"\textsuperscript{6}", "²": r"\textsuperscript{2}",
    "⁻": r"\textsuperscript{$-$}", "–": "--", "—": "---", "−": r"$-$", "°": r"\textdegree{}",
    "≤": r"$\leq$", "≥": r"$\geq$", "×": r"$\times$", "→": r"$\rightarrow$",
    "…": r"\ldots{}", "·": r"$\cdot$", "\u00a0": "~", "’": "'", "‘": "`", "“": "``", "”": "''",
}
SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
           "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
           "<": r"\textless{}", ">": r"\textgreater{}"}


def esc(s: str) -> str:
    out = []
    for ch in s:
        if ch in SPECIAL:
            out.append(SPECIAL[ch])
        elif ch in UNI:
            out.append(UNI[ch])
        elif ord(ch) > 127:
            raise ValueError(f"unmapped character {ch!r} (U+{ord(ch):04X})")
        else:
            out.append(ch)
    s = "".join(out)
    s = re.sub(r'"([^"]*)"', r"``\1''", s)
    return s


def code(s: str) -> str:
    # monospace, breakable after / _ . - so long paths and hashes wrap
    e = esc(s)
    e = re.sub(r"(/|\\_|\.|-|:)", r"\1\\allowbreak{}", e)
    if re.fullmatch(r"[0-9a-f]{40,}", s):  # long hex digests: break anywhere
        e = r"\allowbreak{}".join(e[i:i + 8] for i in range(0, len(e), 8))
    return r"\texttt{" + e + "}"


def inline(node) -> str:
    if isinstance(node, NavigableString):
        return esc(str(node))
    if not isinstance(node, Tag):
        return ""
    inner = "".join(inline(c) for c in node.children)
    n = node.name
    if n in ("strong", "b"):
        return r"\textbf{" + inner + "}"
    if n in ("em", "i"):
        return r"\emph{" + inner + "}"
    if n == "code":
        return code(node.get_text())
    if n == "br":
        return r"\\ "
    if n == "a":
        return inner
    return inner


def wrap_header(text: str, width: int = 14) -> str:
    """Split a long header into stacked lines (for non-paragraph columns)."""
    words, lines, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    if len(lines) == 1:
        return esc(text)
    return r"\begin{tabular}[b]{@{}l@{}}" + r"\\".join(esc(l) for l in lines) + r"\end{tabular}"


def table_tex(tbl: Tag, caption: str, notes: list, label: str, mode: str) -> str:
    rows = tbl.find_all("tr")
    cells = [[c for c in r.find_all(["td", "th"])] for r in rows]
    ncol = max(len(r) for r in cells)
    width = {"full": r"\textwidth", "col": r"\columnwidth", "page": r"\textwidth"}[mode]
    # paragraph (X) columns for long text, plain columns otherwise
    maxlen = [0] * ncol
    for r in cells[1:]:
        for j, c in enumerate(r):
            maxlen[j] = max(maxlen[j], len(c.get_text()))
    xcols = [j for j in range(ncol) if maxlen[j] > (28 if mode != "col" else 22)]
    spec = "".join(r">{\raggedright\arraybackslash}X" if j in xcols else "l" for j in range(ncol))
    has_head = rows[0].find("th") is not None
    lines = []
    for i, r in enumerate(cells):
        if i == 0 and has_head:
            hdr = [r"\textbf{" + (esc(c.get_text()) if j in xcols else wrap_header(c.get_text())) + "}"
                   for j, c in enumerate(r)]
            lines.append(" & ".join(hdr) + r" \\")
            lines.append(r"\midrule")
            continue
        lines.append(" & ".join(inline(c) for c in r) + r" \\")
    size = r"\scriptsize" if mode != "page" else r"\footnotesize"
    if ncol >= 12:
        size = r"\tiny"
    env_tab = "tabularx" if xcols else "tabular"
    open_tab = (rf"\begin{{tabularx}}{{{width}}}{{@{{}}{spec}@{{}}}}" if xcols
                else rf"\begin{{tabular}}{{@{{}}{spec}@{{}}}}")
    body = "\n".join([open_tab, r"\toprule", *lines, r"\bottomrule", rf"\end{{{env_tab}}}"])
    if not xcols:
        body = rf"\begin{{adjustbox}}{{max width={width}}}" + "\n" + body + "\n" + r"\end{adjustbox}"
    note_tex = "".join(rf"\par\smallskip{{\scriptsize {n}\par}}" for n in notes)
    cap = rf"\captext{{{caption}}}"
    if mode == "page":
        if xcols:
            # long-table form: may break across pages, header repeated (no overfull page)
            head = lines[:2] if has_head else []
            rows_ = lines[2:] if has_head else lines
            return "\n".join([r"\noindent" + cap, "{" + size, r"\setlength{\tabcolsep}{3pt}",
                              rf"\begin{{xltabular}}{{\textwidth}}{{@{{}}{spec}@{{}}}}", r"\toprule", *head, r"\endhead",
                              r"\bottomrule", r"\endfoot", *rows_, r"\end{xltabular}}", note_tex, r"\bigskip", ""])
        return "\n".join([r"\begin{center}", cap, size, r"\setlength{\tabcolsep}{3pt}", body, note_tex,
                          r"\end{center}", ""])
    env = "table*" if mode == "full" else "table"
    return "\n".join([rf"\begin{{{env}}}[!t]", r"\centering", cap, size, r"\setlength{\tabcolsep}{3pt}",
                      body, note_tex, rf"\end{{{env}}}", ""])


def strip_num(t: str) -> str:
    return re.sub(r"^\s*\d+(\.\d+)*\.?\s+", "", t).strip()


def main():
    soup = BeautifulSoup(SRC.read_text(encoding="utf8"), "html.parser")
    body = soup.body
    title = body.find("h1").get_text().strip()
    out, in_supp, tcount = [], False, 0

    def caption_parts(cap_tag):
        txt = inline(cap_tag)
        m = re.match(r"Table (S?\d+[a-z]?)\.\s*", txt)
        if not m:
            raise ValueError("caption without a table number: " + txt[:60])
        return m.group(1), r"\textbf{Table " + m.group(1) + r".} " + txt[m.end():]

    for el in body.find_all(recursive=False):
        n, cls = el.name, el.get("class") or []
        if n == "h1" or "authors" in cls:
            continue
        if n == "h2":
            t = el.get_text().strip()
            if t == "Abstract":
                out.append("% ABSTRACT")
                continue
            if t == "References":
                out.append(r"\section*{References}")
                continue
            if t == "Supplement":
                in_supp = True
                out.append(r"\clearpage" + "\n" + r"\onecolumn" + "\n" + r"\section*{Supplement}")
                continue
            if t.startswith("Data and code"):
                out.append(r"\section*{" + esc(t) + "}")
                continue
            out.append(r"\section{" + esc(strip_num(t)) + "}")
        elif n == "h3":
            out.append(r"\subsection{" + esc(strip_num(el.get_text())) + "}")
        elif n == "p" and "cap" in cls:
            # stray caption before a bare <table> (Table S4)
            pending_cap = el
            continue
        elif n == "p":
            txt = inline(el).strip()
            if out and out[-1] == "% ABSTRACT":
                out[-1] = r"\begin{abstract}" + "\n" + txt + "\n" + r"\end{abstract}"
            else:
                out.append(txt + "\n")
        elif n in ("ul", "ol"):
            if "refs" in cls:
                items = [r"\item " + inline(li).strip() for li in el.find_all("li", recursive=False)]
                out.append(r"{\footnotesize" + "\n" + r"\begin{enumerate}" + "\n" + r"\renewcommand{\labelenumi}{[\arabic{enumi}]}\setlength{\itemsep}{1pt}"
                           + "\n" + "\n".join(items) + "\n" + r"\end{enumerate}}")
                continue
            env = "enumerate" if n == "ol" else "itemize"
            items = [r"\item " + inline(li).strip() for li in el.find_all("li", recursive=False)]
            out.append(rf"\begin{{{env}}}" + "\n" + "\n".join(items) + "\n" + rf"\end{{{env}}}")
        elif n == "blockquote":
            out.append(r"\todobox{" + inline(el).strip() + "}")
        elif n == "div" and "fig" in cls:
            cap = inline(el.find("p", class_="figcap")).strip()
            name = el["data-file"]
            out.append("\n".join([r"\begin{figure*}[!t]", r"\centering",
                                  rf"\includegraphics[width=\textwidth]{{figures/{name}.pdf}}",
                                  r"\smallskip", rf"\captext{{{cap}}}", r"\end{figure*}", ""]))
        elif n == "div" and "tbl" in cls:
            num, cap = caption_parts(el.find("p", class_="cap"))
            notes = [inline(p) for p in el.find_all("p", class_="note")]
            tbl = el.find("table")
            ncol = max(len(r.find_all(["td", "th"])) for r in tbl.find_all("tr"))
            maxcell = max(len(c.get_text()) for c in tbl.find_all(["td", "th"]))
            if in_supp:
                mode = "page"
            elif ncol <= 2 or (ncol <= 3 and maxcell < 40):
                mode = "col"
            else:
                mode = "full"
            out.append(table_tex(tbl, cap, notes, f"tab:{num}", mode))
            tcount += 1
        elif n == "table":
            num, cap = caption_parts(pending_cap)
            out.append(table_tex(el, cap, [], f"tab:{num}", "page" if in_supp else "full"))
            tcount += 1
        else:
            raise ValueError(f"unhandled element {n} {cls}")

    blocks = []
    for au in body.find("div", class_="authors").find_all("div", class_="au"):
        # long university name on two lines so three author blocks fit in a row
        aff = esc(au["data-affil"]).replace("University of ", "University of}\\\\\\textit{")
        # role (Corresponding author / Supervisor) on its own line so the block stays narrow
        name = esc(au["data-name"]) + (rf"\\{{\normalfont\small ({esc(au['data-role'])})}}" if au["data-role"] else "")
        blocks.append(rf"\IEEEauthorblockN{{{name}}}" + "\n"
                      + rf"\IEEEauthorblockA{{\textit{{{aff}}}\\\texttt{{{esc(au['data-email'])}}}}}")
    rows = [blocks[i:i + 3] for i in range(0, len(blocks), 3)]
    author_block = (r"\author{" + "\n\\linebreakand\n".join("\n\\and\n".join(r) for r in rows) + "}")

    preamble = r"""\documentclass[conference,10pt]{IEEEtran}
% Two-column IEEE conference layout. Generated by scripts/103_make_latex_v5.py
% from paper/draft_v5.html; edit the HTML builder (scripts/102_make_draft_v5.py)
% and re-run both scripts rather than editing numbers here.
\IEEEoverridecommandlockouts
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{textcomp}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{array}
\usepackage{adjustbox}
\usepackage{graphicx}
\usepackage{xltabular}
\usepackage{xcolor}
% table and figure titles are set as plain text: IEEEtran does not support the caption package,
% and the tables keep the numbers they have in the HTML draft (Table 1-6, S1a-S4).
% three author blocks per row (\\linebreakand starts a new row of author blocks)
\makeatletter\newcommand{\linebreakand}{\end{@IEEEauthorhalign}\hfill\mbox{}\par\mbox{}\hfill\begin{@IEEEauthorhalign}}\makeatother
\newcommand{\captext}[1]{{\footnotesize #1\par}\smallskip}
\newcommand{\todobox}[1]{\par\noindent\fcolorbox{red!60!black}{red!5}{\parbox{\dimexpr\linewidth-2\fboxsep-2\fboxrule}{\footnotesize #1}}\par\medskip}
% long file paths and hashes in narrow columns: allow looser lines rather than overfull boxes,
% and do not report the (harmless) underfull lines this produces
\emergencystretch=3em
\hbadness=10000
\vbadness=10000
"""
    doc = [preamble, r"\begin{document}", r"\sloppy", r"\title{" + esc(title) + "}", author_block, r"\maketitle"]
    doc.append("\n".join(out))
    doc.append(r"\end{document}")
    tex = "\n".join(doc)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(tex, encoding="utf8")
    # figures next to the .tex, and one zip to upload to Overleaf (New Project -> Upload Project)
    import shutil, zipfile
    figdir = OUT.parent / "figures"
    figdir.mkdir(exist_ok=True)
    figs = sorted((ROOT / "paper" / "figures").glob("fig*.pdf"))
    for f in figs:
        shutil.copy2(f, figdir / f.name)
    with zipfile.ZipFile(OUT.parent / "draft_v5_overleaf.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(OUT, OUT.name)
        for f in figs:
            z.write(figdir / f.name, f"figures/{f.name}")
    print(f"written {OUT.relative_to(ROOT)}: {len(tex)} chars, {tcount} tables")


if __name__ == "__main__":
    main()
