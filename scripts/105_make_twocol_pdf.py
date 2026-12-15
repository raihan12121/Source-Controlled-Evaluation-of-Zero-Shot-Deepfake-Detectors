"""Two-column, IEEE-style PDF of draft v5, printed with headless Chrome (no LaTeX needed).

Same content as paper/draft_v5.html (and paper/latex/draft_v5.tex); only the layout differs:
Times, US-letter, two columns; figures and wide tables span both columns; the supplement is one column.
Output: paper/draft_v5_twocolumn.pdf
"""
import re
import subprocess
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "paper" / "draft_v5.html"
TMP = ROOT / "paper" / "_twocol.html"
OUT = ROOT / "paper" / "draft_v5_twocolumn.pdf"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

CSS = """
@page { size: 8.5in 11in; margin: 0.75in 0.62in 0.9in 0.62in; }
html, body { margin: 0; padding: 0; }
body { font-family: 'Times New Roman', Times, serif; font-size: 9.6pt; line-height: 1.22; color: #000; max-width: none; }
h1 { font-size: 21pt; font-weight: normal; text-align: center; line-height: 1.15; margin: 0 0 8pt; }
.authors { display: grid; grid-template-columns: repeat(3, 1fr); gap: 7pt 8pt; text-align: center; font-size: 9.5pt; color: #000; margin: 0 0 14pt; line-height: 1.3; } .au-name { font-size: 10.5pt; } .au-aff { font-style: italic; } .au-mail { font-family: 'Courier New', monospace; font-size: 8.5pt; }
.twocol { column-count: 2; column-gap: 0.25in; column-fill: auto; }
.twocol.balance { column-fill: balance; }
h2 { font-size: 9.6pt; font-variant: small-caps; text-align: center; font-weight: normal; letter-spacing: .03em;
     border: none; margin: 9pt 0 4pt; padding: 0; break-after: avoid; }
h3 { font-size: 9.6pt; font-style: italic; font-weight: normal; margin: 7pt 0 2pt; break-after: avoid; }
p { margin: 0 0 3pt; text-align: justify; text-indent: 1em; hyphens: auto; }
li p, .cap, .note, .figcap, .authors, .abstract p { text-indent: 0; }
ul, ol { margin: 2pt 0 4pt 14pt; padding: 0; } li { margin: 1pt 0; text-align: justify; hyphens: auto; }
.abstract { font-weight: bold; font-size: 8.8pt; }
.abstract p { text-indent: 0; }
.abstract .lead { font-style: italic; }
.span { column-span: all; margin: 6pt 0 8pt; }
.fig, .tbl { break-inside: avoid; }
.tbl.span.tall { break-inside: auto; }   /* tall tables continue on the next page (header repeated) instead of leaving a blank page */
.tbl.span.tall .cap { break-after: avoid; }
.fig svg { width: 100%; height: auto; display: block; }
.cap, .figcap { font-size: 8pt; font-weight: normal; text-align: left; margin: 3pt 0 2pt; }
.cap b:first-child, .figcap b:first-child { font-weight: bold; }
table { border-collapse: collapse; width: 100%; font-size: 6.8pt; line-height: 1.15; margin: 2pt 0; }
th, td { border: none; border-bottom: 0.4pt solid #bbb; padding: 1.2pt 2.5pt; text-align: left; vertical-align: top; }
thead th { border-top: 0.9pt solid #000; border-bottom: 0.6pt solid #000; background: none; font-weight: bold; }
tbody tr:last-child td { border-bottom: 0.9pt solid #000; }
.note { font-size: 7pt; color: #000; text-align: justify; margin: 2pt 0 0; }
code { font-family: 'Courier New', monospace; font-size: 7.6pt; background: none; padding: 0; word-break: break-all; }
blockquote.todo { border-left: 2pt solid #b00; background: #fbeaea; margin: 4pt 0; padding: 3pt 6pt; font-size: 8.5pt; }
ol.refs { font-size: 7.8pt; margin-left: 16pt; } ol.refs li { text-align: left; }
.supp { column-count: 1; break-before: page; }
.supp table { font-size: 7.2pt; }
.supp .tbl { break-inside: auto; }
tr { break-inside: avoid; } thead { display: table-header-group; }
"""


def main():
    soup = BeautifulSoup(SRC.read_text(encoding="utf8"), "html.parser")
    body = soup.body
    kids = [k for k in body.find_all(recursive=False)]

    # split: header (h1, authors) | main text (abstract .. references) | supplement
    head, main, supp, state = [], [], [], "head"
    for k in kids:
        if state == "head" and k.name == "h2":
            state = "main"
        if k.name == "h2" and k.get_text().strip() == "Supplement":
            state = "supp"
        {"head": head, "main": main, "supp": supp}[state].append(k)

    # abstract as an IEEE-style bold block: "Abstract—..."
    if main and main[0].name == "h2" and main[0].get_text().strip() == "Abstract":
        abs_p = main[1]
        abs_p.insert(0, soup.new_string("Abstract\u2014"))
        wrap = soup.new_tag("div", attrs={"class": "abstract"})
        wrap.append(abs_p.extract())
        main = [wrap] + main[2:]
        kids_removed = True

    # figures and wide tables span both columns; narrow tables (<= 2 columns) stay in one column
    for k in main:
        cls = k.get("class") or []
        if "fig" in cls:
            k["class"] = cls + ["span"]
        elif "tbl" in cls:
            ncol = max(len(r.find_all(["td", "th"])) for r in k.find_all("tr"))
            if ncol > 2:
                k["class"] = cls + ["span"] + (["tall"] if len(k.find_all("tr")) > 12 else [])

    new = soup.new_tag("body")
    for k in head:
        new.append(k.extract() if k.parent else k)
    col = soup.new_tag("div", attrs={"class": "twocol balance"})
    for k in main:
        col.append(k.extract() if k.parent else k)
    new.append(col)
    sup = soup.new_tag("div", attrs={"class": "supp"})
    for k in supp:
        sup.append(k.extract() if k.parent else k)
    new.append(sup)
    body.replace_with(new)

    style = soup.find("style")
    style.string = CSS
    TMP.write_text(str(soup), encoding="utf8")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={OUT}", TMP.as_uri()], check=True, capture_output=True)
    TMP.unlink()
    pages = len(re.findall(rb"/Type\s*/Page[^s]", OUT.read_bytes()))
    print(f"written {OUT.relative_to(ROOT)}: {pages} pages")


if __name__ == "__main__":
    main()
