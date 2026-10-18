"""Render a Markdown file to PDF (Markdown -> HTML -> headless Chrome print).
   python scripts/make_pdf.py [input.md]     (default paper/draft.md; output next to the input)"""
import os
import subprocess
import sys

import markdown

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
src = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(root, "paper", "draft.md")
html_path = os.path.splitext(src)[0] + ".html"
pdf_path = os.path.splitext(src)[0] + ".pdf"
body = markdown.markdown(open(src, encoding="utf-8").read(), extensions=["tables", "fenced_code", "sane_lists"])
css = """
@page { size: A4; margin: 18mm 17mm; }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 10.5pt; line-height: 1.42; color: #111; max-width: 178mm; margin: 0 auto; }
h1 { font-size: 17pt; line-height: 1.25; margin: 0 0 6pt; }
h2 { font-size: 13pt; margin: 16pt 0 5pt; border-bottom: 1px solid #bbb; padding-bottom: 2pt; page-break-after: avoid; }
h3 { font-size: 11pt; margin: 10pt 0 3pt; page-break-after: avoid; }
p { margin: 5pt 0; text-align: justify; }
blockquote { margin: 6pt 0; padding: 4pt 10pt; border-left: 3px solid #d8a400; background: #fff8e1; font-size: 9.5pt; }
table { border-collapse: collapse; margin: 7pt 0; font-size: 8.6pt; width: 100%; page-break-inside: avoid; }
th, td { border: 1px solid #999; padding: 2pt 4pt; text-align: left; vertical-align: top; }
th { background: #eee; }
code { font-family: Consolas, monospace; font-size: 8.8pt; background: #f2f2f2; padding: 0 2pt; }
pre { background: #f2f2f2; padding: 5pt; font-size: 8.5pt; white-space: pre-wrap; }
ul, ol { margin: 4pt 0 4pt 16pt; padding: 0; }
"""
open(html_path, "w", encoding="utf-8").write(f"<!doctype html><html><head><meta charset='utf-8'><title>Draft</title><style>{css}</style></head><body>{body}</body></html>")
chrome = next((p for p in (r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe") if os.path.exists(p)), None)
if chrome is None:
    sys.exit("no Chrome/Edge found")
prof = os.path.join(os.environ.get("TEMP", "."), "pdf_profile")
cmd = [chrome, "--headless=new", "--disable-gpu", f"--user-data-dir={prof}", "--no-pdf-header-footer",
       f"--print-to-pdf={os.path.abspath(pdf_path)}", "file:///" + os.path.abspath(html_path).replace("\\", "/")]
subprocess.run(cmd, check=True, timeout=120, capture_output=True)
print("wrote", os.path.abspath(pdf_path), os.path.getsize(pdf_path) // 1024, "KB")
