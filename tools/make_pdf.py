#!/usr/bin/env python3
"""Convert documento_defensivo.md -> documento_defensivo.pdf.

markdown -> HTML (tables + MathJax) -> Edge headless --print-to-pdf.
No GPU, no pandoc; uses the Edge already present on Windows.
"""
import os
import subprocess
import sys

import markdown

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "documento_defensivo.md")
OUT_HTML = os.path.join(ROOT, "documento_defensivo.html")
OUT_PDF = os.path.join(ROOT, "documento_defensivo.pdf")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

TEMPLATE = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>{title}</title>
<script>
window.MathJax = {{ tex: {{ inlineMath: [['\\\\(','\\\\)']], displayMath: [['\\\\[','\\\\]']] }} }};
</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js" async></script>
<style>
  body {{ font-family: Georgia, 'Times New Roman', serif; font-size: 11.5pt;
         line-height: 1.5; max-width: 52em; margin: 2em auto; color: #111; }}
  h1 {{ font-size: 17pt; border-bottom: 2px solid #333; padding-bottom: .3em; }}
  h2 {{ font-size: 14pt; margin-top: 1.6em; border-bottom: 1px solid #bbb;
       padding-bottom: .2em; }}
  h3 {{ font-size: 12pt; margin-top: 1.3em; }}
  table {{ border-collapse: collapse; margin: 1em 0; font-size: 10pt;
          width: 100%; }}
  th, td {{ border: 1px solid #888; padding: .35em .55em; text-align: left; }}
  th {{ background: #f0f0f0; }}
  code {{ font-family: Consolas, monospace; font-size: 9.5pt;
         background: #f6f6f6; padding: 0 .2em; }}
  pre {{ background: #f6f6f6; padding: .7em; border-left: 3px solid #999;
        font-size: 9pt; overflow-x: hidden; white-space: pre-wrap; }}
  blockquote {{ border-left: 3px solid #999; margin-left: 0; padding-left: 1em;
               color: #333; }}
  @page {{ size: A4; margin: 18mm 15mm; }}
</style>
</head>
<body>
{body}
</body>
</html>
"""


def main() -> int:
    src = open(SRC, encoding="utf-8").read()
    title = src.splitlines()[0].lstrip("# ").strip()
    body = markdown.markdown(
        src, extensions=["tables", "fenced_code", "sane_lists", "smarty"]
    )
    open(OUT_HTML, "w", encoding="utf-8").write(
        TEMPLATE.format(title=title, body=body)
    )
    if not os.path.exists(EDGE):
        print(f"Edge not found at {EDGE}", file=sys.stderr)
        return 1
    # --virtual-time-budget lets MathJax (CDN) finish before printing
    cmd = [
        EDGE, "--headless", "--disable-gpu",
        f"--print-to-pdf={OUT_PDF}",
        "--no-pdf-header-footer",
        "--virtual-time-budget=20000",
        f"file:///{OUT_HTML.replace(os.sep, '/')}",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if not os.path.exists(OUT_PDF) or os.path.getsize(OUT_PDF) == 0:
        print("PDF not generated:", r.stdout, r.stderr, file=sys.stderr)
        return 1
    print(f"Wrote {OUT_PDF} ({os.path.getsize(OUT_PDF)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
