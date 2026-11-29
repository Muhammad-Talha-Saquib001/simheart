"""Build the technical report PDF from its Markdown source.

Reads:  docs/simheart-technical-report.md and the figures in docs/figures/
Writes: docs/simheart-technical-report.pdf

The title page comes from the text before the first "## " heading. A contents page with page
numbers is added after it: the PDF is built twice, and the page of each heading is read from
the first build.

Needs three packages that are not project dependencies (install them once):
    .venv/bin/pip install --no-cache-dir markdown xhtml2pdf pypdf

Usage:
    .venv/bin/python scripts/build_report_pdf.py
"""

import re
from pathlib import Path

import markdown
import matplotlib
from PIL import Image
from pypdf import PdfReader, PdfWriter
from xhtml2pdf import pisa

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SRC = DOCS / "simheart-technical-report.md"
OUT = DOCS / "simheart-technical-report.pdf"
TITLE = "SimHeart: Physics-Informed GAN for Synthetic Arrhythmia ECG Generation"
PAGE_WIDTH_PT = 480  # A4 width minus the side margins

# DejaVu (shipped with matplotlib) has the symbols the report uses, such as ↓, ², ³ and ⁻.
FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
FONT_FACES = [
    ("DejaVu", "DejaVuSans.ttf", ""),
    ("DejaVu", "DejaVuSans-Bold.ttf", "font-weight: bold;"),
    ("DejaVu", "DejaVuSans-Oblique.ttf", "font-style: italic;"),
    ("DejaVu", "DejaVuSans-BoldOblique.ttf", "font-weight: bold; font-style: italic;"),
    ("DejaVuMono", "DejaVuSansMono.ttf", ""),
]
FONT_CSS = "".join(
    f"@font-face {{ font-family: {family}; src: url('{FONTS / file}'); {style} }}\n"
    for family, file, style in FONT_FACES
)

CSS = (
    FONT_CSS
    + """
@page { size: a4 portrait; margin: 2cm 2cm 2.2cm 2cm;
  @frame footer { -pdf-frame-content: footer; bottom: 0.9cm; margin-left: 2cm; margin-right: 2cm;
                  height: 0.8cm; } }
body { font-family: DejaVu; font-size: 9.5pt; line-height: 1.35; color: #1a1a1a; }
h1 { font-size: 22pt; color: #8b1a1a; text-align: center; margin: 3cm 0 6pt 0; line-height: 1.2; }
h2 { font-size: 14pt; color: #8b1a1a; border-bottom: 0.6pt solid #8b1a1a; padding-bottom: 2pt;
     margin-top: 14pt; margin-bottom: 6pt; -pdf-keep-with-next: true; }
h3 { font-size: 11.5pt; color: #333; margin-top: 10pt; margin-bottom: 4pt;
     -pdf-keep-with-next: true; }
p { margin: 0 0 6pt 0; text-align: justify; }
li { margin-bottom: 2pt; }
a { color: #1f4e8c; text-decoration: none; }
table { border: 0.5pt solid #999; margin: 4pt 0 8pt 0; }
th { background-color: #eee6e6; font-weight: bold; font-size: 8.5pt; padding: 3pt 3pt 1pt 3pt;
     border: 0.5pt solid #999; text-align: left; vertical-align: top; }
td { font-size: 8.5pt; padding: 3pt 3pt 1pt 3pt; border: 0.5pt solid #999; vertical-align: top; }
em { color: #444; }
code { font-family: DejaVuMono; font-size: 8pt; }
.titlepage { text-align: center; }
.titlepage p { text-align: center; font-size: 11.5pt; }
.titlepage table { width: 85%; margin-left: auto; margin-right: auto; }
.titlepage td, .titlepage th { font-size: 10.5pt; padding: 4pt; }
.subtitle { font-size: 15pt; color: #444; margin-top: 10pt; margin-bottom: 30pt; }
.course { font-size: 12pt; margin-bottom: 30pt; line-height: 1.6; }
.toc-h { font-size: 14pt; color: #8b1a1a; font-weight: bold; margin-bottom: 8pt; }
table.toc { border: none; width: 100%; }
table.toc td { border: none; font-size: 10pt; padding: 2pt 0 2pt 0; }
table.toc td.l0 { font-weight: bold; padding-top: 6pt; }
table.toc td.l1 { padding-left: 14pt; }
table.toc td.pg { text-align: right; width: 40pt; }
#footer { text-align: center; font-size: 8pt; color: #777; }
"""
)


def link_callback(uri: str, _rel: str) -> str:
    """Let xhtml2pdf find figures (relative to docs/) and fonts (absolute paths)."""
    if uri.startswith(("http://", "https://", "/")):
        return uri
    return str((DOCS / uri).resolve())


def sized_figure(match: re.Match) -> str:
    """Centre a figure and give it an explicit size in points that fits the page."""
    img = match.group(1)
    src = re.search(r'src="([^"]+)"', img).group(1)
    w, h = Image.open(DOCS / src).size
    width = PAGE_WIDTH_PT if w / h > 2.2 else min(400, round(w * 0.465))
    tag = img[:-1].rstrip("/ ")
    size = f"width: {width}pt; height: {round(width * h / w)}pt"
    return f'<div style="text-align:center">{tag} style="{size}" /></div>'


def plain(html: str) -> str:
    """Heading text without tags or spaces, for finding it in the extracted PDF text."""
    return re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", html)).replace("&amp;", "&")


def main() -> None:
    text = SRC.read_text(encoding="utf-8")
    cut = text.index("\n## ")
    head, body = text[:cut], text[cut + 1 :]
    head = re.sub(r"\n\*\*Contents:\*\*.*\n", "\n", head)  # the PDF gets its own contents page

    ext = ["tables", "sane_lists"]
    head_html = markdown.markdown(head, extensions=ext)
    head_html = head_html.replace(
        "<p><strong>Technical report</strong></p>", '<p class="subtitle">Technical report</p>', 1
    )
    head_html = re.sub(
        r"<p>(AI4009.*?Campus)</p>", r'<p class="course">\1</p>', head_html, count=1, flags=re.S
    )
    body_html = markdown.markdown(body, extensions=ext)
    body_html = re.sub(r"<p>(<img [^>]+>)</p>", sized_figure, body_html)

    headings = re.findall(r"<h([23])[^>]*>(.*?)</h[23]>", body_html)

    def contents(pages: list[str]) -> str:
        rows = "".join(
            f'<tr><td class="l{int(level) - 2}">{title}</td>'
            f'<td class="pg{" l0" if level == "2" else ""}">{page}</td></tr>'
            for (level, title), page in zip(headings, pages, strict=True)
        )
        return f'<table class="toc">{rows}</table>'

    tmp = OUT.with_suffix(".tmp.pdf")
    toc = contents(["00"] * len(headings))  # placeholder of the same width as the real numbers
    for _ in range(2):
        html = f"""<html><head><meta charset="utf-8"><title>{TITLE}</title>
<style>{CSS}</style></head><body>
<div id="footer">SimHeart technical report, page <pdf:pagenumber> of <pdf:pagecount></div>
<div class="titlepage">{head_html}</div>
<pdf:nextpage />
<div class="toc-h">Contents</div>
{toc}
<pdf:nextpage />
{body_html}
</body></html>"""
        with open(tmp, "wb") as f:
            result = pisa.CreatePDF(html, dest=f, link_callback=link_callback, encoding="utf-8")
        if result.err:
            raise SystemExit(f"xhtml2pdf reported {result.err} errors")
        texts = [re.sub(r"\s+", "", page.extract_text()) for page in PdfReader(tmp).pages]
        pages, start = [], 2
        for _, title in headings:
            start = next(i for i in range(start, len(texts)) if plain(title) in texts[i])
            pages.append(str(start + 1))
        toc = contents(pages)

    writer = PdfWriter(clone_from=PdfReader(tmp))
    writer.metadata = {
        "/Title": TITLE,
        "/Author": "SimHeart project",
        "/Subject": "AI4009 Generative AI course project",
        "/Producer": "",
        "/Creator": "",
    }
    with open(OUT, "wb") as f:
        writer.write(f)
    tmp.unlink()
    print(f"wrote {OUT.relative_to(ROOT)}: {len(writer.pages)} pages")


if __name__ == "__main__":
    main()
