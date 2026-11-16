"""Build ``FACS_computational_guide.pdf`` from ``guide.md`` with reportlab.

    python docs/guide/make_diagrams.py     # concept figures (synthetic)
    python docs/guide/build_guide.py       # needs docs/figures/*.png from a pipeline run

Supported Markdown subset: ``%`` title lines, ``#``/``##`` headings, paragraphs,
``*``/``-`` bullet lists, ``> `` call-out boxes, ``![caption](path)`` figures,
simple ``|`` tables, ``**bold**``, ``*italic*`` and ``code``.
"""
from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

HERE = Path(__file__).parent
SRC = HERE / "guide.md"
OUT = HERE / "FACS_computational_guide.pdf"

BLUE = colors.HexColor("#2a78d6")
INK = colors.HexColor("#0b0b0b")
INK2 = colors.HexColor("#52514e")
TINT = colors.HexColor("#eef4fc")
GRID = colors.HexColor("#e4e3df")


def _fonts() -> tuple[str, str, str, str]:
    """Use Arial (Windows) or DejaVu/Liberation if available, else Helvetica."""
    candidates = [
        ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/ariali.ttf", "C:/Windows/Fonts/consola.ttf"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
    ]
    for reg, bold, ital, mono in candidates:
        if all(Path(p).exists() for p in (reg, bold, ital, mono)):
            pdfmetrics.registerFont(TTFont("G", reg))
            pdfmetrics.registerFont(TTFont("G-B", bold))
            pdfmetrics.registerFont(TTFont("G-I", ital))
            pdfmetrics.registerFont(TTFont("G-M", mono))
            pdfmetrics.registerFontFamily("G", normal="G", bold="G-B", italic="G-I", boldItalic="G-B")
            return "G", "G-B", "G-I", "G-M"
    return "Helvetica", "Helvetica-Bold", "Helvetica-Oblique", "Courier"


REG, BOLD, ITAL, MONO = _fonts()
ST = {
    "title": ParagraphStyle("title", fontName=BOLD, fontSize=24, leading=29, textColor=INK, spaceAfter=10),
    "subtitle": ParagraphStyle("subtitle", fontName=REG, fontSize=12.5, leading=17, textColor=INK2, spaceAfter=6),
    "h1": ParagraphStyle("h1", fontName=BOLD, fontSize=16, leading=20, textColor=INK, spaceBefore=4, spaceAfter=8),
    "h2": ParagraphStyle("h2", fontName=BOLD, fontSize=11.5, leading=15, textColor=BLUE, spaceBefore=8, spaceAfter=4),
    "body": ParagraphStyle("body", fontName=REG, fontSize=9.6, leading=14, textColor=INK, spaceAfter=6, alignment=TA_LEFT),
    "bullet": ParagraphStyle("bullet", fontName=REG, fontSize=9.6, leading=14, textColor=INK, leftIndent=12,
                             bulletIndent=2, spaceAfter=3),
    "caption": ParagraphStyle("caption", fontName=ITAL, fontSize=8.2, leading=11, textColor=INK2, spaceAfter=10),
    "callout": ParagraphStyle("callout", fontName=REG, fontSize=9.4, leading=13.5, textColor=INK),
    "cell": ParagraphStyle("cell", fontName=REG, fontSize=8.6, leading=11.5, textColor=INK),
    "cellh": ParagraphStyle("cellh", fontName=BOLD, fontSize=8.6, leading=11.5, textColor=INK),
    "gloss": ParagraphStyle("gloss", fontName=REG, fontSize=9.2, leading=13, textColor=INK, spaceAfter=4),
}

# glyphs that the PDF fonts may not have -> reportlab markup
_REPL = [("⁺", "<super>+</super>"), ("⁻¹", "<super>-1</super>"), ("⁻", "<super>-</super>"), ("≫", "&gt;&gt;"),
         ("³", "<super>3</super>"), ("⁴", "<super>4</super>"), ("⁵", "<super>5</super>")]


def inline(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # restore the markup we allow in the source
    text = re.sub(r"&lt;(/?)(sub|super)&gt;", r"<\1\2>", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", text)
    text = re.sub(r"`([^`]+)`", rf'<font face="{MONO}" size="8.6" color="#1c5cab">\1</font>', text)
    for a, b in _REPL:
        text = text.replace(a, b)
    return text


def figure(path: Path, caption: str, max_w: float = 170 * mm, max_h: float = 120 * mm):
    from reportlab.lib.utils import ImageReader
    if not path.exists():
        return [Paragraph(f"[missing figure: {path.name}, run the pipeline first]", ST["caption"])]
    iw, ih = ImageReader(str(path)).getSize()
    s = min(max_w / iw, max_h / ih)
    return [KeepTogether([Image(str(path), width=iw * s, height=ih * s), Spacer(1, 3),
                          Paragraph(inline(caption), ST["caption"])])]


def callout(text: str):
    t = Table([[Paragraph(inline(text), ST["callout"])]], colWidths=[170 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), TINT), ("LINEBEFORE", (0, 0), (0, -1), 2.5, BLUE),
                           ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    return [Spacer(1, 2), t, Spacer(1, 8)]


def table(rows: list[list[str]]):
    data = [[Paragraph(inline(c), ST["cellh" if i == 0 else "cell"]) for c in r] for i, r in enumerate(rows)]
    n = len(rows[0])
    widths = [170 * mm / n] * n if n != 3 else [28 * mm, 22 * mm, 120 * mm]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, 1), (-1, -1), 0.3, GRID),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 4),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return [t, Spacer(1, 8)]


def parse(md: str):
    story, meta = [], []
    lines = md.splitlines()
    i, para, first_h1 = 0, [], True

    def flush():
        if para:
            story.append(Paragraph(inline(" ".join(para)), ST["body"]))
            para.clear()

    while i < len(lines):
        ln = lines[i].rstrip()
        if ln.startswith("% "):
            meta.append(ln[2:])
        elif not ln.strip():
            flush()
        elif ln.startswith("# "):
            flush()
            if not first_h1:
                story.append(PageBreak())
            first_h1 = False
            story.append(Paragraph(inline(ln[2:]), ST["h1"]))
        elif ln.startswith("## "):
            flush()
            story.append(Paragraph(inline(ln[3:]), ST["h2"]))
        elif ln.startswith("!["):
            flush()
            m = re.match(r"!\[(.*)\]\((.+)\)", ln)
            story += figure((HERE / m.group(2)).resolve(), m.group(1))
        elif ln.startswith("> "):
            flush()
            story += callout(ln[2:])
        elif ln.startswith(("* ", "- ")):
            flush()
            story.append(Paragraph(inline(ln[2:]), ST["bullet"], bulletText="•"))
        elif ln.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):
                    rows.append(cells)
                i += 1
            story += table(rows)
            continue
        elif ln.startswith("**") and " – " in ln:   # glossary entry
            flush()
            story.append(Paragraph(inline(ln), ST["gloss"]))
        else:
            para.append(ln.strip())
        i += 1
    flush()
    return meta, story


def build():
    meta, story = parse(SRC.read_text(encoding="utf-8"))
    title = [Spacer(1, 50 * mm), Paragraph(inline(meta[0]), ST["title"])]
    if len(meta) > 1:
        title.append(Paragraph(inline(meta[1]), ST["subtitle"]))
    if len(meta) > 2:
        title += [Spacer(1, 6), Paragraph(inline(meta[2]), ST["subtitle"])]
    cover = HERE.parent / "figures" / "umap_metadata.png"
    if cover.exists():
        title += [Spacer(1, 14 * mm)] + figure(cover, "UMAP of CD45⁺ leukocytes from mouse bone marrow and blood.",
                                               max_h=95 * mm)
    title.append(PageBreak())

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont(REG, 7.5)
        canvas.setFillColor(INK2)
        if doc.page > 1:
            canvas.drawString(20 * mm, 12 * mm, "facsverse · flow cytometry, computationally")
            canvas.drawRightString(190 * mm, 12 * mm, str(doc.page))
        canvas.restoreState()

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm,
                            bottomMargin=20 * mm, title=meta[0], author="facsverse",
                            subject="Computational flow cytometry guide")
    doc.build(title + story, onFirstPage=on_page, onLaterPages=on_page)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
