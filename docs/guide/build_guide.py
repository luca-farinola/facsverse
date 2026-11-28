"""Build the two facsverse PDFs from Markdown with reportlab.

    python docs/guide/make_diagrams.py     # concept figures (synthetic data, docs/guide/img/)
    python docs/guide/build_guide.py       # both PDFs
    python docs/guide/build_guide.py guide # only the user guide (or: reference)

* ``guide.md``     -> ``FACS_computational_guide.pdf``  (user guide: concepts)
* ``reference.md`` -> ``facsverse_developer_reference.pdf`` (functions, inputs, outputs)

Supported Markdown subset: ``%`` title lines, ``#``/``##``/``###`` headings,
paragraphs, ``*``/``-`` bullet lists, ``1.`` numbered lists, ``> `` call-out
boxes, fenced code blocks, ``![caption](path)`` figures, simple ``|`` tables,
``**bold**``, ``*italic*`` and ``code``.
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
DOCS = {
    "guide": {"src": "guide.md", "out": "FACS_computational_guide.pdf", "cover": "img/pipeline.png",
              "footer": "facsverse · flow cytometry, computationally"},
    "reference": {"src": "reference.md", "out": "facsverse_developer_reference.pdf", "cover": None,
                  "footer": "facsverse · developer reference"},
}
CODE_BG = colors.HexColor("#f6f6f4")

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
    "h3": ParagraphStyle("h3", fontName=MONO, fontSize=9.4, leading=12.5, textColor=INK, spaceBefore=7, spaceAfter=3),
    "code": ParagraphStyle("code", fontName=MONO, fontSize=7.4, leading=9.6, textColor=INK),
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
    # code spans first, kept aside so that * and ** inside them are not read as emphasis
    spans: list[str] = []

    def keep(m):
        spans.append(m.group(1))
        return f"\x00{len(spans) - 1}\x00"
    text = re.sub(r"`([^`]+)`", keep, text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", text)
    text = re.sub("\x00(\\d+)\x00", lambda m: f'<font face="{MONO}" size="8.6" color="#1c5cab">'
                  f'{spans[int(m.group(1))]}</font>', text)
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


def code_block(lines: list[str]):
    from xml.sax.saxutils import escape
    data = [[Paragraph(escape(ln).replace(" ", "&nbsp;") or "&nbsp;", ST["code"])] for ln in lines]
    t = Table(data, colWidths=[170 * mm], splitByRow=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), CODE_BG), ("LEFTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 0.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 0.6),
                           ("TOPPADDING", (0, 0), (-1, 0), 5), ("BOTTOMPADDING", (0, -1), (-1, -1), 5)]))
    return [Spacer(1, 2), t, Spacer(1, 7)]


def table(rows: list[list[str]]):
    data = [[Paragraph(inline(c), ST["cellh" if i == 0 else "cell"]) for c in r] for i, r in enumerate(rows)]
    n = len(rows[0])
    # column widths in proportion to the longest text of each column (capped), at least 16 mm
    longest = [min(max(len(r[j]) if j < len(r) else 0 for r in rows), 70) + 4 for j in range(n)]
    widths = [max(16 * mm, 170 * mm * w / sum(longest)) for w in longest]
    widths = [w * 170 * mm / sum(widths) for w in widths]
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
        if ln.startswith("```"):
            flush()
            block = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i].rstrip())
                i += 1
            story += code_block(block)
        elif ln.startswith("% "):
            meta.append(ln[2:])
        elif not ln.strip():
            flush()
        elif ln.startswith("# "):
            flush()
            if not first_h1:
                story.append(PageBreak())
            first_h1 = False
            story.append(Paragraph(inline(ln[2:]), ST["h1"]))
        elif ln.startswith("### "):
            flush()
            story.append(Paragraph(inline(ln[4:]), ST["h3"]))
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
        elif re.match(r"^\d+\. ", ln):
            flush()
            num, rest = ln.split(" ", 1)
            story.append(Paragraph(inline(rest), ST["bullet"], bulletText=num))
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


def build(name: str):
    doc_cfg = DOCS[name]
    src, out = HERE / doc_cfg["src"], HERE / doc_cfg["out"]
    meta, story = parse(src.read_text(encoding="utf-8"))
    title = [Spacer(1, 45 * mm), Paragraph(inline(meta[0]), ST["title"])]
    if len(meta) > 1:
        title.append(Paragraph(inline(meta[1]), ST["subtitle"]))
    if len(meta) > 2:
        title += [Spacer(1, 6), Paragraph(inline(meta[2]), ST["subtitle"])]
    if doc_cfg["cover"]:
        title += [Spacer(1, 16 * mm)] + figure(HERE / doc_cfg["cover"], "", max_h=90 * mm)
    title.append(PageBreak())

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont(REG, 7.5)
        canvas.setFillColor(INK2)
        if doc.page > 1:
            canvas.drawString(20 * mm, 12 * mm, doc_cfg["footer"])
            canvas.drawRightString(190 * mm, 12 * mm, str(doc.page))
        canvas.restoreState()

    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm,
                            bottomMargin=20 * mm, title=meta[0], author="facsverse", subject=meta[1] if len(meta) > 1 else "")
    doc.build(title + story, onFirstPage=on_page, onLaterPages=on_page)
    print("wrote", out)


if __name__ == "__main__":
    import sys
    for name in (sys.argv[1:] or list(DOCS)):
        build(name)
