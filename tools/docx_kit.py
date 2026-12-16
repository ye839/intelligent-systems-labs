# -*- coding: utf-8 -*-
"""Небольшой набор функций для сборки отчёта в DOCX (python-docx)."""
import os

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

EA = "宋体"
EA_H = "黑体"
LATIN = "Times New Roman"
MONO = "Consolas"

DARK = (0x1F, 0x38, 0x64)
ACCENT = (0x1F, 0x4E, 0x79)
GRAY = (0x59, 0x5F, 0x69)
CODE_FILL = "F4F6FA"
OUT_FILL = "FBFBF6"

# отступы блоков кода/вывода и подписей (настраиваются из сборщика отчёта)
BLOCK_AFTER = 6
LABEL_BEFORE = 4
LABEL_AFTER = 2

PPR_AFTER_SHD = (
    "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap", "w:overflowPunct",
    "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN", "w:bidi", "w:adjustRightInd",
    "w:snapToGrid", "w:spacing", "w:ind", "w:contextualSpacing", "w:mirrorIndents",
    "w:suppressOverlap", "w:jc", "w:textDirection", "w:textAlignment",
    "w:textboxTightWrap", "w:outlineLvl", "w:divId", "w:cnfStyle", "w:rPr",
    "w:sectPr", "w:pPrChange",
)


def disp_width(text):
    """Ширина строки в «символах» полушириной 1 (китайский = 2)."""
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in text)


def _fonts(run, latin, ea, size=None, bold=None, italic=None, color=None):
    run.font.name = latin
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor(*color)
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), latin)
    rFonts.set(qn("w:hAnsi"), latin)
    rFonts.set(qn("w:eastAsia"), ea)
    rFonts.set(qn("w:cs"), latin)


def shade(paragraph, fill):
    pPr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    pPr.insert_element_before(shd, *PPR_AFTER_SHD)


def border(paragraph, side="left", color="B9C4D6", sz=14, space=4):
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = pPr.find(qn("w:pBdr"))
    if pBdr is None:
        pBdr = OxmlElement("w:pBdr")
        pPr.insert_element_before(pBdr, "w:shd", *PPR_AFTER_SHD)
    el = OxmlElement(f"w:{side}")
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), str(sz))
    el.set(qn("w:space"), str(space))
    el.set(qn("w:color"), color)
    pBdr.append(el)


def new_document():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin, sec.bottom_margin = Cm(2.2), Cm(2.0)
    sec.left_margin, sec.right_margin = Cm(2.6), Cm(2.2)
    sec.different_first_page_header_footer = True

    st = doc.styles["Normal"]
    st.font.name = LATIN
    st.font.size = Pt(10.5)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), EA)
    pf = st.paragraph_format
    pf.line_spacing = 1.28
    pf.space_before = Pt(0)
    pf.space_after = Pt(5)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for name, size, color in (("Heading 1", 17, DARK), ("Heading 2", 13.5, ACCENT),
                              ("Heading 3", 11.5, (0x28, 0x32, 0x40))):
        s = doc.styles[name]
        s.font.name = LATIN
        s.font.size = Pt(size)
        s.font.bold = True
        s.font.color.rgb = RGBColor(*color)
        rpr = s.element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts")
            rpr.insert(0, rf)
        rf.set(qn("w:eastAsia"), EA_H)
        rf.set(qn("w:ascii"), LATIN)
        rf.set(qn("w:hAnsi"), LATIN)
        s.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
        s.paragraph_format.space_after = Pt(7)
        s.paragraph_format.keep_with_next = True
        s.paragraph_format.line_spacing = 1.15
    return doc


def header_footer(doc, header_text):
    sec = doc.sections[0]
    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = hp.add_run(header_text)
    _fonts(r, LATIN, EA, size=8.5, color=(0x88, 0x8E, 0x9A))
    border(hp, "bottom", color="C8CED9", sz=6, space=2)

    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run("— ")
    _fonts(r, LATIN, EA, size=9, color=GRAY)
    run = fp.add_run()
    _fonts(run, LATIN, EA, size=9, color=GRAY)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)
    r2 = fp.add_run(" —")
    _fonts(r2, LATIN, EA, size=9, color=GRAY)


def h1(doc, text):
    return doc.add_heading(text, level=1)


def h2(doc, text):
    return doc.add_heading(text, level=2)


def h3(doc, text):
    return doc.add_heading(text, level=3)


def para(doc, text="", size=10.5, bold=False, italic=False, color=None,
         align=None, indent=True, space_before=0, space_after=5, line=1.28, keep=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line
    if indent:
        pf.first_line_indent = Cm(0.74)
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "right":
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    elif align == "justify":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if keep:
        pf.keep_with_next = True
    if text:
        r = p.add_run(text)
        _fonts(r, LATIN, EA, size=size, bold=bold, italic=italic, color=color)
    return p


def rich(doc, parts, size=10.5, indent=True, space_after=5, line=1.28):
    """parts: список кортежей (текст, признак-жирный)."""
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line
    if indent:
        p.paragraph_format.first_line_indent = Cm(0.74)
    for text, bold in parts:
        r = p.add_run(text)
        _fonts(r, LATIN, EA, size=size, bold=bold)
    return p


def bullets(doc, items, size=10.5, space_after=3):
    """items: строка | список частей [(текст, жирный), ...]."""
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.25
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        parts = it if isinstance(it, list) else [(it, False)]
        for text, bold in parts:
            r = p.add_run(text)
            _fonts(r, LATIN, EA, size=size, bold=bold)


def numbered(doc, items, size=10.5):
    """Ручная нумерация: независимые списки в разных разделах."""
    for i, it in enumerate(items, 1):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.left_indent = Cm(0.95)
        pf.first_line_indent = Cm(-0.55)
        pf.space_after = Pt(3)
        pf.line_spacing = 1.26
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run(f"{i}. {it}")
        _fonts(r, LATIN, EA, size=size)


def label(doc, text, color=ACCENT, size=9):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(LABEL_BEFORE)
    p.paragraph_format.space_after = Pt(LABEL_AFTER)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(text)
    _fonts(r, LATIN, EA, size=size, bold=True, color=color)
    return p


def _block(doc, text, fill, size=None):
    text = text.rstrip("\n")
    lines = text.split("\n") if text.strip() else ["(пусто)"]
    if size is None:
        w = max(disp_width(ln) for ln in lines)
        size = 8.6 if w <= 92 else (8.0 if w <= 104 else (7.5 if w <= 114 else 7.0))
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(BLOCK_AFTER)
    pf.line_spacing = 1.0
    pf.left_indent = Cm(0.2)
    pf.right_indent = Cm(0.05)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    if len(lines) <= 24:
        pf.keep_together = True
    for i, line in enumerate(lines):
        if i:
            p.add_run().add_break()
        r = p.add_run(line if line.strip() else " ")
        _fonts(r, MONO, EA, size=size, color=(0x22, 0x28, 0x33))
    shade(p, fill)
    border(p, "left", color="9FB0C9", sz=12, space=4)
    return p


def code_block(doc, code, size=None):
    return _block(doc, code, CODE_FILL, size)


def output_block(doc, text, size=None):
    return _block(doc, text, OUT_FILL, size)


def image(doc, path, width_cm, caption=None, space_after=8):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Cm(width_cm))
    if caption:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.space_after = Pt(space_after)
        r = cp.add_run(caption)
        _fonts(r, LATIN, EA, size=9, color=GRAY)


def table(doc, rows, widths, header=True, font_size=9, header_fill="DCE6F3",
          align=None, zebra=False, first_col_bold=False, keep=False):
    n_cols = len(rows[0])
    t = doc.add_table(rows=len(rows), cols=n_cols)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tblPr = t._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    mar = OxmlElement("w:tblCellMar")
    for side, val in (("top", 30), ("bottom", 30), ("left", 100), ("right", 100)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.append(mar)

    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.width = Cm(widths[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.05
            p.paragraph_format.first_line_indent = Cm(0)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            if align and align[j] == "c":
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(val))
            is_head = header and i == 0
            _fonts(r, LATIN, EA, size=font_size, bold=is_head or (first_col_bold and j == 0))
            if is_head:
                tcPr = cell._tc.get_or_add_tcPr()
                shd = OxmlElement("w:shd")
                shd.set(qn("w:val"), "clear")
                shd.set(qn("w:color"), "auto")
                shd.set(qn("w:fill"), header_fill)
                tcPr.append(shd)
            elif zebra and i % 2 == 0:
                tcPr = cell._tc.get_or_add_tcPr()
                shd = OxmlElement("w:shd")
                shd.set(qn("w:val"), "clear")
                shd.set(qn("w:color"), "auto")
                shd.set(qn("w:fill"), "F5F7FA")
                tcPr.append(shd)

    if header:
        tr = t.rows[0]._tr
        trPr = tr.get_or_add_trPr()
        th = OxmlElement("w:tblHeader")
        th.set(qn("w:val"), "true")
        trPr.append(th)
    for j, w in enumerate(widths):
        t.columns[j].width = Cm(w)      # w:gridCol — им пользуется и Word, и LibreOffice
        for cell in t.columns[j].cells:
            cell.width = Cm(w)
    if keep:                              # таблица не разрывается и держится с подписью
        for row in t.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True
    cp = doc.add_paragraph()
    cp.paragraph_format.space_after = Pt(2)
    cp.paragraph_format.space_before = Pt(2)
    if keep:
        cp.paragraph_format.keep_with_next = True
    return t


def caption(doc, text, space_after=10):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(space_after)
    r = p.add_run(text)
    _fonts(r, LATIN, EA, size=9, color=GRAY)


def rule(doc, color="B9C4D6", sz=10, space_before=2, space_after=8):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    border(p, "bottom", color=color, sz=sz, space=1)
    return p


def page_break(doc):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(0)
    p.add_run().add_break(WD_BREAK.PAGE)


def spacer(doc, pt=10):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(pt)
    return p


def image_grid(doc, items, cols=2, width_cm=7.4, font_size=8.6):
    """items: [(path, подпись)] — сетка без видимых границ."""
    n_rows = (len(items) + cols - 1) // cols
    t = doc.add_table(rows=n_rows, cols=cols)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for idx, (path, cap) in enumerate(items):
        cell = t.cell(idx // cols, idx % cols)
        cell.width = Cm(width_cm + 1.2)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(1)
        p.add_run().add_picture(path, width=Cm(width_cm))
        cp = cell.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.space_after = Pt(4)
        r = cp.add_run(cap)
        _fonts(r, LATIN, EA, size=font_size, color=GRAY)
    for j in range(cols):
        for cell in t.columns[j].cells:
            cell.width = Cm(width_cm + 1.2)
    cp = doc.add_paragraph()
    cp.paragraph_format.space_after = Pt(2)
    return t
