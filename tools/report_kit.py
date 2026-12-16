# -*- coding: utf-8 -*-
"""Оформление отчёта по курсовой работе (ГОСТ-подобный стиль).

Times New Roman 14 пт, полуторный интервал, абзацный отступ 1,25 см,
выравнивание по ширине, поля 3/1,5/2/2 см.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (ROOT, HERE):
    if path not in sys.path:
        sys.path.insert(0, path)

import docx_kit as K
from docx.shared import Cm, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

BODY = 14
INDENT = Cm(1.25)
LINE = 1.5
K.EA = "Times New Roman"
K.LATIN = "Times New Roman"
K.EA_H = "Times New Roman"


def new_doc():
    doc = K.new_document()
    sec = doc.sections[0]
    sec.left_margin, sec.right_margin = Cm(3.0), Cm(1.5)
    sec.top_margin, sec.bottom_margin = Cm(2.0), Cm(2.0)

    st = doc.styles["Normal"]
    st.font.size = Pt(BODY)
    st.font.name = "Times New Roman"
    pf = st.paragraph_format
    pf.line_spacing = LINE
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.first_line_indent = INDENT
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for name, size in (("Heading 1", 16), ("Heading 2", 15), ("Heading 3", 14)):
        s = doc.styles[name]
        s.font.size = Pt(size)
        s.font.bold = True
        s.font.color.rgb = K.RGBColor(0x1A, 0x1A, 0x1A)
        s.font.name = "Times New Roman"
        s.paragraph_format.space_before = Pt(16 if name == "Heading 1" else 12)
        s.paragraph_format.space_after = Pt(10)
        s.paragraph_format.line_spacing = LINE
        s.paragraph_format.first_line_indent = Cm(0)
        s.paragraph_format.keep_with_next = True
        s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return doc


def p(doc, text="", size=BODY, bold=False, italic=False, color=None, align=None,
      indent=True, before=0, after=0, line=LINE, keep=False):
    para = K.para(doc, text, size=size, bold=bold, italic=italic, color=color,
                  align=align, indent=False, space_before=before, space_after=after,
                  line=line, keep=keep)
    if indent:
        para.paragraph_format.first_line_indent = INDENT
    return para


def rich(doc, parts, size=BODY, indent=True, after=0, line=LINE):
    para = K.rich(doc, parts, size=size, indent=False, space_after=after, line=line)
    if indent:
        para.paragraph_format.first_line_indent = INDENT
    return para


def bullets(doc, items, size=BODY, after=0):
    for it in items:
        para = doc.add_paragraph(style="List Bullet")
        pf = para.paragraph_format
        pf.space_after = Pt(after)
        pf.line_spacing = LINE
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = para.add_run(it)
        K._fonts(r, K.LATIN, K.EA, size=size)


def h1(doc, text):
    return doc.add_heading(text, level=1)


def numbered(doc, items, size=BODY, after=2):
    for i, it in enumerate(items, 1):
        para = doc.add_paragraph()
        pf = para.paragraph_format
        pf.left_indent = Cm(1.25)
        pf.first_line_indent = Cm(-0.4)
        pf.space_after = Pt(after)
        pf.line_spacing = LINE
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = para.add_run(f"{i}. {it}")
        K._fonts(r, K.LATIN, K.EA, size=size)


def h2(doc, text):
    return doc.add_heading(text, level=2)


def h3(doc, text):
    return doc.add_heading(text, level=3)


def code(doc, text, size=None):
    return K.code_block(doc, text, size=size)


def output(doc, text, size=None):
    return K.output_block(doc, text, size=size)


def table(doc, rows, widths, header=True, font_size=9.5, align=None, keep=True):
    return K.table(doc, rows, widths=widths, header=header, font_size=font_size,
                   align=align, keep=keep)


def caption(doc, text, after=8):
    return K.caption(doc, text, space_after=after)


def figure(doc, path, width_cm, caption_text):
    K.image(doc, path, width_cm, caption_text, space_after=10)


def page_break(doc):
    K.page_break(doc)


def spacer(doc, pt=12):
    K.spacer(doc, pt)
