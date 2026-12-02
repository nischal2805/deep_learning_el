"""Build an IEEE-conference-styled .docx from the prepared LaTeX via pandoc + python-docx."""
import subprocess, sys, copy
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

conv, bib, csl, out = sys.argv[1:5]
subprocess.run(["pandoc", "-o", "ref.docx", "--print-default-data-file", "reference.docx"], check=True,
               stdout=open("ref.docx", "wb")) if False else open("ref.docx", "wb").write(
    subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"], capture_output=True, check=True).stdout)

# ---- reference styles
ref = Document("ref.docx")
def style(name, size=10, bold=None, italic=None, align=None, before=0, after=0, smallcaps=None, indent=None):
    st = next(x for x in ref.styles if x.name == name)
    f = st.font; f.name = "Times New Roman"; f.size = Pt(size); f.color.rgb = RGBColor(0, 0, 0)
    rpr = st.element.get_or_add_rPr(); fonts = rpr.find(qn('w:rFonts'))
    if fonts is None: fonts = OxmlElement('w:rFonts'); rpr.append(fonts)
    for a in ('w:ascii', 'w:hAnsi', 'w:cs', 'w:eastAsia'): fonts.set(qn(a), "Times New Roman")
    for a in ('w:asciiTheme', 'w:hAnsiTheme', 'w:cstheme', 'w:eastAsiaTheme'):
        if fonts.get(qn(a)) is not None: del fonts.attrib[qn(a)]
    if bold is not None: f.bold = bold
    if italic is not None: f.italic = italic
    if smallcaps is not None: f.small_caps = smallcaps
    pf = st.paragraph_format; pf.space_before = Pt(before); pf.space_after = Pt(after)
    if align is not None: pf.alignment = align
    if indent is not None: pf.first_line_indent = Inches(indent)
J = WD_ALIGN_PARAGRAPH.JUSTIFY; C = WD_ALIGN_PARAGRAPH.CENTER
for n in ["Normal", "Body Text", "First Paragraph", "Compact"]:
    if n in [s.name for s in ref.styles]: style(n, 10, align=J, after=0, indent=0.14)
style("Title", 24, bold=False, align=C, after=12)
style("Heading 1", 10, bold=False, align=C, before=8, after=4, smallcaps=True)
style("Heading 2", 10, bold=False, italic=True, align=WD_ALIGN_PARAGRAPH.LEFT, before=6, after=3)
for n in ["Image Caption", "Table Caption", "Caption"]:
    if n in [s.name for s in ref.styles]: style(n, 8, italic=False, align=J, before=2, after=8, indent=0)
style("Bibliography", 8, align=J, indent=0)
style("Captioned Figure", 10, align=C, indent=0) if "Captioned Figure" in [s.name for s in ref.styles] else None
for st in ref.styles:
    if st.name in ("Heading 1", "Heading 2"): st.paragraph_format.keep_with_next = True
ref.save("ref.docx")

subprocess.run(["pandoc", conv, "-f", "latex", "-o", "raw.docx", "--citeproc", f"--bibliography={bib}", f"--csl={csl}",
                "--reference-doc=ref.docx"], check=True)

# ---- post-process
d = Document("raw.docx")
body = d.element.body
paras = d.paragraphs
title = next(p for p in paras if p.style.name == "Title")

# author block: borderless 3-column table under the title
authors = [("D Divyashree", "ddivyashree.cs23@rvce.edu.in"), ("Greeshma S", "greeshmas.cs23@rvce.edu.in"),
           ("Dr. Manas M N", "manasmn@rvce.edu.in")]
tbl = d.add_table(rows=1, cols=3); tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
for cell, (name, mail) in zip(tbl.rows[0].cells, authors):
    lines = [(name, 11, False), ("Dept. of Computer Science and Engineering", 10, True), ("RV College of Engineering", 10, True),
             ("Bengaluru, India", 10, False), (mail, 10, False)]
    cell.paragraphs[0].text = ""
    for k, (t, sz, it) in enumerate(lines):
        p = cell.paragraphs[0] if k == 0 else cell.add_paragraph()
        p.alignment = C; p.paragraph_format.first_line_indent = Inches(0); p.paragraph_format.space_after = Pt(0)
        r = p.add_run(t); r.font.size = Pt(sz); r.font.italic = it; r.font.name = "Times New Roman"
title._p.addnext(tbl._tbl)

# section break after the author block: title+authors single column, rest two columns
sp = OxmlElement('w:p'); ppr = OxmlElement('w:pPr')
final = body.find(qn('w:sectPr'))
first = copy.deepcopy(final)
for c in first.findall(qn('w:cols')): first.remove(c)
cols1 = OxmlElement('w:cols'); cols1.set(qn('w:num'), '1'); first.append(cols1)
ppr.append(first); sp.append(ppr); tbl._tbl.addnext(sp)

for sect in [first, final]:
    pg = sect.find(qn('w:pgSz'))
    if pg is None: pg = OxmlElement('w:pgSz'); sect.insert(0, pg)
    pg.set(qn('w:w'), '12240'); pg.set(qn('w:h'), '15840')
    mar = sect.find(qn('w:pgMar'))
    if mar is None: mar = OxmlElement('w:pgMar'); sect.append(mar)
    for k, v in dict(top='1080', bottom='1440', left='900', right='900', header='720', footer='720', gutter='0').items():
        mar.set(qn('w:' + k), v)
for c in final.findall(qn('w:cols')): final.remove(c)
cols2 = OxmlElement('w:cols'); cols2.set(qn('w:num'), '2'); cols2.set(qn('w:space'), '360'); final.append(cols2)
t = OxmlElement('w:type'); t.set(qn('w:val'), 'continuous'); final.insert(0, t)
# the sectPr element order matters: type must come first, cols after pgMar
for sect in [first, final]:
    order = ['type', 'pgSz', 'pgMar', 'cols']
    kids = {k: sect.find(qn('w:' + k)) for k in order}
    for k in order:
        if kids[k] is not None: sect.remove(kids[k])
    for k in reversed(order):
        if kids[k] is not None: sect.insert(0, kids[k])

# abstract / index terms: 9 pt bold, no indent
for p in d.paragraphs:
    txt = p.text
    if txt.startswith("Abstract—") or txt.startswith("Index Terms—"):
        p.paragraph_format.first_line_indent = Inches(0); p.paragraph_format.space_after = Pt(6)
        for r in p.runs: r.font.size = Pt(9)
    if p.style.name in ("Heading 1", "Heading 2"):
        p.paragraph_format.first_line_indent = Inches(0)

# tables: centred, 8 pt, single top/bottom rules
for tb in d.tables[1:]:
    tb.alignment = WD_TABLE_ALIGNMENT.CENTER
    for row in tb.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.first_line_indent = Inches(0)
                for r in p.runs: r.font.size = Pt(8)
# fit every content table to one column (3.4 in = 4896 twips), widths proportional to content
COLW = 4896
for tb in d.tables[1:]:
    n = len(tb.columns)
    lens = [max(4, max((len(c.text) for c in col.cells), default=4)) for col in tb.columns]
    lens = [min(max(L, 12), 30) for L in lens]
    ws = [int(COLW * L / sum(lens)) for L in lens]
    tblPr = tb._tbl.tblPr
    for tag in ('w:tblW', 'w:tblLayout'):
        e = tblPr.find(qn(tag))
        if e is not None: tblPr.remove(e)
    tw = OxmlElement('w:tblW'); tw.set(qn('w:w'), str(COLW)); tw.set(qn('w:type'), 'dxa'); tblPr.append(tw)
    lay = OxmlElement('w:tblLayout'); lay.set(qn('w:type'), 'fixed'); tblPr.append(lay)
    ORDER = ['tblStyle','tblpPr','tblOverlap','bidiVisual','tblStyleRowBandSize','tblStyleColBandSize','tblW','jc',
             'tblCellSpacing','tblInd','tblBorders','shd','tblLayout','tblCellMar','tblLook','tblCaption','tblDescription']
    kids = list(tblPr)
    for k in kids: tblPr.remove(k)
    kids.sort(key=lambda e: ORDER.index(e.tag.split('}')[1]) if e.tag.split('}')[1] in ORDER else 99)
    for k in kids: tblPr.append(k)
    grid = tb._tbl.tblGrid
    for k, gc in enumerate(grid.findall(qn('w:gridCol'))): gc.set(qn('w:w'), str(ws[k]))
    for row in tb.rows:
        for k, cell in enumerate(row.cells[:n]):
            tcPr = cell._tc.get_or_add_tcPr(); e = tcPr.find(qn('w:tcW'))
            if e is None: e = OxmlElement('w:tcW'); tcPr.insert(0, e)
            e.set(qn('w:w'), str(ws[k])); e.set(qn('w:type'), 'dxa')
# images: centred, no indent
for p in d.paragraphs:
    if p._p.findall('.//' + qn('w:drawing')):
        p.alignment = C; p.paragraph_format.first_line_indent = Inches(0)
d.save(out)
print("saved", out)
