"""Rewrite the IEEE LaTeX source into LaTeX that pandoc converts faithfully to Word."""
import re, sys
src, aux, out = sys.argv[1:4]
s = open(src).read()
labels = {}
for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{(.*?)\}\{\d+\}", open(aux).read()):
    labels[m.group(1)] = re.sub(r"\\mbox\s*\{([^}]*)\}", r"\1", m.group(2))

def arg(t, i):
    """Return (content, end) of the brace group starting at t[i] == '{'."""
    d = 0
    for j in range(i, len(t)):
        if t[j] == '{': d += 1
        elif t[j] == '}':
            d -= 1
            if d == 0: return t[i + 1:j], j + 1
    raise ValueError

def sub_macro(t, name, fn):
    out, i = [], 0
    while True:
        k = t.find('\\' + name + '{', i)
        if k < 0: out.append(t[i:]); return ''.join(out)
        a, e = arg(t, k + len(name) + 1)
        out.append(t[i:k]); out.append(fn(a)); i = e

body = s[s.index('\\begin{document}') + len('\\begin{document}'):s.index('\\end{document}')]
title, _ = arg(body, body.index('\\title{') + 6)
body = body[body.index('\\maketitle') + len('\\maketitle'):]

# abstract and index terms as run-in paragraphs
body = re.sub(r"\\begin\{abstract\}\s*(.*?)\\end\{abstract\}", r"\\textbf{\\textit{Abstract}---\1}", body, flags=re.S)
body = re.sub(r"\\begin\{IEEEkeywords\}\s*(.*?)\\end\{IEEEkeywords\}", r"\\textbf{\\textit{Index Terms}---\1}", body, flags=re.S)

# IEEE section numbering (Roman / letters)
roman = ['I','II','III','IV','V','VI','VII','VIII','IX','X','XI','XII']
sec = [0, 0]
def secrep(m):
    kind, star, t = m.group(1), m.group(2), m.group(3)
    if star: return f"\\{kind}*{{{t}}}"
    if kind == 'section':
        sec[0] += 1; sec[1] = 0; return f"\\section*{{{roman[sec[0]-1]}. {t}}}"
    sec[1] += 1; return f"\\subsection*{{{chr(64+sec[1])}. {t}}}"
body = re.sub(r"\\(section|subsection)(\*?)\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", secrep, body)

# equations: inline the number
def eqrep(m):
    inner = m.group(1); lab = re.search(r"\\label\{([^}]*)\}", inner)
    inner = re.sub(r"\\label\{[^}]*\}", "", inner).strip()
    num = labels.get(lab.group(1), '?') if lab else ''
    return f"\\[ {inner} \\qquad ({num}) \\]"
body = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", eqrep, body, flags=re.S)

# float captions get IEEE prefixes
def floatrep(m):
    env, t = m.group(1), m.group(2)
    lab = re.search(r"\\label\{([^}]*)\}", t); num = labels.get(lab.group(1), '?') if lab else '?'
    k = t.index('\\caption{'); cap, e = arg(t, k + 8)
    pre = f"Fig. {num}. " if env == 'figure' else f"TABLE {num}: "
    return f"\\begin{{{env}}}" + t[:k] + "\\caption{" + pre + cap + "}" + t[e:] + f"\\end{{{env}}}"
body = re.sub(r"\\begin\{(figure|table)\}(?:\[[^\]]*\])?(.*?)\\end\{\1\}", floatrep, body, flags=re.S)

# algorithms -> caption + numbered steps
def algrep(m):
    t = m.group(1)
    lab = re.search(r"\\label\{([^}]*)\}", t); num = labels.get(lab.group(1), '?')
    cap, _ = arg(t, t.index('\\caption{') + 8)
    code = t[t.index('\\begin{algorithmic}'):t.index('\\end{algorithmic}')].split('\n')[1:]
    items, depth = [], 0
    for line in code:
        line = line.strip()
        if not line: continue
        line = sub_macro(line, 'If', lambda a: f"\\textbf{{if}} {a} \\textbf{{then}}")
        line = sub_macro(line, 'For', lambda a: f"\\textbf{{for}} {a} \\textbf{{do}}")
        line = sub_macro(line, 'Until', lambda a: f"\\textbf{{until}} {a}")
        line = line.replace('\\State ', '').replace('\\Return', '\\textbf{return}')
        line = line.replace('\\Repeat', '\\textbf{repeat}').replace('\\EndFor', '\\textbf{end for}')
        closes = line.startswith('\\EndIf') or line.startswith('\\textbf{end') or line.startswith('\\textbf{until}')
        line = line.replace('\\EndIf', '\\textbf{end if}')
        if closes: depth = max(0, depth - 1)
        items.append('~' * (4 * depth) + line)
        opens = (line.endswith('\\textbf{then}') or line.endswith('\\textbf{do}') or line == '\\textbf{repeat}')
        if opens: depth += 1
    lst = '\n'.join(f"\\item {x}" for x in items)
    return f"\n\n\\noindent\\textbf{{Algorithm {num}:}} {cap}\n\\begin{{enumerate}}\n{lst}\n\\end{{enumerate}}\n\n"
body = re.sub(r"\\begin\{algorithm\}(?:\[[^\]]*\])?(.*?)\\end\{algorithm\}", algrep, body, flags=re.S)

body = re.sub(r"\\begin\{IEEEproof\}(.*?)\\end\{IEEEproof\}", r"\\textit{Proof:} \1 $\\blacksquare$", body, flags=re.S)
body = sub_macro(body, 'ref', lambda a: labels.get(a, '?'))
body = sub_macro(body, 'eqref', lambda a: '(' + labels.get(a, '?') + ')')
body = re.sub(r"\\multirow\{\d+\}\{\*\}\{([^}]*)\}", r"\1", body)
body = body.replace('\\FloatBarrier', '').replace('\\lVert', '\\|').replace('\\rVert', '\\|').replace('\\tfrac', '\\frac')
body = re.sub(r"\\bibliographystyle\{[^}]*\}\s*\\bibliography\{[^}]*\}", r"\\section*{References}", body)
body = re.sub(r"\\includegraphics\[[^\]]*\]\{(fig_[a-z_]+)\.(pdf|png)\}", r"\\includegraphics[width=3.4in]{fig/\1.png}", body)

pre = ("\\documentclass{article}\n\\usepackage{amsmath,amssymb}\n\\usepackage{graphicx}\n\\usepackage{booktabs}\n"
       "\\newtheorem{proposition}{Proposition}\n")
open(out, 'w').write(pre + f"\\title{{{title}}}\n\\begin{{document}}\n\\maketitle\n" + body + "\\end{document}\n")
print("labels:", len(labels), "sections:", sec[0])
