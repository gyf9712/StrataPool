#!/usr/bin/env python
r"""Convert the Markdown drafts in paper/sections/ to LaTeX fragments in paper/latex/sections/ (elsarticle project).

Handles: headings (section numbers dropped), display math ($$ ... $$ blocks, \tag{n} -> equation with label eq:n), inline math,
**bold**, *italic*, `code`, [@a; @b] -> \citep{a,b}, bullet and numbered lists (nested by two-space indentation), pipe tables
(a preceding bold "Table N." paragraph becomes the caption), block quotes, special characters and common Unicode symbols
outside math. Run: python md2tex.py
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "sections")
DST = os.path.join(HERE, "sections")
BS = "\\"
UNI = {"−": "$-$", "→": "$" + BS + "rightarrow$", "×": "$" + BS + "times$", "≤": "$" + BS + "leq$", "≥": "$" + BS + "geq$",
       "²": "$^{2}$", "†": BS + "textsuperscript{" + BS + "dag}", "–": "--", "—": "---", "Δ": "$" + BS + "Delta$",
       "≈": "$" + BS + "approx$", "µ": "$" + BS + "mu$", "‘": "`", "’": "'", "“": "``", "”": "''", "✓": BS + "checkmark{}",
       "±": "$" + BS + "pm$", "…": BS + "ldots{}"}


def text(s):
    """Escape a plain-text run (no math)."""
    s = s.replace(BS, "@@BS@@")
    for a, b in (("&", BS + "&"), ("%", BS + "%"), ("#", BS + "#"), ("_", BS + "_"), ("{", BS + "{"), ("}", BS + "}")):
        s = s.replace(a, b)
    s = s.replace("@@BS@@", BS + "textbackslash{}")
    s = re.sub(r'"([^"]+)"', lambda m: "``" + m.group(1) + "''", s)
    for a, b in UNI.items():
        s = s.replace(a, b)
    return s


def inline(s):
    """Convert one line of inline Markdown, keeping $...$ untouched."""
    parts = re.split(r"(\$[^$]+\$)", s)
    out = []
    for p in parts:
        if len(p) > 1 and p.startswith("$") and p.endswith("$"):
            out.append(p)
            continue
        keep = {}

        def cite(m):
            keys = [k.strip().lstrip("@") for k in m.group(1).split(";")]
            tok = "ZZTOK%dZZ" % len(keep)
            keep[tok] = BS + "citep{" + ",".join(keys) + "}"
            return tok

        def code(m):
            tok = "ZZTOK%dZZ" % len(keep)
            keep[tok] = BS + "texttt{" + text(m.group(1)) + "}"
            return tok
        p = re.sub(r"\[(@[^\]]+)\]", cite, p)
        p = re.sub(r"`([^`]+)`", code, p)
        p = text(p)
        p = re.sub(r"\*\*([^*]+)\*\*", lambda m: BS + "textbf{" + m.group(1) + "}", p)
        p = re.sub(r"(?<![*\w])\*([^*]+)\*(?![*\w])", lambda m: BS + "emph{" + m.group(1) + "}", p)
        for tok, v in keep.items():
            p = p.replace(tok, v)
        out.append(p)
    return "".join(out)


NUMERIC = re.compile(r"^[\s\d.,+\-−–—/*%✓\[\]→()]*$")


def _protect(c):
    """Keep bracketed intervals such as [-.02, +.05] on one line."""
    return re.sub(r"\[([^\]@]*)\]", lambda m: "[" + m.group(1).replace(", ", ",~") + "]", c)


def _stack(parts, align="l"):
    """Several lines in one cell (nested tabular); \\relax stops a following [ being read as a spacing argument."""
    if len(parts) == 1:
        return parts[0]
    return (BS + "begin{tabular}[t]{@{}" + align + "@{}}" + (BS + BS + BS + "relax ").join(parts) + BS + "end{tabular}")


def _wrap_words(s, width):
    lines, cur = [], ""
    for w in s.split():
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + ([cur] if cur else [])


def tabular(lines):
    """A pipe table as LaTeX lines, without a float. Numeric columns keep their natural width (a value and its interval
    are stacked, long headers are broken over lines); text columns wrap in tabularx X columns that share the remaining
    width. A table without text columns is set at natural width and shrunk only if it exceeds the text width."""
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines]
    head, body = rows[0], [(r + [""] * len(rows[0]))[:len(rows[0])] for r in rows[2:]]
    ncol = len(head)
    cols = [[r[k] for r in body] for k in range(ncol)]
    numeric = [all(NUMERIC.match(c) for c in col) for col in cols]
    tick = [all(len(c) <= 2 for c in col) for col in cols]

    def parts(c, k):
        return c.split(" [", 1)[0:1] + ["[" + c.split(" [", 1)[1]] if numeric[k] and " [" in c else [c]

    body_w = [max([len(p) for c in cols[k] for p in parts(c, k)] or [0]) for k in range(ncol)]
    head_word = [max([len(t) for t in head[k].split()] or [0]) for k in range(ncol)]
    SHORT = 16
    # Text columns wrap when long; numeric columns wrap only when they list several values ("a / b / c") and are long.
    wrap = [k for k in range(ncol)
            if (not numeric[k] and max(body_w[k], len(head[k])) > SHORT)
            or (numeric[k] and body_w[k] > 14 and any(" / " in c for c in cols[k]))]
    need = {k: max(min(body_w[k], 60), head_word[k] + 2) for k in wrap}
    spec, heads = "", []
    for k in range(ncol):
        if k in wrap:
            spec += (">{" + BS + "raggedright" + BS + "arraybackslash" + BS + "hspace{0pt}" + BS + "hsize=%.3f" % (len(wrap) * need[k] / sum(need.values()))
                     + BS + "hsize}X")
            heads.append(inline(head[k]))
        else:
            al = "c" if tick[k] else "l"
            spec += al
            hl = _wrap_words(head[k], max(body_w[k], head_word[k])) if head[k] else [""]
            heads.append(_stack([inline(h) for h in hl], al))
    size = BS + ("footnotesize" if ncol <= 5 else "scriptsize")
    out = ["{" + size + BS + "setlength{" + BS + "tabcolsep}{" + ("4.5pt" if ncol <= 5 else "3pt") + "}" + BS + "renewcommand{" + BS + "arraystretch}{1.12}"]
    if wrap:
        out.append(BS + "begin{tabularx}{" + BS + "linewidth}{" + spec + "}")
    else:
        out += [BS + "begin{adjustbox}{max width=" + BS + "linewidth}", BS + "begin{tabular}{" + spec + "}"]
    out += [BS + "toprule", " & ".join(heads) + " " + BS + BS, BS + "midrule"]  # plain headers, as in tables/*.tex
    for r in body:
        cells = [_stack([inline(_protect(p)) for p in parts(c, k)], "c" if tick[k] else "l") for k, c in enumerate(r)]
        out.append(" & ".join(cells) + " " + BS + BS)
    out.append(BS + "bottomrule")
    out += [BS + "end{tabularx}"] if wrap else [BS + "end{tabular}", BS + "end{adjustbox}"]
    out.append("}")
    return out


def table(lines, caption=None):
    """An uncaptioned pipe table in running text: set in place, not floated."""
    return [BS + "begin{center}"] + tabular(lines) + [BS + "end{center}"]


def convert_tables(md):
    """tables.md -> (main-text tables, supplementary tables). Each block opened by a bold "Table N." or
    "Supplementary Table SN." line becomes one float: caption, then italic sub-headings, pipe tables and notes in order.
    Supplementary tables are numbered S1, S2, ... and sorted by that number."""
    blocks = re.split(r"\n(?=\*\*(?:Supplementary )?Table )", md)
    main_out, supp = ["% Generated from paper/sections/tables.md by md2tex.py."], []
    for b in blocks:
        m = re.match(r"\*\*(Supplementary )?Table (S?\d+)\.\s*(.+?)\*\*\s*\n(.*)", b.strip(), re.S)
        if not m:
            continue
        is_supp, num, title, rest = bool(m.group(1)), m.group(2), m.group(3).strip(), m.group(4)
        env = [BS + "begin{table}[!htbp]", BS + "centering"]
        if is_supp:
            env.append(BS + "renewcommand{" + BS + "thetable}{" + num + "}")
        env += [BS + "caption{" + inline(title) + "}" + BS + "label{tab:" + num + "}", BS + "vspace{-2pt}"]
        lines = rest.splitlines()
        i = 0
        while i < len(lines):
            l = lines[i]
            if l.startswith("|"):
                tl = []
                while i < len(lines) and lines[i].startswith("|"):
                    tl.append(lines[i])
                    i += 1
                env += tabular(tl) + [BS + "par" + BS + "smallskip"]
                continue
            if l.strip():
                para = [l.strip()]
                while i + 1 < len(lines) and lines[i + 1].strip() and not lines[i + 1].startswith("|"):
                    i += 1
                    para.append(lines[i].strip())
                txt = " ".join(para)
                if re.fullmatch(r"\*[^*]+\*", txt):  # sub-heading of a part of the table
                    env.append("{" + BS + "footnotesize" + BS + "itshape " + inline(txt[1:-1]) + BS + "par}" + BS + "smallskip")
                else:  # note
                    env.append("{" + BS + "footnotesize " + inline(txt) + BS + "par}" + BS + "medskip")
            i += 1
        env += [BS + "end{table}", ""]
        if is_supp:
            supp.append((int(num[1:]), env))
        else:
            main_out += env
    supp_out = ["% Generated from paper/sections/tables.md by md2tex.py."]
    for _, env in sorted(supp, key=lambda t: t[0]):
        supp_out += env
    return "\n".join(main_out) + "\n", "\n".join(supp_out) + "\n"


def convert(md):
    lines = md.splitlines()
    out, stack = [], []
    i = 0

    def close_lists(level=0):
        while len(stack) > level:
            out.append(BS + "end{" + stack.pop() + "}")
    while i < len(lines):
        l = lines[i]
        if l.strip() == "$$":
            close_lists()
            body = []
            i += 1
            while lines[i].strip() != "$$":
                body.append(lines[i])
                i += 1
            eq = "\n".join(body).strip()
            m = re.search(r"\\tag\{(\d+)\}", eq)
            eq = re.sub(r"\\tag\{\d+\}", "", eq).rstrip().rstrip(",").rstrip()
            lab = (BS + "label{eq:" + m.group(1) + "}") if m else ""
            env = "equation" if m else "equation*"; out += [BS + "begin{" + env + "}", eq + lab, BS + "end{" + env + "}"]
            i += 1
            continue
        if l.startswith("|"):
            close_lists()
            tl = []
            while i < len(lines) and lines[i].startswith("|"):
                tl.append(lines[i])
                i += 1
            cap = None
            j = len(out) - 1
            while j >= 0 and not out[j].strip():
                j -= 1
            if j >= 0 and out[j].startswith(BS + "textbf{Table"):
                cap = out.pop(j)
            out += table(tl, cap)
            continue
        h = re.match(r"^(#{1,3})\s+(.*)", l)
        if h:
            close_lists()
            title = re.sub(r"^\d+(\.\d+)*\.?\s+", "", h.group(2))
            cmd = {1: "section", 2: "subsection", 3: "subsubsection"}[len(h.group(1))]
            out.append(BS + cmd + "{" + inline(title) + "}")
            i += 1
            continue
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", l)
        if m:
            level = len(m.group(1)) // 2 + 1
            env = "itemize" if m.group(2) in ("-", "*") else "enumerate"
            while len(stack) > level:
                out.append(BS + "end{" + stack.pop() + "}")
            if len(stack) < level:
                out.append(BS + "begin{" + env + "}")
                stack.append(env)
            out.append(BS + "item " + inline(m.group(3)))
            i += 1
            continue
        if l.startswith(">"):
            close_lists()
            out += [BS + "begin{quote}", inline(l.lstrip("> ").strip()), BS + "end{quote}"]
            i += 1
            continue
        if not l.strip():
            close_lists()
            out.append("")
            i += 1
            continue
        if stack and l.startswith("  "):
            out[-1] += " " + inline(l.strip())
            i += 1
            continue
        close_lists()
        out.append(inline(l))
        i += 1
    close_lists()
    return "\n".join(out) + "\n"


def main():
    os.makedirs(DST, exist_ok=True)
    for name in ("introduction", "related_work", "methods", "results", "discussion", "tables", "supp_methods"):
        with open(os.path.join(SRC, name + ".md"), encoding="utf-8") as f:
            md = f.read()
        if name == "tables":
            tex, supp = convert_tables(md)
            with open(os.path.join(DST, "supp_tables.tex"), "w", encoding="utf-8") as f:
                f.write(supp)
        else:
            tex = convert(md)
        with open(os.path.join(DST, name + ".tex"), "w", encoding="utf-8") as f:
            f.write("% Generated from paper/sections/" + name + ".md by md2tex.py; edit the Markdown and regenerate.\n" + tex)
        print(name, "->", len(tex), "chars")
    figures()


FIGS = {1: "fig1_schematic", 2: "fig2_benchmark", 3: "fig3_decomposition", 4: "fig4_interpretability", 5: "fig5_breast", 6: "fig6_rna"}


def figures():
    """Figure environments from captions.md. The image is included only when figures/<name>.pdf exists and the figure is
    listed in READY below; otherwise a framed placeholder keeps the caption and label in place."""
    READY = {"1", "2", "3", "4", "5", "6", "S1", "S2", "S3"}  # figures whose artwork is final
    SUPP = {"S1": "figS1_gain", "S2": "figS3_readout_encoder", "S3": "figS2_geometry"}
    with open(os.path.join(SRC, "captions.md"), encoding="utf-8") as f:
        md = f.read()
    blocks = re.split(r"\n(?=\*\*(?:Supplementary )?Figure )", md)
    main_out = ["% Generated from paper/sections/captions.md by md2tex.py."]
    supp_out = ["% Generated from paper/sections/captions.md by md2tex.py.", BS + "setcounter{figure}{0}",
                BS + "renewcommand{" + BS + "thefigure}{S" + BS + "arabic{figure}}"]
    for b in blocks:
        m = re.match(r"\*\*(Supplementary )?Figure (S?\d+)\. ([^*]+)\*\*\s*(.*)", b.strip(), re.S)
        if not m:
            continue
        supp, n, title, rest = bool(m.group(1)), m.group(2), m.group(3).strip(), m.group(4)
        body = " ".join(inline(x.strip().lstrip("- ")) for x in rest.splitlines() if x.strip())
        name = SUPP[n] if supp else FIGS[int(n)]
        # Leave room for the caption (footnotesize): about 112 characters per line of 12 pt on a text block of about 650 pt.
        cap_lines = -(-len(title + " " + rest) // 112)
        height = "%.2f" % max(0.5, min(0.88, 1 - (cap_lines * 12 + 40) / 650)) + BS + "textheight"
        art = (BS + "includegraphics[width=" + BS + "textwidth,height=" + height + ",keepaspectratio]{figures/" + name + ".pdf}") if n in READY else \
              (BS + "fbox{" + BS + "parbox[c][4cm][c]{0.9" + BS + "textwidth}{" + BS + "centering Figure " + n + " pending}}")
        env = [BS + "begin{figure*}[!p]", BS + "centering", BS + "footnotesize", art,
               BS + "caption{" + BS + "textbf{" + inline(title) + "} " + body + "}", BS + "label{fig:" + n + "}", BS + "end{figure*}", ""]
        (supp_out if supp else main_out).extend(env)
    for fname, lines in (("figures.tex", main_out), ("supp_figures.tex", supp_out)):
        with open(os.path.join(DST, fname), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    print("figures ->", len(main_out), "lines; supplementary ->", len(supp_out), "lines")


if __name__ == "__main__":
    main()
