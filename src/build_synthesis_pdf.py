"""Convert docs/research_synthesis_report.md to a clean academic PDF via pdflatex."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def _format_code_span(code: str) -> str:
    # Escape braces and special TeX characters FIRST, then insert \allowbreak{}
    s = (
        code.replace("\\", "@@BSLASH@@")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
        .replace("~", r"\textasciitilde{}")
        .replace("^", r"\textasciicircum{}")
        .replace("_", r"\_\allowbreak{}")
        .replace("/", r"/\allowbreak{}")
        .replace("→", r"$\to$")
        .replace("↔", r"$\leftrightarrow$")
        .replace("±", r"$\pm$")
        .replace("≥", r"$\ge$")
        .replace("≠", r"$\ne$")
        .replace("@@BSLASH@@", r"\textbackslash{}")
    )
    return r"\texttt{\small " + s + "}"


def _format_math_span(math: str) -> str:
    m = (
        math.replace("±", r"\pm ")
        .replace("≥", r"\ge ")
        .replace("≠", r"\ne ")
        .replace("→", r"\to ")
        .replace("↔", r"\leftrightarrow ")
    )
    return f"${m}$"


def escape_tex(s: str) -> str:
    """Safely convert Markdown inline syntax (code, math, URLs, bold, italic, escaped *) to LaTeX."""
    tokens: dict[str, str] = {}

    def stash(val: str) -> str:
        key = f"ZZTOK{len(tokens)}ZZ"
        tokens[key] = val
        return key

    # 1. Stash inline code `...`
    s = re.sub(r"`([^`]+)`", lambda m: stash(_format_code_span(m.group(1))), s)
    # 2. Stash inline math $...$
    s = re.sub(r"\$([^$]+)\$", lambda m: stash(_format_math_span(m.group(1))), s)
    # 3. Stash angle-bracket URLs <https://...>
    s = re.sub(r"<(https?://[^>]+)>", lambda m: stash(r"\url{" + m.group(1) + "}"), s)
    # 4. Stash escaped markdown asterisks \* so they render as literal * and don't confuse italic parser
    s = s.replace(r"\*", stash(r"*"))

    # 5. Parse bold **...** and italic *...* BEFORE TeX escaping (works cleanly across stashed code/math tokens!)
    def _bf(m: re.Match) -> str:
        inner = _escape_plain(m.group(1))
        return stash(r"\textbf{" + inner + "}")

    def _it(m: re.Match) -> str:
        inner = _escape_plain(m.group(1))
        return stash(r"\textit{" + inner + "}")

    # Handle italic inside bold or bold inside italic gracefully via two passes
    s = re.sub(r"\*\*(.+?)\*\*", _bf, s)
    s = re.sub(r"\*([^*]+?)\*", _it, s)

    # 6. Escape remaining plain text
    s = _escape_plain(s)

    # 7. Restore stashed tokens (reverse order in case of nesting)
    for _ in range(3):
        changed = False
        for k, v in tokens.items():
            if k in s:
                s = s.replace(k, v)
                changed = True
        if not changed:
            break
    return s


def _escape_plain(p: str) -> str:
    p = (
        p.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
        .replace("_", r"\_")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("~", r"\textasciitilde{}")
        .replace("^", r"\textasciicircum{}")
    )
    p = (
        p.replace("—", "---")
        .replace("–", "--")
        .replace("±", r"$\pm$")
        .replace("≥", r"$\ge$")
        .replace("≠", r"$\ne$")
        .replace("→", r"$\to$")
        .replace("↔", r"$\leftrightarrow$")
        .replace("ö", r'\"o')
    )
    return p


def md_to_latex(md_text: str, docs_dir: Path) -> str:
    lines = md_text.splitlines()
    body: list[str] = []
    i = 0
    in_itemize = False
    in_enum = False
    in_references = False

    def close_lists():
        nonlocal in_itemize, in_enum
        if in_itemize:
            body.append(r"\end{itemize}")
            in_itemize = False
        if in_enum:
            body.append(r"\end{enumerate}")
            in_enum = False

    title = "From Hazard Recognition to Safe Action: Discovering the Causal Mechanisms of Safety Behavior in Language Models"
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if i == 0 and stripped.startswith("# "):
            title = stripped[2:].strip()
            i += 1
            continue

        if stripped == "---":
            close_lists()
            body.append(r"\vspace{3pt}\hrule\vspace{5pt}")
            i += 1
            continue

        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            close_lists()
            eq = stripped[2:-2].strip()
            body.append(r"\[" + eq + r"\]")
            i += 1
            continue

        img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_m:
            close_lists()
            cap = escape_tex(img_m.group(1))
            img_path = (docs_dir / img_m.group(2)).resolve()
            body.append(r"\begin{figure}[htbp]\centering")
            body.append(rf"\includegraphics[width=0.95\linewidth]{{{img_path}}}")
            body.append(rf"\caption{{{cap}}}")
            body.append(r"\end{figure}")
            i += 1
            continue

        if stripped.startswith("### "):
            close_lists()
            body.append(r"\subsection*{" + escape_tex(stripped[4:]) + "}")
            i += 1
            continue
        if stripped.startswith("## "):
            close_lists()
            sec_title = stripped[3:].strip()
            body.append(r"\section*{" + escape_tex(sec_title) + "}")
            if sec_title.lower() == "references":
                in_references = True
                body.append(r"{\small")
            i += 1
            continue

        if stripped.startswith("> "):
            close_lists()
            quote_lines = []
            while i < len(lines) and lines[i].strip().startswith("> "):
                quote_lines.append(lines[i].strip()[2:])
                i += 1
            body.append(r"\begin{quote}\small " + escape_tex(" ".join(quote_lines)) + r"\end{quote}")
            continue

        # Markdown table
        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|") and "---" in lines[i + 1]:
            close_lists()
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            header = [c.strip() for c in tbl_lines[0].strip("|").split("|")]
            data_rows = [[c.strip() for c in r.strip("|").split("|")] for r in tbl_lines[2:]]
            ncols = len(header)
            col_spec = " ".join([r">{\raggedright\arraybackslash}X"] * ncols)
            body.append(r"\nopagebreak[4]\begin{center}\scriptsize")
            body.append(rf"\begin{{tabularx}}{{\linewidth}}{{{col_spec}}}")
            body.append(r"\toprule")
            body.append(" & ".join(r"\textbf{" + escape_tex(h) + "}" for h in header) + r" \\")
            body.append(r"\midrule")
            for dr in data_rows:
                dr = (dr + [""] * ncols)[:ncols]
                body.append(" & ".join(escape_tex(c) for c in dr) + r" \\")
            body.append(r"\bottomrule")
            body.append(r"\end{tabularx}")
            body.append(r"\end{center}\vspace{3pt}")
            continue

        # Bullets
        if stripped.startswith("- "):
            if in_enum:
                body.append(r"\end{enumerate}")
                in_enum = False
            if not in_itemize:
                sep = "1pt" if in_references else "2pt"
                body.append(rf"\begin{{itemize}}\setlength{{\itemsep}}{{{sep}}}")
                in_itemize = True
            body.append(r"\item " + escape_tex(stripped[2:]))
            i += 1
            continue

        enum_m = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if enum_m:
            if in_itemize:
                body.append(r"\end{itemize}")
                in_itemize = False
            if not in_enum:
                body.append(r"\begin{enumerate}\setlength{\itemsep}{2pt}")
                in_enum = True
            body.append(r"\item " + escape_tex(enum_m.group(2)))
            i += 1
            continue

        if not stripped:
            close_lists()
            body.append("")
            i += 1
            continue

        close_lists()
        # Keep Table X. headings attached to the table below them
        if stripped.startswith("**Table "):
            body.append(r"\needspace{6\baselineskip}\noindent " + escape_tex(stripped) + r"\nopagebreak[4]")
        elif line.endswith("  "):
            body.append(r"\noindent " + escape_tex(stripped) + r"\\")
        else:
            body.append(escape_tex(stripped))
        i += 1

    close_lists()
    if in_references:
        body.append(r"}")

    preamble = r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=0.72in]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{array}
\usepackage{needspace}
\usepackage{xcolor}
\usepackage[hidelinks]{hyperref}
\usepackage{parskip}
\setlength{\parskip}{3.5pt}
\sloppy
\title{\textbf{""" + escape_tex(title) + r"""}}
\author{Independent Research Synthesis Portfolio\\Repository: \texttt{BrianHadianSTEI23/knowing-but-not-saying}}
\date{December 6, 2026}
\begin{document}
\maketitle
"""
    return preamble + "\n".join(body) + "\n\\end{document}\n"


def main() -> None:
    docs_dir = Path("docs").resolve()
    md_path = docs_dir / "research_synthesis_report.md"
    pdf_out = docs_dir / "research_synthesis_report.pdf"

    tex_src = md_to_latex(md_path.read_text(encoding="utf-8"), docs_dir)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        tex_file = tmp / "report.tex"
        tex_file.write_text(tex_src, encoding="utf-8")
        for run_idx in range(2):
            proc = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "report.tex"],
                cwd=tmp,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0 and run_idx == 1:
                lines_out = proc.stdout.splitlines()
                for idx_l, l in enumerate(lines_out):
                    if l.startswith("!"):
                        print("\n".join(lines_out[max(0, idx_l - 1):idx_l + 4]))
                raise RuntimeError("pdflatex failed")
        built_pdf = tmp / "report.pdf"
        assert built_pdf.exists(), "PDF was not generated"
        shutil.copy2(built_pdf, pdf_out)
        print(f"Built {pdf_out} ({pdf_out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
