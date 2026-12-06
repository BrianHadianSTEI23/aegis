"""Convert docs/research_synthesis_report.md to a clean academic PDF via pdflatex."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def escape_tex(s: str) -> str:
    # Protect inline math $...$ and inline code `...` while escaping plain prose
    parts = re.split(r"(\$[^$]+\$|`[^`]+`)", s)
    out = []
    for p in parts:
        if not p:
            continue
        if p.startswith("$") and p.endswith("$"):
            math = p[1:-1]
            math = math.replace("±", r"\pm ").replace("≥", r"\ge ").replace("≠", r"\ne ").replace("→", r"\to ").replace("↔", r"\leftrightarrow ")
            out.append(f"${math}$")
        elif p.startswith("`") and p.endswith("`"):
            code = p[1:-1]
            code = (
                code.replace("\\", r"\textbackslash{}")
                .replace("_", r"\_\allowbreak{}")
                .replace("/", r"/\allowbreak{}")
                .replace("%", r"\%")
                .replace("&", r"\&")
                .replace("#", r"\#")
                .replace("{", r"\{")
                .replace("}", r"\}")
                .replace("~", r"\textasciitilde{}")
                .replace("^", r"\textasciicircum{}")
                .replace("→", r"$\to$")
                .replace("↔", r"$\leftrightarrow$")
                .replace("±", r"$\pm$")
            )
            out.append(r"\texttt{\small " + code + "}")
        else:
            # Handle markdown links <https://...>
            p = re.sub(r"<(https?://[^>]+)>", lambda m: f"@@URL[{m.group(1)}]@@", p)
            # Handle bold and italic markers temporarily
            p = re.sub(r"\*\*([^*]+)\*\*", lambda m: f"@@BF[{m.group(1)}]@@", p)
            p = re.sub(r"\*([^*]+)\*", lambda m: f"@@IT[{m.group(1)}]@@", p)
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
            p = p.replace("—", "---").replace("–", "--").replace("±", r"$\pm$").replace("≥", r"$\ge$").replace("≠", r"$\ne$").replace("→", r"$\to$").replace("↔", r"$\leftrightarrow$").replace("ö", r'\"o')
            p = re.sub(r"@@URL\[([^\]]+)\]@@", lambda m: r"\url{" + m.group(1).replace(r"\_", "_").replace(r"\%", "%").replace(r"\#", "#") + "}", p)
            p = re.sub(r"@@BF\[([^\]]+)\]@@", lambda m: r"\textbf{" + m.group(1) + "}", p)
            p = re.sub(r"@@IT\[([^\]]+)\]@@", lambda m: r"\textit{" + m.group(1) + "}", p)
            out.append(p)
    return "".join(out)


def md_to_latex(md_text: str, docs_dir: Path) -> str:
    lines = md_text.splitlines()
    body: list[str] = []
    i = 0
    in_itemize = False
    in_enum = False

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
            body.append(r"\vspace{4pt}\hrule\vspace{6pt}")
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
            body.append(rf"\includegraphics[width=0.96\linewidth]{{{img_path}}}")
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
            body.append(r"\section*{" + escape_tex(stripped[3:]) + "}")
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
            body.append(r"\begin{center}\scriptsize")
            body.append(rf"\begin{{tabularx}}{{\linewidth}}{{{col_spec}}}")
            body.append(r"\toprule")
            body.append(" & ".join(r"\textbf{" + escape_tex(h) + "}" for h in header) + r" \\")
            body.append(r"\midrule")
            for dr in data_rows:
                dr = (dr + [""] * ncols)[:ncols]
                body.append(" & ".join(escape_tex(c) for c in dr) + r" \\")
            body.append(r"\bottomrule")
            body.append(r"\end{tabularx}")
            body.append(r"\end{center}\vspace{4pt}")
            continue

        # Bullets
        if stripped.startswith("- "):
            if in_enum:
                body.append(r"\end{enumerate}")
                in_enum = False
            if not in_itemize:
                body.append(r"\begin{itemize}\setlength{\itemsep}{2pt}")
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
        body.append(escape_tex(stripped))
        i += 1

    close_lists()

    preamble = r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=0.8in]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{array}
\usepackage{xcolor}
\usepackage[hidelinks]{hyperref}
\usepackage{parskip}
\setlength{\parskip}{4pt}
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
        print(f"Built {pdf_out} ({pdf_out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
