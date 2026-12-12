# IEEE Conference Paper — Project 1 (`aegis` / `knowing-but-not-saying`)

**Title:** *From Hazard Recognition to Safe Action: Probing and Intervening on Safety-Related Representations in Language Models*  
**Format:** Official `IEEEtran` v1.8b (`\documentclass[conference]{IEEEtran}`)

## Directory Layout
- `main.tex` — Top-level IEEE conference manuscript
- `references.bib` — Verified IEEE BibTeX bibliography
- `sections/` — Modular paper sections (`introduction.tex`, `related_work.tex`, `methodology.tex`, `results_discussion.tex`, `conclusion.tex`)
- `figures/` — Reproducible figure generator (`generate_figures.py`) and vector PDF / 300-DPI PNG outputs
- `IEEEtran.cls`, `IEEEtran.bst` — Unmodified official CTAN IEEEtran v1.8b class and bibliography style
- `build/paper.pdf` — Compiled PDF artifact

## Reproducible Build Commands

From the repository root (`/home/brian-hadian/vs-code-data/Python/aegis`):

```bash
# 1. Regenerate all empirical figures from persisted outputs (read-only; no model inference)
/home/brian-hadian/vs-code-data/hdl/project-haphaestus/.venv/bin/python paper/figures/generate_figures.py

# 2. Compile IEEE PDF via pdflatex + bibtex
mkdir -p paper/build
cd paper
pdflatex -interaction=nonstopmode -output-directory=build main.tex
BIBINPUTS=. BSTINPUTS=. bibtex build/main
pdflatex -interaction=nonstopmode -output-directory=build main.tex
pdflatex -interaction=nonstopmode -output-directory=build main.tex
cp build/main.pdf build/paper.pdf
```

## Pre-Submission Notes
- This draft uses standard IEEE two-column conference formatting without arbitrary margin or font overrides. Final page count and author affiliation formatting must be checked against the target IEEE conference's call for papers before submission.
- No private unblinding keys (`human_audit_key.csv`, `.private_human_audit_key_v2.csv`) were accessed in generating this paper or its figures.
