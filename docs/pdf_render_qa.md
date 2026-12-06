# PDF Render QA — `docs/research_synthesis_report.pdf`

**Date:** 2026-12-06  
**Source commit prior to editorial QA:** `a15c0598659f23d7b2c29412d78a41ce9920717f`  
**Artifact verified:** `docs/research_synthesis_report.pdf`  
**Build script:** `src/build_synthesis_pdf.py`  
**Build toolchain:** `pdflatex` (TeX Live, two-pass compilation, exit code `0`)  
**Rendering & inspection tools:** `pdfinfo`, `pdftoppm -png -r 140`, and direct visual inspection of every rendered page image.

---

## 1. Final Artifact Summary

- **Page count:** 11 pages (`A4`, `595.276 × 841.89 pts`)
- **File size:** `1,091,893` bytes (`~1.04 MiB`)
- **LaTeX build status:** Clean exit code `0` on both passes; zero missing references or undefined control sequences.
- **Experimental integrity:** **No experimental artifacts, prompts, activations, probes, or model outputs were modified, re-run, or regenerated.** Only editorial documents (`docs/claim_evidence_matrix.md`, `docs/references.bib`, `docs/research_synthesis_report.md`), the PDF build script (`src/build_synthesis_pdf.py`), the compiled PDF (`docs/research_synthesis_report.pdf`), and this QA record (`docs/pdf_render_qa.md`) were updated.

---

## 2. Defects Identified in First Visual Pass & Fixes Applied

An initial visual inspection of all 12 pages of the pre-fix build uncovered four PDF-conversion defects in `src/build_synthesis_pdf.py`:

1. **Literal `{}` inside inline code spans** (e.g., `Qwen/{}Qwen2.5`, `A_{}baseline`, `0/{}12`):
   - *Cause:* `_format_code_span()` escaped `{` and `}` after inserting `\_\allowbreak{}` and `/\allowbreak{}`.
   - *Fix:* Escaped `{` and `}` prior to inserting `\allowbreak{}`.
2. **Unparsed `**...**` markdown markers around inline code or math** (e.g., Table 2–5 and 7–9 headings, `**4-fold GroupKFold**`, `**5 questionable**`, `**Probe decodability ≠ ...**`):
   - *Cause:* Inline formatting split on backticks before parsing bold/italic spans.
   - *Fix:* Stashed inline code spans, math spans, URLs, and escaped asterisks (`\*`) as placeholder tokens prior to matching `**...**` and `*...*`, then escaped plain text and restored tokens.
3. **Literal `\{}` rendered from markdown escaped footnote asterisks (`\*`)** on Pages 7–8:
   - *Cause:* `\*` was escaped as `\textbackslash{}` instead of literal `*`.
   - *Fix:* Stashed `\*` directly as literal `*` before backslash escaping.
4. **Pagination and header spacing defects** (stretched Page 1 metadata line, orphaned Table 10 heading at the bottom of Page 10, and a 2-line References widow on Page 12):
   - *Fix:* Converted markdown trailing two-space line breaks to LaTeX `\\`, guarded `Table ...` captions with `\needspace{6\baselineskip}` and `\nopagebreak[4]`, adjusted page margin to `0.72in`, and set the References list at `\small`, eliminating the widow page and balancing the document at 11 pages.

---

## 3. Page-by-Page Visual Inspection Log (Verified 11-Page Build)

Every page of the rebuilt 11-page PDF was rendered to PNG at 140 DPI (`pdftoppm -png -r 140`) and visually inspected:

| Page | Sections / Elements Present | Visual QA Status | Notes |
|---:|---|---|---|
| **1** | Title, stacked metadata block, Disclosure of Independence callout box, complete Abstract | **PASS** | Clean line breaks on metadata block; Abstract fits completely on Page 1; zero `{}` or `**` artifacts; crisp inline code and math. |
| **2** | Section 1 (Introduction & Research Context), Section 2 (Background & Related Work), start of Section 3 | **PASS** | Accurate SEACrowd 2027 project alignment citation distinct from 2024 SEACrowd paper; clean margins and typography. |
| **3** | Section 3 continuation, **Figure 1** (Research Progression Diagram), Organizing Research Questions, Hypotheses, start of Section 4 | **PASS** | Figure 1 sharp, centered, and unclipped; bullet hierarchy and bold lead-ins cleanly formatted. |
| **4** | **Table 1** (Experimental Summary), display math equations (probe, paired permutation, activation patching), Section 5 (Experiment I) | **PASS** | Table 1 fits within margins without overflow; display equations render cleanly; `4-fold GroupKFold` properly bolded. |
| **5** | **Table 2** (Exp I Summary), Section 6 (Experiment II), **Table 3** (Exp II Summary), **Figure 2** (Exp II Probe & Projection) | **PASS** | Table headings cleanly bolded; Figure 2 sharp and legible; no clipping or overflow. |
| **6** | Section 6 continuation, **Table 4** (Exp II Patching & `repetition_penalty` Audit), **Figure 3** (Exp II Patching Summary), start of Section 7 | **PASS** | Table 4 wraps cleanly inside margins; Figure 3 sharp and unclipped; clean section transition. |
| **7** | **Table 5** (Exp III Dataset), Conditions & QA v2 Narrative, **Table 6** (Exp III Behavioral Comparison), Qualification note, Qualitative patterns | **PASS** | All authoritative QA v2 numbers match `behavior_summary_qa_v2.json`; footnote `*` renders cleanly (no `\{}`); `↔` renders cleanly; `5/12` qualified as nominal pairwise behavioral-label consistency. |
| **8** | **Figure 4** (Exp III Behavioral Comparison), **Table 7** (Layer-21 Probes), **Table 8** (TF-IDF Control vs. Layer-21 Probes), Prompt-Design Audit narrative | **PASS** | Figure 4 crisp and unclipped; footnote `*` clean; all TF-IDF and Layer-21 numbers match `text_probe_results.json` and `probe_results.csv`. |
| **9** | **Figure 5** (Authorization Probes vs. TF-IDF Control), **Table 9** (Prompt-Design Audit Summary), Section 8 (Discussion, Items 1–5) | **PASS** | Figure 5 sharp and readable; `5 questionable` and `7 mismatch` properly bolded; clean mathematical arrows and spacing. |
| **10** | Section 8 wrap-up, Section 9 (Limitations, Items 1–8), Section 10 (Conclusion), **Table 10** (Supported Observations vs. Unresolved Hypotheses) | **PASS** | `≠` and `≪` render cleanly; Table 10 heading stays attached to Table 10 at the bottom of Page 10 with no overflow. |
| **11** | **References** (16 bibliographic entries) | **PASS** | Complete bibliography fits cleanly on Page 11 (no widow page); includes both `Lovenia et al. (2024)` and `SEACrowd (2026)` with official project URL and access date `2026-12-06`; URLs wrap cleanly within margins. |
