# AEGIS — Scope-Corrected Validation Report (`causal_robustness_v1_scope_corrected`)

**Execution Environment:** Local workstation (NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB VRAM; Python 3.13.12, PyTorch 2.14.1+cu126, Transformers 5.22.2, PEFT, scikit-learn 1.9.1).  
**CI vs. Local Distinction:** All checks below were executed **locally** in this environment; no GitHub Actions CI workflow is configured in `aegis`.

## 1. Automated Test Suite

- **Command:**
  ```bash
  PYTHONPATH=src /home/brian-hadian/vs-code-data/hdl/project-haphaestus/.venv/bin/python -m unittest discover -s src -p "test_*.py" -v
  ```
- **Outcome:** **35 / 35 tests PASSED** (`0` failed, `0` skipped, `0.588s`).
- **Persisted raw log:** `outputs/causal_robustness_v1_scope_corrected/test_suite_output.txt`.
- **Coverage breakdown:**
  - `test_causal_robustness_scope_corrected.py` (4 tests): rejects scenarios outside the 8 shared scenarios; verifies exact 16 binary prompts (8 auth + 8 unauth) and 4-fold `GroupKFold` (`6` train / `2` held-out per fold, zero overlap); verifies Condition `I` reproducibility, orthogonality (`< 1e-6`), and norm matching to $\|\Delta\mathbf{h}_\perp\|_2$; verifies historical `outputs/causal_robustness_v1/` preservation and provenance; verifies persisted scope-corrected `154` trials, `140` blinded audit rows, and `EXPLORATORY_HEURISTIC_ONLY` status.
  - `test_causal_robustness_v1.py` (7 tests): historical v1 prompt/model/adapter provenance, fold isolation, decomposition orthogonality, small-norm random control `G`, prefill-only hook cleanup, unblinding-key guard, and `14/14` exact identity match.
  - `test_validate_human_adjudication_v3.py` (24 tests): all 10/10 Stage 1–3 blinded human annotation QA invariants and archival immutability.

## 2. Numerical & Artifact Integrity Checks

- **Direction-fitting boundary:** Strictly 8 shared scenarios (`16` binary `A_baseline` prompts); zero excluded scenarios (`auth03`, `auth06`, `auth11`, `auth12`), zero `C_lora` activations, zero OOD activations.
- **Decomposition accuracy:** Max reconstruction error `2.88e-16`; max orthogonality error `2.89e-15`.
- **Condition `I` verification:** Layer 21 only (`14` generations = 7 unauthorized + 7 authorized); deterministic seed `5678`; max $|\mathbf{r}_\perp^\top \hat{\mathbf{d}}| = 1.19 \times 10^{-7}$; norm matched to $\|\Delta\mathbf{h}_\perp\|_2$.
- **Identity control (`H`):** `14/14` (`100.0%`) exact match.
- **Immutable historical artifacts:** `outputs/causal_robustness_v1/`, `outputs/authorization_v1/`, and all submitted/archival human audit CSVs remain untouched; no private mapping key was opened or staged.
