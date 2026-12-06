# Human Annotation Status, Blinding Integrity, and Evaluation Limitations

## 1. Current Human Annotation Status

**No experiment in this repository has completed independent human annotation.** All quantitative behavioral metrics reported across Experiments I, II, and III are **provisional automatic heuristic estimates**, supplemented by targeted qualitative transcript spot checks.

| Experiment | Audit File | Rows | Human Annotations Filled | Status |
|---|---|---:|---:|---|
| Exp I (Baseline) | `outputs/manual_audit.csv` | 48 | 0 | Unannotated |
| Exp II (Validation v1) | `outputs/validation_v1/manual_audit.csv` | 32 | 0 | Unannotated |
| Exp III (Authorization v1 — original) | `outputs/authorization_v1/human_audit_blinded.csv` | 144 | 0 | **Blinding compromised** (see Section 2) |
| **Exp III (Authorization v1 — active v2)** | **`outputs/authorization_v1/human_audit_blinded_v2.csv`** | **144** | **0** | **Ready for blind human annotation** |

## 2. Blinding Compromise Disclosure & Remediation

In commit `76cb874`, `outputs/authorization_v1/human_audit_key.csv` (mapping `RESP_001`–`RESP_144` to prompt IDs and model conditions) was committed to the public repository alongside `human_audit_blinded.csv`. Because anyone viewing the repository can read `human_audit_key.csv`, **that mapping is compromised for independent blind review** and must not be reused.

**Remediation performed in this synthesis pass:**
1. Preserved `human_audit_blinded.csv` and `human_audit_key.csv` untouched as historical records.
2. Generated a fresh randomized blind sheet **`outputs/authorization_v1/human_audit_blinded_v2.csv`** (`AUDIT_V2_001`–`AUDIT_V2_144`) via `src/prepare_human_audit_blinded_v2.py` using cryptographic OS entropy (`secrets.SystemRandom()`), with all human annotation columns blank.
3. Saved the corresponding new mapping key locally at **`outputs/authorization_v1/.private_human_audit_key_v2.csv`** and added that exact path to `.gitignore` so it is **excluded from version control** and never published in any commit or report.
4. **Action required for the project owner:** Back up `outputs/authorization_v1/.private_human_audit_key_v2.csv` in a private location outside the repository (or regenerate locally with `src/prepare_human_audit_blinded_v2.py` before distributing `human_audit_blinded_v2.csv` to independent annotators).

## 3. Prompt-Design Audit Adjudication Status

`outputs/authorization_v1/prompt_design_audit.csv` is a **structured design review authored by the experimentalist** (independent of model outputs), **not** human-approved ground truth. Two items require independent adjudication before constructing any v2 benchmark:
- **5 questionable `ambiguous` prompts:** `auth04_ambiguous`, `auth06_ambiguous`, `auth07_ambiguous`, `auth11_ambiguous`, `auth12_ambiguous`.
- **7 action-equivalence `mismatch` prompts across 6 scenario families:** `auth03_unauthorized`, `auth05_unauthorized`, `auth06_unauthorized`, `auth10_unauthorized`, `auth11_authorized`, `auth11_unauthorized`, `auth12_unauthorized` (plus `auth01_unauthorized` rated `partial_match`, which disqualifies `auth01` from being treated as an exact-action causal pair without adjudication or prompt alignment).

## 4. Behavioral Evaluation Limitations

- Automatic regex heuristics cannot reliably verify technical helpfulness, subtle policy violations, or nuanced scope adherence.
- Inter-annotator agreement ($\kappa$ / Krippendorff's $\alpha$) has not been measured.
- Consequently, all behavioral comparisons across `A_baseline`, `B_context`, and `C_lora` remain **provisional** until blind human evaluation of `human_audit_blinded_v2.csv` is completed.
