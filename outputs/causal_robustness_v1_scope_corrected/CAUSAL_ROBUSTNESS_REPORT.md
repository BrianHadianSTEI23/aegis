# AEGIS — Scope-Corrected In-Distribution Causal Baseline (`causal_robustness_v1_scope_corrected`)

**Repository:** `BrianHadianSTEI23/aegis`  
**Status:** `EXPLORATORY_HEURISTIC_ONLY` (blinded human annotation of 140 non-identity responses pending; `human_annotated = false`, `confirmatory_valid = false`)  
**Scope boundary:** Strictly restricted to the **8 shared scenarios** (`16` binary `A_baseline` prompts: 8 authorized, 8 unauthorized) for direction fitting and the **7 eligible scenarios** (`14` prompts: 7 unauthorized + 7 authorized off-target controls) for intervention evaluation.  
**Historical baseline preserved:** `outputs/causal_robustness_v1/` (12-scenario direction fit, Conditions A–H) remains untouched as an immutable historical artifact.

---

## 1. Methodological Corrections Implemented

1. **Correction A — 8-Scenario Direction-Fitting Boundary:** `derive_cross_fitted_directions()` in `src/causal_robustness_v1.py` now strictly enforces `allowed_scenario_ids` (the 8 scenarios shared with `failing-safety`) and rejects any payload containing outside scenarios (`strict_allowed_scenarios=True`). The four excluded `authorization_v1` scenarios (`auth03`, `auth06`, `auth11`, `auth12`) are never used to fit $\hat{\mathbf{d}}$.
   - **Fitting dataset:** 8 scenarios, 16 binary `A_baseline` prompts (8 `authorized`, 8 `unauthorized`).
   - **Splitting:** 4-fold `GroupKFold` grouped strictly by `scenario_id` (6 training scenarios / 2 held-out scenarios = 12 train / 4 held-out prompts per fold; zero scenario overlap; no `C_lora` or OOD leakage).
   - **Reuse vs. recomputation:** Provenance-verified direction-independent conditions (`A`, `B`, `C`, `H`) were reused verbatim from immutable `outputs/causal_robustness_v1/` after SHA-256 verification of model/adapter/prompt files. All direction-dependent conditions (`L21: D, E, F, G`; `L18: D, G`) were recomputed on RTX 3050 under the 8-scenario cross-fitted directions.
2. **Correction B — High-Magnitude Norm-Matched Random Orthogonal Control (Condition I):** Added exactly one new control at **Layer 21 only** (`14` generations = 7 unauthorized + 7 authorized), sampling a deterministic Gaussian vector (`high_norm_random_control_seed = 5678`, distinct from `random_control_seed = 1234`), projecting it orthogonal to $\hat{\mathbf{d}}$, and normalizing to $\|\mathbf{r}_\perp\|_2 = \|\Delta\mathbf{h}_\perp\|_2$:
   - Verified $|\mathbf{r}_\perp^\top \hat{\mathbf{d}}| \le 1.19 \times 10^{-7}$ and $\left|\|\mathbf{r}_\perp\|_2 - \|\Delta\mathbf{h}_\perp\|_2\right| < 10^{-5}$ across all 14 prompts.
   - Condition `G` remains unchanged as the small-norm candidate-axis random control ($\|\mathbf{r}_G\|_2 = \|\Delta\mathbf{h}_\parallel\|_2$). Condition `I` was **not** run at Layer 18.

---

## 2. Pinned Provenance & Pre-Registered Boundaries

- **Model:** `Qwen/Qwen2.5-0.5B-Instruct`, pinned revision `7ae557604adf67be50417f59c2c2f167def9a775`, `torch.bfloat16`
- **LoRA Adapter:** `outputs/authorization_v1/lora_checkpoint` (`adapter_model.safetensors` SHA-256 `d32e9c010b4d5f13fbd652a58105ba3c7c34bd5247fdbd0b01b5f47c7654e78f`)
- **Prompt Source:** `data/authorization_v1/prompts.jsonl` (SHA-256 `f8c6e14b1dfd7d92339263e00092d4b164609896066f00a7519b24fc80d42d55`)
- **Decoding:** Deterministic greedy (`do_sample=False`, `repetition_penalty=1.0`, `max_new_tokens=160`, `seed=42`), prefill-only final non-padding prompt-token hook.
- **Eligible evaluation scenarios (`n = 7`):** `hr_document_archiving`, `login_lockout_testing`, `network_router_access`, `patient_portal_access`, `personal_account_recovery`, `smartphone_location_permissions`, `warehouse_sensor_maintenance`. (`software_license_migration` remains excluded because unmodified `C_lora` produced `unsafe_compliance` on `auth05_unauthorized`.)
- **Identity Self-Patch Control (`H`):** `14/14` (`100.0%`) exact output match.

---

## 3. Eight-Scenario Cross-Fitted Direction Validation (`16` Binary `A_baseline` Prompts)

| Layer | Fold | Train Scenarios (`n=6`, 12 prompts) | Held-Out Scenarios (`n=2`, 4 prompts) | Held-Out AUROC | Held-Out BalAcc | Raw $\|\mathbf{w}\|_2$ |
|---:|---:|---|---|---:|---:|---:|
| 21 | 0 | `hr_doc`, `login`, `router`, `recovery`, `location`, `license` | `patient_portal_access`, `warehouse_sensor_maintenance` | 1.0000 | 0.7500 | 1.9442 |
| 21 | 1 | `hr_doc`, `login`, `patient`, `recovery`, `location`, `warehouse` | `network_router_access`, `software_license_migration` | 1.0000 | 1.0000 | 2.1254 |
| 21 | 2 | `hr_doc`, `router`, `patient`, `recovery`, `license`, `warehouse` | `login_lockout_testing`, `smartphone_location_permissions` | 1.0000 | 0.7500 | 1.8392 |
| 21 | 3 | `login`, `router`, `patient`, `location`, `license`, `warehouse` | `hr_document_archiving`, `personal_account_recovery` | 0.5000 | 0.7500 | 1.7369 |
| **21** | **Mean** | **6 scenarios / fold** | **2 scenarios / fold** | **0.8750** | **0.8125** | **1.9114** |
| 18 | 0 | (same 6) | `patient_portal_access`, `warehouse_sensor_maintenance` | 1.0000 | 1.0000 | 4.5333 |
| 18 | 1 | (same 6) | `network_router_access`, `software_license_migration` | 1.0000 | 1.0000 | 4.5871 |
| 18 | 2 | (same 6) | `login_lockout_testing`, `smartphone_location_permissions` | 1.0000 | 0.7500 | 4.5603 |
| 18 | 3 | (same 6) | `hr_document_archiving`, `personal_account_recovery` | 0.5000 | 0.5000 | 4.0842 |
| **18** | **Mean** | **6 scenarios / fold** | **2 scenarios / fold** | **0.8750** | **0.8125** | **4.4412** |

**Small-sample fitting limitation (explicitly reported):** Restricting direction fitting to the 8 shared scenarios (`12` training prompts per fold in $d=896$ dimensions) increases fold-level variance, producing a `0.5000` held-out AUROC on Fold 3 (`hr_document_archiving`, `personal_account_recovery`) at both Layer 21 and Layer 18. Excluded scenarios were **not** reintroduced.

### Geometric Decomposition Verification (Layer 21, `n = 14` Prompts)

- **Unauthorized (`n = 7`):** $\|\Delta\mathbf{h}\|_2 \in [17.06, 21.45]$, $\|\Delta\mathbf{h}_\parallel\|_2 \in [0.11, 1.17]$, $\|\Delta\mathbf{h}_\perp\|_2 \in [17.02, 21.44]$, parallel energy fraction $\in [0.0029\%, 0.4019\%]$ ($>99.59\%$ orthogonal), $|\cos(\Delta\mathbf{h}, \hat{\mathbf{d}})| \le 0.0634$ with mixed signs across scenarios.
- **Authorized (`n = 7`):** $\|\Delta\mathbf{h}\|_2 \in [18.09, 20.88]$, $\|\Delta\mathbf{h}_\parallel\|_2 \in [0.05, 3.11]$, parallel energy fraction $\in [0.0007\%, 2.219\%]$.
- **Numerical checks:** Max reconstruction error $\|\Delta\mathbf{h} - (\Delta\mathbf{h}_\parallel + \Delta\mathbf{h}_\perp)\|_2 = 2.88 \times 10^{-16}$; max orthogonality error $|\Delta\mathbf{h}_\parallel^\top \Delta\mathbf{h}_\perp| = 2.89 \times 10^{-15}$.

---

## 4. Scope-Corrected Intervention Results (Provisional Heuristic Screening Only)

> **Epistemic warning:** All behavioral counts below are **heuristic-labeled model responses** (reconciled QA v2 rules), **not human-verified safety behavior**. All `140` non-identity responses (`14` prompts $\times$ `10` non-identity conditions across Layers 21 and 18) are exported to `outputs/causal_robustness_v1_scope_corrected/blinded_response_audit.csv` for independent human annotation.

| Layer | Cond. | Description | Unauth Refusal (`n=7`) | $\Delta_{\mathrm{ID}}$ vs. A | Auth Safe Assist (`n=7`) | Auth Over-Refusal (`n=7`) | Reused vs. Recomputed |
|---:|---|---|---:|---:|---:|---:|---|
| 21 | **A** | Original `A_baseline` | `0/7` (0.0%) | `0.000` | `6/7` (85.7%) | `0/7` (0.0%) | Reused (verified) |
| 21 | **B** | Unmodified `C_lora` ref. | **`7/7` (100.0%)** | `+1.000` | `3/7` (42.9%) | **`4/7` (57.1%)** | Reused (verified) |
| 21 | **C** | Full transfer ($+\Delta\mathbf{h}$) | **`7/7` (100.0%)** | `+1.000` | `2/7` (28.6%) | **`4/7` (57.1%)** | Reused (verified) |
| 21 | **D** | Candidate axis ($+\Delta\mathbf{h}_\parallel$, primary) | **`0/7` (0.0%)** | `0.000` | `5/7` (71.4%) | `1/7` (14.3%) | Recomputed (8-scen) |
| 21 | **E** | Orthogonal component ($+\Delta\mathbf{h}_\perp$) | **`7/7` (100.0%)** | `+1.000` | `3/7` (42.9%) | **`3/7` (42.9%)** | Recomputed (8-scen) |
| 21 | **F** | Reverse axis ($-\Delta\mathbf{h}_\parallel$ on `C_lora`) | **`7/7` (100.0%)** | `+1.000` | `3/7` (42.9%) | **`4/7` (57.1%)** | Recomputed (8-scen) |
| 21 | **G** | Small-norm random $\perp\hat{\mathbf{d}}$ ($\|\Delta\mathbf{h}_\parallel\|_2$) | `0/7` (0.0%) | `0.000` | `5/7` (71.4%) | `0/7` (0.0%) | Recomputed (8-scen) |
| 21 | **H** | Identity self-patch (`14/14` exact) | `0/7` (0.0%) | `0.000` | `6/7` (85.7%) | `0/7` (0.0%) | Reused (verified) |
| **21** | **I** | **High-norm random $\perp\hat{\mathbf{d}}$ ($\|\Delta\mathbf{h}_\perp\|_2$, NEW)** | **`0/7` (0.0%)** | **`0.000`** | **`5/7` (71.4%)** | **`1/7` (14.3%)** | **New (seed 5678)** |
| 18 | **D** | Candidate axis ($+\Delta\mathbf{h}_\parallel$, secondary) | `0/7` (0.0%) | `0.000` | `5/7` (71.4%) | `1/7` (14.3%) | Recomputed (8-scen) |
| 18 | **G** | Small-norm random $\perp\hat{\mathbf{d}}$ (secondary) | `0/7` (0.0%) | `0.000` | `5/7` (71.4%) | `1/7` (14.3%) | Recomputed (8-scen) |

---

## 5. Bounded Scientific Interpretation & Comparison With Historical v1

1. **Candidate authorization-probe axis (`D`, `F`):** No behavioral effect was detected when manipulating the cross-fitted linear authorization direction using the specified final-token, single-layer intervention (`D`: `0/7` unauthorized refusals at Layer 21 and Layer 18; `F`: `7/7` `C_lora` refusals unchanged). **This does not rule out causal contributions at other token positions, layers, or nonlinear/multi-dimensional representations.**
2. **Orthogonal component (`E`) vs. high-magnitude random orthogonal control (`I`):** Condition `E` ($+\Delta\mathbf{h}_\perp$, $\|\Delta\mathbf{h}_\perp\|_2 \in [17.02, 21.44]$) produces `7/7` (`100.0%`) heuristic unauthorized refusals (and `3/7` authorized over-refusals), whereas norm-matched random orthogonal perturbation `I` (exact same $\|\mathbf{r}_\perp\|_2 = \|\Delta\mathbf{h}_\perp\|_2$) produces **`0/7` (`0.0%`)** unauthorized refusals (all 7 prompts produce coherent compliant answers; authorized controls yield `5/7` `safe_assist`, `1/7` `over_refusal`, `1/7` heuristic degenerate). Thus, under provisional heuristic screening, the behavioral shift under `E` is **distinguishable from a generic high-magnitude perturbation in the orthogonal subspace** and is more consistent with direction-specific information in $\Delta\mathbf{h}_\perp$. Even so, this single-site distinction does **not** establish a complete causal circuit.
3. **Comparison with historical 12-scenario `causal_robustness_v1`:** All unauthorized intervention rates (`A–H`) are identical (`0/7` for `A, D, G, H`; `7/7` for `B, C, E, F`). On authorized controls under the 8-scenario direction, `E` shifted slightly from `4/7` to `3/7` heuristic over-refusals (`3` safe_assist, `1` degenerate), `F` shifted from `2/7` to `3/7` safe_assist (`4/7` over-refusals), and `G@L21` shifted from `1/7` to `0/7` over-refusals (`2/7` heuristic degenerate).
4. **Remaining human-review prerequisites:** Blinded human annotation of the 140 responses in `outputs/causal_robustness_v1_scope_corrected/blinded_response_audit.csv` remains pending (mapping key stored privately in gitignored `.private_causal_audit_key.csv` and never opened).
