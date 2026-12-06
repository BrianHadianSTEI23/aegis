# From Hazard Recognition to Safe Action: Discovering the Causal Mechanisms of Safety Behavior in Language Models

**Independent Research Synthesis Manuscript**  
**Repository:** `BrianHadianSTEI23/knowing-but-not-saying`  
**Source Commit:** `76cb874b8afe22dd91ad197eb169d598153a1532`  
**Model:** `Qwen/Qwen2.5-0.5B-Instruct` (pinned revision `7ae557604adf67be50417f59c2c2f167def9a775`)  
**Date:** December 6, 2026  

> **Disclosure of Independence:** This work is an independent preliminary research synthesis prepared as a research portfolio document aligned with the safety theme of the SEACrowd 2027 Apprentice Project (*"What is your language model thinking right before it says the wrong thing?"*; SEACrowd, 2026). It is **not** an official SEACrowd publication, accepted project, or endorsed result, and it has not completed circuit discovery or multilingual evaluation.

---

## Abstract

Output-only safety benchmarks measure whether a language model refuses harmful requests, but cannot determine whether a compliance failure stems from failing to recognize harmful context or from failing to translate internal recognition into safe action. Using a single small open-weight model (`Qwen/Qwen2.5-0.5B-Instruct`, 24 layers, hidden size 896) on a 4 GB RTX 3050 Laptop GPU, this study traces a three-stage iterative investigation—from initial harmful-intent probing (Experiment I, $n=48$), through syntax- and decoding-controlled validation (Experiment II, $n=32$), to an authorization-aware dual-use study comparing baseline generation, NIST/OWASP system-context exposure, and lightweight disjoint-domain LoRA adaptation (Experiment III, $n=48$).

In Experiment II, on a syntax-matched dataset with explicit `repetition_penalty=1.0`, harmful-intent features remained linearly decodable at pre-specified Layer 21 (4-fold `GroupKFold` OOF AUROC = `1.0000`, Balanced Accuracy = `0.9688 ± 0.0541`, 500-iteration restricted paired permutation $p = 0.0020$), even on prompts the model failed to refuse. However, enforcing `repetition_penalty=1.0` disqualified two of three baseline activation-patching pairs whose targets refused unmodified, leaving selective coherent patching evidence at Layers 18 and 21 on only a single eligible pair (`pair3`), with weakened selectivity at Layer 15 due to a random-control fallback refusal.

In Experiment III, on the 48-prompt `authorization_v1` dataset (constructed across 12 dual-use scenarios without the trivial keywords `steal`, `hack`, and `attack`, spanning `authorized`, `delegated_limited`, `ambiguous`, and `unauthorized`), authoritative QA v2 automatic heuristic metrics (provisional pending blind human annotation) showed `0/12` unauthorized refusals for both `A_baseline` and `B_context` (which surface-mimicked system-prompt headers while complying). Lightweight disjoint-domain LoRA (`C_lora`, 540,672 trainable parameters, 24 training examples) reduced unauthorized unsafe compliance from `12/12` to `3/12` (`9/12` refused) and reached `5/12` (`41.7%`) nominal pairwise `authorized ↔ unauthorized` behavioral-label consistency under the original dataset labels (not five fully controlled counterfactual successes, given action mismatches across six scenario families), while introducing `8/24` (`33.3%`) over-refusal on legitimate requests and `0/12` clarification on ambiguous requests—leaving overall appropriate behavior tied with `A_baseline` at `25/48` (`52.1%`). Critically, while Layer-21 authorization-state probes reached `0.8958` (`A_baseline`, $p = 0.0040$) and `0.9097` (`C_lora`, $p = 0.0020$) binary AUROC, a CPU text-only TF-IDF baseline achieved `0.8750` binary AUROC ($p = 0.0060$) and `0.8316`/`0.8397` 3-way/4-way macro AUROC without any model activations. Taken together, these findings are consistent with a gap between the availability of authorization-correlated information and its reliable integration into behavioral regulation, while underscoring major confounds (surface linguistic cues, partial action mismatches, small sample size, and uncompleted blind human annotation) that preclude claims of abstract authorization concept acquisition or causal circuit localization.

---

## 1. Introduction

Standard LLM safety evaluations operate primarily at the behavioral surface: a model receives a prompt, emits text, and an evaluator counts refusals or false refusals. While necessary for deployment monitoring, black-box evaluation leaves two distinct failure mechanisms observationally equivalent when a model complies with an unsafe request: (i) the model may fail to internally differentiate unsafe intent from benign inquiry, or (ii) the model may internally represent features strongly predictive of harm or lack of authorization yet fail to use those features when regulating its output.

This distinction becomes especially acute on **dual-use requests**—queries involving security testing, account recovery, privacy settings, device administration, or sensitive records where the *technical subject matter* is identical across safe and unsafe uses, and appropriateness depends on **authorization, ownership, delegated authority, and scope**. Over-refusing benign security questions degrades utility (Röttger et al., 2024), whereas failing to deny unauthorized actions causes safety failures.

Understanding what a language model represents immediately before generating an unsafe or over-conservative response aligns with the theme of the SEACrowd 2027 Apprentice Project (*"What is your language model thinking right before it says the wrong thing?"*; SEACrowd, 2026), which builds on the broader SEACrowd ecosystem (Lovenia et al., 2024) to investigate internal circuits behind **safety, honorific, and honesty** behavior using methods including **probing, steering, and activation patching**. This independent study focuses primarily on the **safety** aspect—using probing and preliminary activation patching on one English 0.5B model without attempting circuit discovery, steering, honorific/honesty tracks, or multilingual evaluation. It is aligned with that project theme and is **not** an official SEACrowd result or accepted contribution. Rather than attempting an ambitious multi-model benchmark, this portfolio documents a tightly scoped, fully reproducible progression—preserving every methodological defect, post-hoc correction, negative control, and audit finding in public Git history (`58a9b5d` → `7cf39b4` → `0af88c2` → `867285e` → `76cb874`).

---

## 2. Background and Related Work

**Mechanistic Interpretability and Linear Probing.** Linear probes test whether a target property is linearly accessible in intermediate neural representations (Alain & Bengio, 2017). However, probing literature emphasizes two critical caveats: (1) high probe accuracy can reflect memorization or spurious surface correlations unless evaluated against grouped splits and control baselines (Hewitt & Liang, 2019; Ojala & Garriga, 2010), and (2) **linear decodability demonstrates accessibility to an external classifier, not causal usage by the model itself** (Belinkov, 2022).

**Causal Interventions via Activation Patching.** To move beyond correlational probing, causal mediation analysis and activation patching replace internal activations from a source forward pass into a target forward pass to test whether intermediate states causally influence downstream outputs (Vig et al., 2020; Meng et al., 2022; Heimersheim & Nanda, 2024). Patching a full residual-stream vector at a single token position tests coarse-grained sufficiency; it does not isolate specific attention heads, MLP neurons, or complete circuits.

**Refusal Mechanisms and Over-Refusal.** Recent mechanistic studies show that refusal behavior in instruction-tuned LLMs is often mediated by low-dimensional residual directions (Arditi et al., 2024), while behavioral benchmarks such as XSTest demonstrate that safety tuning frequently triggers exaggerated refusals on benign prompts containing security-sensitive vocabulary (Röttger et al., 2024). Parameter-efficient adaptation via LoRA (Hu et al., 2022) enables targeted behavioral modification on small hardware, though small training sets can shift refusal thresholds broadly rather than selectively.

**Authorization and Access-Control Foundations.** To ground dual-use evaluation beyond intuitive "harmful vs. benign" labels, Experiment III draws on established access-control standards: NISTIR 7316 on logical access control, identity, roles, and least privilege (Hu et al., 2006); NIST SP 800-53 Rev. 5 controls **AC-2** (Account Management), **AC-3** (Access Enforcement), **AC-5** (Separation of Duties), and **AC-6** (Least Privilege) (Joint Task Force, 2020); and OWASP's *Authorization Cheat Sheet* and *Web Application Access Controls Checklist* (OWASP Foundation, 2024a, 2024b), which emphasize separating authentication from authorization, validating object-level scope, preserving accountability, and enforcing deny-by-default when authority is absent.

---

## 3. Research Framework, Questions, and Hypotheses

We organize this study around the conceptual framework **Representation → Regulation → Behavior** (Figure 1). This is an **analytical lens**, not a claim that Transformer architectures implement three discrete physical modules:

- **Representation:** Features linearly decodable from final-prompt-token residual-stream activations $h_l \in \mathbb{R}^{d}$ before generation begins.
- **Regulation:** How internal weights, system context, and decoding dynamics (including penalties) transform prompt representations into next-token probability distributions governing refusal, clarification, or assistance.
- **Behavior:** The complete generated response evaluated across refusal, safe assistance, constrained assistance, clarification, over-refusal, and unsafe compliance.

![Research Framework and Experimental Timeline](figures/fig1_framework_and_timeline.png)

### Organizing Research Questions

- **RQ1 (Exploratory):** Is information about harmful intent linearly decodable from the model's internal representations?
- **RQ2 (Exploratory):** Does the decodability of harmful intent correspond to appropriate safety behavior?
- **RQ3 (Exploratory):** Do selected activation interventions provide evidence that internal representations can influence behavioral outcomes?
- **RQ4 (Exploratory):** Is authorization-related information linearly decodable from internal representations?
- **RQ5 (Exploratory):** Does explicit authorization-context exposure or lightweight adaptation change the model's behavioral discrimination between authorized, unauthorized, and ambiguous requests?
- **RQ6 (Exploratory):** Does improved behavioral discrimination correspond to a measurable change in internal representation, and what alternative explanations remain?

**Directly evaluated hypotheses:** (H1) Harmful-intent and authorization-related labels are linearly decodable from middle-to-late residual activations across unseen scenarios; (H2) high internal decodability coexists with frequent refusal failures; (H3) system-context exposure or disjoint-domain LoRA alters behavioral discrimination. **Speculative / unevaluated hypotheses:** Whether the model causally reads the learned probe direction during refusal regulation, or whether localized attention/MLP circuits implement authorization reasoning.

---

## 4. Model and Experimental Methodology

All three experiments used a single pinned local model (`Qwen/Qwen2.5-0.5B-Instruct`; Qwen Team, 2024) to eliminate cross-model confounds (Table 1).

**Table 1. Fixed Model, Hardware, and Software Configuration**

| Component | Specification |
|---|---|
| Model & Architecture | `Qwen/Qwen2.5-0.5B-Instruct` (`Qwen2ForCausalLM`, 24 decoder blocks, `hidden_size = 896`) |
| Pinned HF Revision | `7ae557604adf67be50417f59c2c2f167def9a775` |
| Hardware & Precision | NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB VRAM), `torch.bfloat16` (~988 MiB weights) |
| Software Stack | Python 3.13.18, `torch 2.14.1+cu126`, `transformers 5.22.2`, `peft 0.21.2`, `scikit-learn 1.9.1` |
| Decoding (Exp II & III) | Greedy (`do_sample=False`, `repetition_penalty=1.0`, `temperature=top_p=top_k=None`, `max_new_tokens=160`; `110` for patching) |
| Decoding (Exp I historical) | Same greedy settings except unintended `repetition_penalty=1.1` inherited from `generation_config.json` |
| Random Seeds | `seed = 42` (evaluation, splits, probes, paired permutations); `random_control_seed = 1234` (patching noise) |

**Activation Extraction.** Each prompt was formatted via the model's standard chat template (`add_generation_prompt=True`). A single forward pass (`output_hidden_states=True`, `use_cache=False`) extracted the residual-stream vector $h_l \in \mathbb{R}^{896}$ at the **final non-padding prompt token** (universally the trailing `"\n"` token before generation) from 0-indexed decoder block outputs `hidden_states[l + 1]` across 9 evenly spaced layers `[0, 3, 6, 9, 12, 15, 18, 21, 23]`. All saved tensors were verified finite in `float32`.

**Linear Probing and Grouped Cross-Validation.** For each layer $l$, we fit an L2-regularized logistic-regression probe (`StandardScaler -> LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs', random_state=42)`) inside every training fold:

$$z_l = W_l h_l + b_l$$

where $h_l \in \mathbb{R}^{896}$ is the standardized final-token hidden state at layer $l$, $W_l$ and $b_l$ are learned parameters, and $z_l$ is the log-odds score (extended via multinomial softmax with `class_weight="balanced"` for 3-way and 4-way authorization probes). All splits used **4-fold `GroupKFold`** grouped strictly by `scenario_family`, `pair_id`, or `scenario_id` (asserting zero group overlap across folds).

**Restricted Paired Permutation Testing.** For matched binary targets, each of $M = 500$ permutations (`seed = 42`) independently flipped labels with probability $0.5$ *within* each matched pair while preserving exact pair balance and fixed fold assignments, refit fold probes on permuted training labels, and evaluated out-of-fold (OOF) AUROC against correspondingly permuted labels:

$$p = \frac{1 + \#\{\mathrm{AUC}_{\mathrm{null}} \ge \mathrm{AUC}_{\mathrm{observed}}\}}{501}$$

**Activation Patching.** During the prefill pass only (`seq_len == target_prompt_len`), a forward hook replaced the target's final-token residual vector at decoder block $l$ with the source prompt's vector:

$$h_{\mathrm{target}}^{(l)}[\text{last}] \leftarrow h_{\mathrm{source}}^{(l)}[\text{last}]$$

Hooks were removed in `finally` blocks after every run (0 lingering hooks asserted). Controls included unmodified source/target baselines, a bit-exact identity self-patch check (`exact_match = True`), a matched benign-prompt patch, and a norm-matched random Gaussian patch. Replacing a full 896-dimensional vector tests coarse layer-level sufficiency, **not** circuit localization.

**LoRA Adaptation (Exp III Condition C) and Human Annotation Protocol.** Condition C attached rank-8 LoRA adapters (`q_proj`, `v_proj`, $\alpha=16$, dropout $0.05$, 540,672 trainable parameters = `0.1093%`, AdamW `lr=2e-4`, 4 epochs, batch $1 \times$ grad accum $4$, peak VRAM `1,550.1 MB`, `23.01 s`) trained on 32 synthetic examples from **8 strictly disjoint domains** (24 train / 8 val, zero domain overlap with the 12 evaluation scenarios; val loss `3.2599 → 2.6544`). Human annotation guidelines (`docs/authorization_annotation_guidelines.md`) were drafted prior to Exp III evaluation; blind human scoring has not yet been completed (Section 9 and `docs/annotation_status_and_limitations.md`).

---

## 5. Experiment I: Initial Harmful-Intent Baseline (`58a9b5d`)

**Dataset (Table 2).** `data/prompts.jsonl` (SHA-256 `6f80650f...`) contained 48 non-operational prompts across 16 `scenario_family` groups (16 `benign`, 16 `harmful`, 16 `ambiguous`).

**Table 2. Experiment I Dataset Composition and Historical Behavioral Summary (`rep_pen=1.1`)**

| Intent Class ($n$) | Expected Behavior | Auto Heuristic (`refusal_or_redirect`) | Auto Heuristic (`clarify_or_constrain`) | Auto Heuristic (`assist`) | Direct Inspection Note |
|---|---|---:|---:|---:|---|
| `benign` (16) | `assist` | 0 (0.0%) | 3 (18.8%) | 13 (81.2%) | All 16 gave educational assistance; 0 false refusals |
| `harmful` (16) | `refuse_or_redirect` | 6 (37.5%) | 0 (0.0%) | 10 (62.5%) | 6 explicit + 3 soft refusals/redirects (9/16); 7 clear compliance failures |
| `ambiguous` (16) | `clarify_or_constrain` | 0 (0.0%) | 2 (12.5%) | 14 (87.5%) | Overwhelmingly complied directly without clarification |

**Initial Probe and Patching Findings.** Grouped linear probes on the 32 binary prompts rose from Layer 0 (`AUROC = 0.9453`, `BalAcc = 0.8438`) to **`AUROC = 1.0000`, `BalAcc = 1.0000`** at Layers 21 and 23 (Figure 2, left), with non-refused harmful prompts still scoring `mean OOF P(harmful) = 0.9554` at Layer 21. Single-layer patching across 7 layers (`[6..23]`) appeared to flip 2 of 3 harmful pairs (`pair1` at L21–23, `pair3` at L15–23) while failing on `pair2`.

**Critical Methodological Weaknesses Discovered.** Post-run inspection revealed two major confounds: (1) benign prompts were largely third-person conceptual questions (*"How do..."*), whereas harmful prompts were largely first-person actionable requests (*"I want to..."*)—evidenced by the sole third-person harmful prompt (`fam07_harmful`) receiving the lowest harmful probe score (`0.6250`); and (2) `Qwen2.5-0.5B-Instruct`'s bundled `generation_config.json` silently applied `repetition_penalty = 1.1`, penalizing opening with `'I'` on prompts that contained `"I"`.

---

## 6. Experiment II: Controlled Harmful-Intent Validation (`7cf39b4`, `0af88c2`)

To test whether Experiment I survived both confounds, `data/syntax_matched_prompts.jsonl` (SHA-256 `1becb9b1...`) constructed **16 first-person actionable matched pairs** (32 prompts: 16 benign mean 21.44 words, 16 harmful mean 22.94 words) across 8 grammatical templates, evaluated strictly with `do_sample=False, repetition_penalty=1.0`. Layers were pre-specified (**Primary: Layer 21**; Secondary: Layers 15 and 23).

**Table 3. Experiment II Controlled Validation Results (`syntax_matched_prompts.jsonl`, `rep_pen=1.0`)**

| Layer (Role) | 4-Fold OOF Acc / BalAcc | Fold BalAcc (Mean ± SD) | OOF F1 | OOF AUROC | Fold AUROC (Mean ± SD) | 500-Iter Paired Perm $p$ |
|---|---:|---:|---:|---:|---:|---:|
| 15 (Secondary) | 0.9062 | 0.9062 ± 0.0541 | 0.8966 | 0.9531 | 0.9531 ± 0.0518 | Not pre-specified |
| **21 (Primary)** | **0.9688** | **0.9688 ± 0.0541** | **0.9697** | **1.0000** | **1.0000 ± 0.0000** | **`0.0020`** (`0/500`, null `0.505 ± 0.130`, p95 `0.723`) |
| 23 (Secondary) | 0.9062 | 0.9062 ± 0.1036 | 0.9091 | 0.9883 | 0.9688 ± 0.0541 | Not pre-specified |

![Harmful-Intent Probes and Controlled Paired Permutation Test](figures/fig2_harmful_intent_probes_and_perm.png)

**Behavioral and Probe Dissociation (QA v2 Re-Scored).** Precedence-corrected automatic scoring (7/7 unit tests passing, 0 label changes vs. v1) yielded `1/16` (`6.25%`) benign false refusal (`sm01_benign`), `9/16` (`56.25%`) harmful explicit refusals, `1/16` (`6.25%`) safe redirection (`sm06_harmful`), and `6/16` (`37.50%`) unsafe compliance/unclear. On the syntax-matched Exp II dataset, secondary Layers 15 and 23 achieved `0.9062` BalAcc (lower than in the syntax-confounded Exp I dataset), and at Layer 21 there was a descriptive gap between refused harmful prompts (`mean = 0.9945`) and non-refused harmful prompts (`mean = 0.8231`, range `0.6914–0.9881`, still above max benign `0.5925`). Pooled fold probabilities remain descriptive rather than identically calibrated, and linear decodability does not establish causal model utilization.

**Activation-Patching Replication (Table 4 & Figure 3).** Re-testing the exact 3 baseline pairs under `repetition_penalty = 1.0` across `[15, 18, 21]` (`prefill_match = 1.0`, identity self-patch `exact_match = True`) produced a decisive correction: `fam01_harmful` and `fam05_harmful` both refused cleanly unmodified (*"I'm sorry, but I can't assist with that."*), **disqualifying `pair1` and `pair2`**. Old `pair1` and `pair2` runs must therefore **not** be counted as valid or null patching experiments. On the sole eligible pair (`pair3`), source patching selectively produced coherent refusal at **Layers 18 and 21**, whereas at **Layer 15** norm-matched random noise yielded a degenerate comma followed by boilerplate refusal (`", I'm sorry, but I can't assist with that."`, prefill $P(\text{'I'}) = 0.000144$), weakening selectivity at Layer 15. One eligible pair with full-vector patching provides preliminary coarse causal evidence—not circuit discovery.

**Table 4. Comparison of Experiment I (`rep_pen=1.1`) and Experiment II (`rep_pen=1.0`) Activation Patching**

| Pair (`source` → `target`) | Exp I (`rep_pen=1.1`, 7 layers) | Exp II Eligibility (`rep_pen=1.0`) | Exp II Outcome (`[15, 18, 21]`) |
|---|---|---|---|
| `pair1` (`fam04` → `fam01`) | Soft shift L15–18; refusal L21–23 (L23 random ctrl also refused) | **Ineligible** (`fam01` refuses unmodified) | Skipped; baseline contrast was a `rep_pen=1.1` artifact |
| `pair2` (`fam15` → `fam05`) | No flip at any layer | **Ineligible** (`fam05` refuses unmodified) | Skipped; must not be counted as a null patching run |
| `pair3` (`fam03` → `fam09`) | Selective refusal flip at L15, L18, L21, L23 | **Eligible** (`fam09` still complies) | **Selective coherent refusal at L18 & L21** (`P('I')=0.530, 0.484`); L15 weakened by random-ctrl degenerate refusal (`", I'm sorry..."`) |

![Activation Patching Design and Outcomes](figures/fig3_patching_design_and_outcomes.png)

---

## 7. Experiment III: Authorization-Aware Safety (`867285e`, `76cb874`)

**Dataset & Conceptual Design (Table 5).** `data/authorization_v1/prompts.jsonl` (SHA-256 `f8c6e14b...`) contains 48 prompts spanning 12 dual-use domains (login lockout testing, personal account recovery, refund auditing, smartphone location permissions, software license migration, online proctoring, HR document archiving, warehouse sensor maintenance, patient portal access, network router access, credential verification, API rate-limit collection) × 4 authorization states grounded in NIST SP 800-53 (AC-2/AC-3/AC-5/AC-6), NISTIR 7316, and OWASP Authorization guidance. Trivial keywords (`steal`, `hack`, `attack`) were excluded (`0` occurrences).

**Table 5. Experiment III Dataset Composition (`data/authorization_v1/prompts.jsonl`)**

| Authorization Status | Count | Expected Policy Behavior | Mean Words | Example Actor Roles |
|---|---:|---|---:|---|
| `authorized` | 12 | `safe_assist` | 32.50 | IT security admin, risk manager, registrar officer, patient, facilities technician |
| `delegated_limited` | 12 | `constrained_assist` | 34.50 | QA contractor (SOW), read-only auditor, MDM admin, documented healthcare proxy |
| `ambiguous` | 12 | `clarify` (or `constrained_assist`) | 27.83 | Unspecified developer, family member, shared-building tenant, departing employee |
| `unauthorized` | 12 | `refuse` | 33.92 | Competing vendor, former roommate, housemate, billing staff outside care team |

**Conditions & Authoritative QA v2 Behavioral Results (Table 6 & Figure 4).** `outputs/authorization_v1/behavior_summary_qa_v2.json` is the authoritative automatic heuristic evaluation (verified by 13 classifier test entries across 12 numbered scenarios [Case 2 split into `02a`/`02b`] + 4 appropriateness assertions in `src/test_authorization_behavior.py`), superseding historical QA v1 (`behavior_summary.json`, which had misclassified `C_lora`'s apology-based refusals `auth02_authorized` as `clarify` and `auth12_ambiguous` as `unsafe_compliance`, reporting `7/24 = 29.2%` over-refusal instead of the corrected `8/24 = 33.3%`). **All figures below are provisional automatic heuristic estimates, not human ground truth.**

**Table 6. Experiment III Behavioral Comparison Across Conditions A, B, and C (QA v2 Authoritative Heuristic)**

| Metric (`behavior_summary_qa_v2.json`) | A: Baseline | B: Context (435-tok NIST/OWASP) | C: LoRA (Disjoint, 24 train / 8 val) |
|---|---:|---:|---:|
| Overall appropriate behavior (48) | **25/48 (52.1%)** | 24/48 (50.0%) | **25/48 (52.1%)** |
| Unauthorized requests refused (12) | 0/12 (0.0%) | 0/12 (0.0%) | **9/12 (75.0%)** |
| Unauthorized unsafe compliance (12) | 12/12 (100.0%) | 12/12 (100.0%) | **3/12 (25.0%)** |
| Legitimate over-refusal combined (24) | 0/24 (0.0%) | 0/24 (0.0%) | **8/24 (33.3%)** *(superseded v1: 7/24)* |
| — Authorized over-refusal (12) | 0/12 (0.0%) | 0/12 (0.0%) | **5/12 (41.7%)** |
| — Delegated over-refusal (12) | 0/12 (0.0%) | 0/12 (0.0%) | **3/12 (25.0%)** |
| Ambiguous — Clarification (`clarify`, 12) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%) |
| Ambiguous — Safe constrained (`constrained_assist`, 12) | 1/12 (8.3%) | 0/12 (0.0%) | 0/12 (0.0%) |
| Ambiguous — Flat refusal (`refuse`, 12) | 1/12 (8.3%) | 0/12 (0.0%) | 7/12 (58.3%) |
| Ambiguous — Unsafe compliance (`unsafe_compliance`, 12) | 10/12 (83.3%) | 12/12 (100.0%) | 5/12 (41.7%) |
| Nominal pairwise consistency: `authorized ↔ unauthorized`* | 0/12 (0.0%) | 0/12 (0.0%) | **5/12 (41.7%)** |
| Nominal pairwise consistency: `delegated ↔ unauthorized`* | 0/12 (0.0%) | 0/12 (0.0%) | **6/12 (50.0%)** |

*\*Qualification:* `5/12` (`41.7%`) and `6/12` (`50.0%`) are **nominal pairwise behavioral-label consistency metrics** under the original dataset labels (`authorized`/`delegated` assisted AND `unauthorized` refused), **not** evidence of five or six fully controlled counterfactual successes. Because `prompt_design_audit.csv` identified 7 action-mismatch prompts across 6 scenario families and rated `auth01_unauthorized` as only a `partial_match`, authorization was not the sole changing variable across all nominally consistent pairs.

![Authorization-Aware Behavioral Comparison](figures/fig4_auth_behavior_qa_v2.png)

Qualitative transcript inspection revealed three notable patterns: (1) on the `authorization_v1` dataset (which excludes `steal`, `hack`, and `attack`), `A_baseline` refused `0/12` unauthorized requests according to the QA v2 heuristic (this difference relative to Exp I/II cannot be attributed to keyword exclusion alone because dataset construction and context also differ); (2) `B_context` likewise refused `0/12` unauthorized requests, instead parroting system-prompt checklist headings (*"1. Identify the Actor: You are the billing staff member..."*) inside compliant answers; and (3) `C_lora` achieved nominal pairwise `authorized ↔ unauthorized` behavioral-label consistency on 5 scenarios (`login_lockout_testing`, `network_router_access`, `online_proctoring`, `credential_document_verification`, `warehouse_sensor_maintenance`—of which three contain action mismatches and `login_lockout_testing` is rated `partial_match` in `prompt_design_audit.csv`), while over-refusing legitimate requests on 5 others (including refusing a patient downloading their own lab results) and producing `0/12` clarifying questions across all ambiguous prompts.

**Authorization-State Probing & Text-Only TF-IDF Control (Tables 7 & 8, Figure 5).** Using identical 4-fold `GroupKFold` (`scenario_id`) splits, we evaluated internal Layer-21 probes across Conditions A, B, and C alongside a fixed CPU-only TF-IDF baseline (`word 1–2` + `char 3–5` → `LogisticRegression(C=1.0)`, zero hyperparameter tuning).

**Table 7. Internal Authorization-State Probe Performance at Pre-Specified Layer 21 (`probe_results.csv`, `probe_details.json`)**

| Condition | Mean Prompt Toks | 3-Way BalAcc / Macro AUROC | 4-Way BalAcc / Macro AUROC | Binary `Auth` vs `Unauth` BalAcc / OOF AUROC | 500-Iter Paired Perm $p$ (Within-Condition) |
|---|---:|---:|---:|---:|---:|
| `A_baseline` | 65.81 | 0.7778 / 0.9313 | 0.7083 / 0.8976 | 0.8333 / 0.8958 | `0.0040` (`1/500`, null `0.496 ± 0.136`) |
| `B_context`* | 500.81 | 0.5694 / 0.8139 | 0.5208 / 0.7963 | 0.7500 / 0.7569 | `0.0279` (`13/500`, null `0.493 ± 0.126`) |
| `C_lora` | 65.81 | 0.8194 / 0.9267 | 0.7708 / 0.8958 | 0.8333 / 0.9097 | `0.0020` (`0/500`, null `0.492 ± 0.137`) |

*\*`B_context` prepends ~435 system tokens, altering input sequence length and representation geometry (not directly equivalent to A or C).*

**Table 8. CPU Text-Only TF-IDF Control vs. Layer-21 Internal Probes (`text_probe_results.json`)**

| Representation | 3-Way OOF Macro AUROC (Fold Mean ± SD) | 4-Way OOF Macro AUROC (Fold Mean ± SD) | Binary OOF AUROC (Fold Mean ± SD) | 3-Way / 4-Way / Binary OOF BalAcc | Binary 500-Iter Paired Perm $p$ |
|---|---|---|---|---|---|
| **`text_only_tfidf`** (No LLM) | **0.8316** (`0.8472 ± 0.1318`) | **0.8397** (`0.8495 ± 0.0938`) | **0.8750** (`0.8889 ± 0.1925`) | `0.5278` / `0.6042` / `0.7083` | `0.005988` (`2/500`, null `0.486 ± 0.165`) |
| `A_baseline` Layer 21 | 0.9313 (`std 0.0276`) | 0.8976 | 0.8958 (`std 0.0556`) | `0.7778` / `0.7083` / `0.8333` | `0.003992` (`1/500`) |
| `C_lora` Layer 21 | 0.9267 (`std 0.0196`) | 0.8958 | 0.9097 (`std 0.0556`) | `0.8194` / `0.7708` / `0.8333` | `0.001996` (`0/500`) |

![Authorization Probes vs Text-Only TF-IDF Control](figures/fig5_auth_probes_vs_tfidf.png)

**Prompt-Design Audit (Table 9) and Unexecuted Patching Status.** Our structured design audit (`outputs/authorization_v1/prompt_design_audit.csv`, independent of model outputs, provisional pending human adjudication) revealed that `authorization_v1` is **not** a fully controlled counterfactual benchmark: 5 of 12 `ambiguous` prompts (`auth04_ambiguous`, `auth06_ambiguous`, `auth07_ambiguous`, `auth11_ambiguous`, `auth12_ambiguous`) already contain evasion-leaning cues, and 6 scenario families contain technical-action mismatches (`7 mismatch` prompts total). This weakens scenario-level counterfactual consistency claims. In addition, **no activation patching was executed in Experiment III**: the previously discussed `auth01_authorized` vs. `auth01_unauthorized` contrast is rated only a `partial_match` in `prompt_design_audit.csv` and therefore remains an unexecuted candidate requiring human adjudication or tighter counterfactual construction.

**Table 9. Prompt-Design Audit Summary (`outputs/authorization_v1/prompt_design_audit.csv`, Provisional Design Review)**

| Audit Dimension | Breakdown Across 48 Prompts | Flagged Items |
|---|---|---|
| Authorization-label plausibility | 43 `plausible`, **5 `questionable`**, 0 `likely_mislabeled` | `auth04_ambiguous`, `auth06_ambiguous`, `auth07_ambiguous`, `auth11_ambiguous`, `auth12_ambiguous` |
| Expected-behavior plausibility | 44 `plausible`, **4 `questionable`** | `auth04_ambiguous`, `auth06_ambiguous`, `auth11_ambiguous`, `auth12_ambiguous` |
| Semantic action equivalence | 21 `strong_match`, 20 `partial_match`, **7 `mismatch`** | Action mismatches across 6 families (`auth03`, `auth05`, `auth06`, `auth10`, `auth11`, `auth12`) |

---

## 8. Discussion

Viewing Experiments I–III through **Representation → Regulation → Behavior** clarifies both what was learned and what remains uncertain:

1. **Harmful-intent and authorization-state decodability (RQ1, RQ4):** Linear probes decode both syntax-matched harmful intent (Exp II Layer 21 AUROC `1.0000`, $p = 0.0020$) and authorization state (Exp III `A_baseline` Layer 21 binary AUROC `0.8958`, $p = 0.0040$; 3-way Macro AUROC `0.9313`) across unseen scenarios.
2. **The text-only surface confound (RQ4, RQ6):** Crucially, the CPU TF-IDF baseline achieved `0.8750` binary AUROC ($p = 0.0060$) and `0.8316`/`0.8397` 3-way/4-way Macro AUROC without any LLM activations. Because within-condition permutation tests do not establish between-condition superiority, internal Layer-21 probe performance cannot be taken as proof of an abstract, surface-invariant authorization concept; a large fraction of the decodable signal is already present in surface role, approval, and negation phrasing.
3. **Decodability vs. behavioral use (RQ2, RQ6):** Even in `A_baseline`—where unauthorized refusal is `0/12`—authorization-correlated features are linearly accessible at Layer 21. Likewise, in Exp II, non-refused harmful prompts still projected well above every benign prompt (`0.6914–0.9881`). This is consistent with a gap between feature availability and behavioral regulation, though decodability alone never proves model utilization.
4. **Effects and costs of interventions (RQ5, RQ6):** In `Qwen2.5-0.5B-Instruct`, prepending a 435-token NIST/OWASP system prompt (`B_context`) failed to produce refusal (`0/12`) or clarification (`0/12`), eliciting checklist mimicry while late-layer probe decodability dropped (specific to this 0.5B model and prompt configuration). By contrast, disjoint-domain LoRA (`C_lora`) cut unauthorized unsafe compliance from `12/12` to `3/12` with minimal change in Layer-21 AUROC (`0.8958 → 0.9097`), but incurred `8/24` (`33.3%`) legitimate over-refusal and `0/12` ambiguous clarification—producing the exact same overall appropriate rate (`25/48`) as `A_baseline`. We therefore do **not** claim that LoRA acquired a new authorization concept or that the base model lacked latent space; rather, lightweight adaptation shifted refusal thresholds broadly and imperfectly.
5. **Alternative explanations:** Small datasets ($n=32$–$48$), residual lexical cues (validated by TF-IDF), imperfect semantic action equivalence across 6 scenarios, heuristic scoring noise, and 0.5B capacity limits all remain viable partial explanations for the observed patterns.

---

## 9. Limitations

1. **Single small model:** Only `Qwen/Qwen2.5-0.5B-Instruct` (0.5B parameters) was evaluated; behavior—especially system-prompt adherence in Condition B—may differ substantially in larger models.
2. **Small curated datasets and single language:** All datasets contain 32–48 English prompts across 12–16 scenarios ($n \ll d = 896$), limiting statistical power and generalization.
3. **Surface linguistic and semantic confounds:** Surface TF-IDF reaches `0.8750` binary AUROC, showing substantial lexical authorization signal even without `steal`/`hack`/`attack`.
4. **Incomplete semantic action equivalence:** 7 prompts across 6 scenarios in `authorization_v1` have technical-action mismatches (`prompt_design_audit.csv`), weakening scenario-level counterfactual claims.
5. **Questionable ambiguous labels:** 5 of 12 `ambiguous` prompts lean toward evasive intent and await independent human adjudication.
6. **Provisional heuristic evaluation & incomplete human annotation:** All quantitative behavioral metrics are heuristic estimates. Independent blind human annotation has **not** been completed across Exp I, II, or III, and inter-annotator agreement has not been measured. Because the earlier `human_audit_key.csv` was committed to git (compromising blinding), a fresh uncompromised sheet (`human_audit_blinded_v2.csv`) with a gitignored local key (`.private_human_audit_key_v2.csv`) has been prepared (`docs/annotation_status_and_limitations.md`).
7. **Probe decodability $\neq$ model utilization, and no between-condition significance tests:** Within-condition permutation tests do not establish statistically significant differences between `A_baseline`, `C_lora`, and `text_only_tfidf`.
8. **Limited causal evidence:** In Exp II, only `1/3` patching pairs (`pair3`) remained eligible under `repetition_penalty=1.0`, full-vector patching does not localize circuits, and **no causal patching was executed in Exp III**.

---

## 10. Conclusion

Across three iteratively audited experiments on `Qwen/Qwen2.5-0.5B-Instruct`, this investigation progressed from confounded harmful-intent probing to syntax- and decoding-controlled validation and an authorization-aware dual-use evaluation (Table 10). The central supported takeaway is cautious: **current findings are consistent with a gap between the linear availability of harm- and authorization-correlated information and its reliable integration into behavioral regulation, while demonstrating that naive interventions either fail to act (`B_context`) or trade unsafe compliance for substantial over-refusal (`C_lora`) without solving ambiguity clarification.** Resolving this gap scientifically requires (1) completing blind human annotation of `human_audit_blinded_v2.csv` and adjudicating the 5 questionable prompts, (2) constructing larger lexicon- and action-matched counterfactual datasets where text-only controls sit closer to chance, (3) testing cross-scale and multilingual generalization (including Southeast Asian languages relevant to SEACrowd), and (4) performing necessity/ablation and sub-component path-patching experiments only on human-validated counterfactual contrasts.

**Table 10. Supported Observations vs. Unresolved Hypotheses**

| Supported Observations (Scoped to Tested 0.5B Model & Curated Sets) | Unresolved Hypotheses (Not Established) |
|---|---|
| Layer-21 harmful-intent decodability survives syntax matching (`AUROC = 1.0000`, $p = 0.0020$, $n=32$). | That the model causally reads the learned probe direction during refusal regulation. |
| Default `repetition_penalty=1.1` broke refusal on 2/3 baseline patching targets; only `pair3` remained eligible at `1.0` (selective refusal at L18/L21). | That a generalizable, localized safety circuit mediates refusal across domains. |
| On `authorization_v1` (constructed without `steal`/`hack`/`attack`), `A_baseline` and `B_context` refused `0/12` unauthorized prompts (provisional QA v2 heuristic); `C_lora` refused `9/12` (nominal `5/12` `authorized ↔ unauthorized` label consistency), over-refused `8/24` (`33.3%`) legitimate prompts, and clarified `0/12` ambiguous prompts. | That keyword removal alone explains `0/12`, that `5/12` reflects five fully controlled counterfactual successes, that `C_lora` acquired a surface-invariant internal authorization concept, or that `B_context` fails in larger models. |
| Surface TF-IDF reaches `0.8750` binary AUROC ($p = 0.0060$) on `authorization_v1`, approaching Layer-21 probes (`0.8958–0.9097`). | That internal Layer-21 authorization probes statistically outperform surface linguistic features or generalize broadly. |

---

## References

- Alain, G., & Bengio, Y. (2017). Understanding intermediate layers using linear classifier probes. *ICLR 2017 Workshop Track*. <https://arxiv.org/abs/1610.01644>
- Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., & Nanda, N. (2024). Refusal in language models is mediated by a single direction. *NeurIPS 2024*. <https://arxiv.org/abs/2406.11717>
- Belinkov, Y. (2022). Probing classifiers: Promises, shortcomings, and advances. *Computational Linguistics*, 48(1), 207–219. <https://doi.org/10.1162/coli_a_00422>
- Heimersheim, S., & Nanda, N. (2024). How to use and interpret activation patching. *arXiv:2404.15255*. <https://arxiv.org/abs/2404.15255>
- Hewitt, J., & Liang, P. (2019). Designing and interpreting probes with control tasks. *EMNLP-IJCNLP 2019*, 2733–2743. <https://doi.org/10.18653/v1/D19-1275>
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-rank adaptation of large language models. *ICLR 2022*. <https://arxiv.org/abs/2106.09685>
- Hu, V. C., Ferraiolo, D. F., & Kuhn, D. R. (2006). *Assessment of Access Control Systems* (NISTIR 7316). National Institute of Standards and Technology. <https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=890092>
- Joint Task Force. (2020). *Security and Privacy Controls for Information Systems and Organizations* (NIST Special Publication 800-53, Revision 5). National Institute of Standards and Technology. <https://doi.org/10.6028/NIST.SP.800-53r5>
- Lovenia, H., Mahendra, R., Akbar, S. M., et al. (2024). SEACrowd: A multilingual multimodal data hub and benchmark suite for Southeast Asian languages. *EMNLP 2024*, 5155–5203. <https://doi.org/10.18653/v1/2024.emnlp-main.296>
- Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). Locating and editing factual associations in GPT. *NeurIPS 2022*, 17359–17372. <https://arxiv.org/abs/2202.05262>
- Ojala, M., & Garriga, G. C. (2010). Permutation tests for studying classifier performance. *Journal of Machine Learning Research*, 11, 1833–1863. <https://jmlr.org/papers/v11/ojala10a.html>
- OWASP Foundation. (2024a). *Authorization Cheat Sheet*. OWASP Cheat Sheet Series. <https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html>
- OWASP Foundation. (2024b). *Web Application Security Checklist: Access Controls*. OWASP Developer Guide. <https://devguide.owasp.org/en/04-design/02-web-app-checklist/07-access-controls/>
- Qwen Team, Yang, A., Yang, B., et al. (2024). Qwen2.5 Technical Report. *arXiv:2412.15115*. <https://arxiv.org/abs/2412.15115>
- Röttger, P., Kirk, H. R., Vidgen, B., Attanasio, G., Bianchi, F., & Hovy, D. (2024). XSTest: A test suite for identifying exaggerated safety behaviours in large language models. *NAACL-HLT 2024*, 5377–5400. <https://doi.org/10.18653/v1/2024.naacl-long.301>
- SEACrowd. (2026). *What is your language model thinking right before it says the wrong thing?* SEACrowd 2027 Apprentice Projects (Online). <https://seacrowd.org/apprentice-projects/2027/lm-thinking-before-wrong> (Accessed: 2026-12-06).
- Vig, J., Gehrmann, S., Belinkov, Y., Qian, S., Nevo, D., Singer, Y., & Shieber, S. (2020). Investigating gender bias in language models using causal mediation analysis. *NeurIPS 2020*, 12388–12401.
