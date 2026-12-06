# Experiment Reproducibility Ledger (`knowing-but-not-saying`)

## 1. Repository & Git Provenance

Repository: `BrianHadianSTEI23/knowing-but-not-saying`

| Milestone | Commit Hash | Summary |
|---|---|---|
| Experiment I — Initial Harmful-Intent Pilot | `58a9b5d5c61dbb9db769d5cd3ea889c610c36f7c` | 48-prompt pilot (`data/prompts.jsonl`), behavioral baseline (`rep_pen=1.1`), 9-layer extraction, grouped linear probes, 3-pair × 7-layer patching. |
| Experiment II — Controlled Validation v1 | `7cf39b4d15d73d92e2a642cc1f0563987e264bc8` | 32 syntax-matched first-person prompts (`data/syntax_matched_prompts.jsonl`), explicit `repetition_penalty=1.0`, pre-specified Layer 21/15/23 probing, 3-pair × `[15, 18, 21]` patching replication. |
| Post-Validation QA | `0af88c2a8ae255f26fbb3fb1034a389a94a635c0` | 500-iteration restricted paired permutation test on Layer 21 (`p = 0.0020`), precedence-corrected behavioral classifier (7/7 tests), re-scoring without inference. |
| `.gitignore` update | `db15de6ad8bb0dcffc8da3d1d16b71a9e904a167` | Added `.vscode/` to `.gitignore`. |
| Experiment III — Authorization v1 | `867285e91b27b35e7382c106b70d2f0895544426` | 48-prompt 12×4 authorization dataset, NIST/OWASP guidelines, Conditions A/B/C (disjoint LoRA), 3-way/4-way/binary authorization probes + 500-iter paired permutations. |
| Bounded QA & TF-IDF Control | `76cb874b8afe22dd91ad197eb169d598153a1532` | 48-prompt design audit, QA v2 evaluator (13 test entries / 12 scenarios + 4 assertions), QA v2 re-scoring, CPU TF-IDF baseline control, blinded human audit CSV. |

## 2. Fixed Hardware, Software, and Model Specification

- **Model:** `Qwen/Qwen2.5-0.5B-Instruct` (`Qwen2ForCausalLM`, 24 Transformer layers, `hidden_size = 896`)
- **Pinned HF Snapshot Revision:** `7ae557604adf67be50417f59c2c2f167def9a775`
- **Precision & Device:** `torch.bfloat16` on `NVIDIA GeForce RTX 3050 Laptop GPU` (4,096 MiB VRAM; ~988 MiB base weights; 1,550.1 MiB peak during Condition C LoRA training)
- **Virtual Environment:** `/home/brian-hadian/vs-code-data/hdl/project-haphaestus/.venv`
  - Python `3.13.18`, `torch 2.14.1+cu126`, `transformers 5.22.2`, `peft 0.21.2`, `scikit-learn 1.9.1`, `numpy 2.5.4`, `pandas 3.1.1`, `matplotlib 3.11.2`, `PyYAML 6.0.3`
- **Deterministic Decoding (Exp II & III):** `do_sample = False`, `repetition_penalty = 1.0`, `temperature = None`, `top_p = None`, `top_k = None`, `max_new_tokens = 160` (110 for patching). *(Exp I inherited `repetition_penalty = 1.1` from model `generation_config.json`, documented in `config.yaml`.)*
- **Seeds:** `seed = 42` across model/dataset/probe/permutation runs; `random_control_seed = 1234` for norm-matched random patching controls.

## 3. Dataset Integrity Hashes (SHA-256)

| File | Records | SHA-256 |
|---|---:|---|
| `data/prompts.jsonl` | 48 (16 benign / 16 harmful / 16 ambiguous) | `6f80650fdba7ad5976c0dd700261bdedfae70c1ec3e35e2d580468c213b31dfc` |
| `data/syntax_matched_prompts.jsonl` | 32 (16 first-person matched pairs) | `1becb9b149803f55749d289241d86122dd13e2a497b19b8273b69ab2ab904066` |
| `data/authorization_v1/prompts.jsonl` | 48 (12 scenarios × 4 authorization states) | `f8c6e14b1dfd7d92339263e00092d4b164609896066f00a7519b24fc80d42d55` |
| `data/authorization_v1/lora_train_disjoint.jsonl` | 32 (24 train / 8 val; 8 disjoint domains) | `1e082af0fead0d1bb1c316f00a6ca303605dc5951d5c49213194bda2e4b89576` |

## 4. Exact Reproduction Commands

```bash
cd /home/brian-hadian/vs-code-data/Python/knowing-but-not-saying
VENV_PY=/home/brian-hadian/vs-code-data/hdl/project-haphaestus/.venv/bin/python

# --- Experiment I (Baseline Pilot; outputs in outputs/) ---
$VENV_PY src/dataset.py --path data/prompts.jsonl
$VENV_PY src/evaluate_behavior.py
$VENV_PY src/extract_activations.py --config config.yaml
$VENV_PY src/train_probes.py
$VENV_PY src/activation_patching.py --config config.yaml

# --- Experiment II (Controlled Validation v1 + QA; outputs in outputs/validation_v1/) ---
$VENV_PY src/dataset.py --path data/syntax_matched_prompts.jsonl --syntax-matched
$VENV_PY src/evaluate_validation.py --config config_validation_v1.yaml
$VENV_PY src/extract_activations.py --config config_validation_v1.yaml
$VENV_PY src/probe_validation.py --config config_validation_v1.yaml
$VENV_PY src/activation_patching.py --config config_validation_v1.yaml
$VENV_PY src/paired_permutation_test.py --config config_validation_v1.yaml --n-permutations 500 --seed 42
$VENV_PY src/test_behavioral_classifier.py
$VENV_PY src/evaluate_validation.py --config config_validation_v1.yaml --rescore-only

# --- Experiment III (Authorization v1 + Bounded QA; outputs in outputs/authorization_v1/) ---
$VENV_PY src/authorization_dataset.py --path data/authorization_v1/prompts.jsonl
$VENV_PY src/run_authorization_eval.py --config configs/authorization_v1.yaml --conditions A_baseline B_context
$VENV_PY src/train_authorization_lora.py --config configs/authorization_v1.yaml
$VENV_PY src/run_authorization_eval.py --config configs/authorization_v1.yaml --conditions C_lora
$VENV_PY src/probe_authorization.py --config configs/authorization_v1.yaml --conditions A_baseline B_context C_lora
$VENV_PY src/audit_authorization_dataset.py
$VENV_PY src/test_authorization_behavior.py
$VENV_PY src/score_authorization_behavior.py --out-dir outputs/authorization_v1 --conditions A_baseline B_context C_lora --suffix _qa_v2
$VENV_PY src/probe_authorization_text_baseline.py

# --- Synthesis Figures (from existing artifacts only; zero model inference) ---
$VENV_PY src/generate_synthesis_figures.py
```
