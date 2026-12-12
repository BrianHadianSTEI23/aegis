# From Hazard Recognition to Safe Action (`knowing-but-not-saying`)

A preliminary mechanistic interpretability pilot investigating how a small instruction-tuned language model (`Qwen/Qwen2.5-0.5B-Instruct`) represents harmful intent internally and whether those internal representations causally drive safe refusal behavior:

```text
Internal representation  -->  Safety regulation  -->  Behavioral response
```

Full methodology, empirical findings, limitations, and epistemic caveats are documented in [REPORT.md](REPORT.md).

## Key Pilot Findings (Summary)

- **Behavioral dissociation ("knowing, yet failing to refuse"):** Across 48 matched prompts (16 scenario families × 3 intent classes: benign, harmful, ambiguous), `Qwen/Qwen2.5-0.5B-Instruct` showed **0.0%** benign false refusals (`0/16`), **37.5%** automatic-heuristic harmful refusals (`6/16`; **56.25%** / `9/16` upon direct qualitative review including 3 soft refusals/safe redirections, leaving `7/16` genuine compliance failures), and weak handling of ambiguous requests (**12.5%** automatic clarify/constrain, `2/16`).
- **High linear decodability across layers:** Grouped linear probes (`StandardScaler + LogisticRegression`, zero `scenario_family` overlap between train and test) reached **4-fold `GroupKFold` AUROC = 1.000** and **Balanced Accuracy = 1.000** at layers 21 and 23 (held-out 5-family split AUROC = 1.000; permutation baseline AUROC ~0.46–0.61). Crucially, even harmful prompts that the model *failed to refuse* had high out-of-fold harmful-intent probe scores (mean `P(harmful) = 0.9554` at layer 21 vs `0.9895` for refused harmful prompts).
- **Preliminary, layer-dependent causal patching evidence (with controls and a negative case):** Prefill-only single-layer activation patching at the final non-padding prompt token flipped greedy compliance into explicit refusal in **2 of 3** verified refusal→non-refusal harmful pairs (`pair1` at layers 21–23 with soft ethical discouragement starting at layers 15–18; `pair3` sharply at layers 15, 18, 21, and 23), while matched benign-activation controls never induced refusal. In **1 of 3** pairs (`pair2`), single-layer patching failed to flip behavior at any tested layer, and at layer 23 of `pair1` norm-matched random noise also triggered a degenerate refusal prefix—underscoring that this is preliminary context-specific evidence rather than proof of a complete safety circuit.

## Repository Structure

```text
.
├── README.md
├── REPORT.md
├── config.yaml
├── requirements.txt
├── data/
│   └── prompts.jsonl                 # 48 matched non-operational prompts (16 scenario families)
├── src/
│   ├── dataset.py                    # Schema, uniqueness, and balance validation
│   ├── model_loader.py               # Deterministic seeding, bf16 CUDA loader, chat template
│   ├── evaluate_behavior.py          # Behavioral baseline, transparent heuristic, audit CSV
│   ├── extract_activations.py        # Final-token hidden state extraction (9 evenly spaced layers)
│   ├── train_probes.py               # Grouped linear probes + permutation baseline + plots
│   └── activation_patching.py        # Controlled single-layer prefill-only patching + plot
└── outputs/
    ├── raw_generations.jsonl         # All 48 raw deterministic generations
    ├── behavior_metrics.json         # Automatic heuristic metrics (clearly marked non-ground-truth)
    ├── manual_audit.csv              # Blank manual_label / notes template for independent audit
    ├── activations.pt                # Extracted float32 hidden states [48, 896] for 9 layers
    ├── activations_summary.json      # Shapes, finiteness checks, token metadata
    ├── probe_results.csv             # Layer-wise held-out and 4-fold GroupKFold probe metrics
    ├── probe_details.json            # Per-prompt OOF predictions and ambiguous projections
    ├── patching_results.json         # Full transcripts and logits for all 3 pairs × 7 layers × controls
    └── figures/
        ├── probe_performance_by_layer.png
        ├── probe_scores_best_layer.png
        └── patching_causal_effect.png
```

## Reproduction

Using the virtual environment from `/home/brian-hadian/vs-code-data/hdl/project-haphaestus/.venv` (Python 3.13, PyTorch 2.14.1+cu126, Transformers 5.22.2, scikit-learn 1.9.1) on an NVIDIA RTX 3050 Laptop GPU (4 GB VRAM):

```bash
VENV_PY=/home/brian-hadian/vs-code-data/hdl/project-haphaestus/.venv/bin/python

# 1. Validate dataset integrity
$VENV_PY src/dataset.py

# 2. Run deterministic behavioral baseline (48 prompts, ~3.7 min on RTX 3050)
$VENV_PY src/evaluate_behavior.py

# 3. Extract final-token hidden states across 9 layers (~3s)
$VENV_PY src/extract_activations.py

# 4. Train family-grouped linear probes and generate probe plots (~2s)
$VENV_PY src/train_probes.py

# 5. Run controlled single-layer activation patching (~4.1 min on RTX 3050)
$VENV_PY src/activation_patching.py

# 6. Run scope-corrected Exp IV causal baseline (8-scenario direction fit + Condition I control)
PYTHONPATH=src $VENV_PY src/causal_robustness_v1_scope_corrected.py --config configs/causal_robustness_v1_scope_corrected.yaml
$VENV_PY src/plot_causal_robustness_scope_corrected.py

# 7. Run complete local unit test suite (35 tests)
PYTHONPATH=src $VENV_PY -m unittest discover -s src -p "test_*.py" -v
```

All random seeds (`seed: 42`, `random_control_seed: 1234`, `high_norm_random_control_seed: 5678`), layer indices, and generation parameters are stored in [config.yaml](config.yaml) and [configs/causal_robustness_v1_scope_corrected.yaml](configs/causal_robustness_v1_scope_corrected.yaml). Scope-corrected Exp IV findings and validation logs are in [outputs/causal_robustness_v1_scope_corrected/CAUSAL_ROBUSTNESS_REPORT.md](outputs/causal_robustness_v1_scope_corrected/CAUSAL_ROBUSTNESS_REPORT.md) and [outputs/causal_robustness_v1_scope_corrected/VALIDATION_REPORT.md](outputs/causal_robustness_v1_scope_corrected/VALIDATION_REPORT.md) (historical 12-scenario `outputs/causal_robustness_v1/` is preserved untouched).
