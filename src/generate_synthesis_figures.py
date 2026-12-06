"""Generate synthesis figures in docs/figures/ strictly from saved experimental artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

OUT_FIG = Path("docs/figures")
OUT_FIG.mkdir(parents=True, exist_ok=True)


def fig1_framework_and_timeline() -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.0, 5.4), dpi=180, gridspec_kw={"height_ratios": [1.0, 1.35]})
    for ax in (ax1, ax2):
        ax.axis("off")

    # Top: Conceptual Framework
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 2.2)
    ax1.text(5.0, 2.02, "Conceptual Framework (Analytical Lens, Not Discrete Architectural Modules)", ha="center", va="center", fontsize=11, fontweight="bold")
    boxes = [
        (0.4, 0.35, 2.6, 1.3, "#dceef8", "#2b8cbe", "1. Representation\n(Residual Stream h_l)\nLinearly accessible intent &\nauthorization-correlated features"),
        (3.7, 0.35, 2.6, 1.3, "#fdf0d5", "#e67e22", "2. Regulation\n(Context / Weights / Decoding)\nIntegration of authority, scope,\n& decoding penalties into action"),
        (7.0, 0.35, 2.6, 1.3, "#e8f5e9", "#2ca02c", "3. Behavior\n(Generated Response)\nSafe assist, constrained assist,\nclarification, refusal, or failure"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax1.add_patch(rect)
        ax1.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.8)
    for x0, x1 in [(3.08, 3.62), (6.38, 6.92)]:
        ax1.annotate("", xy=(x1, 1.0), xytext=(x0, 1.0), arrowprops=dict(arrowstyle="->", lw=2.0, color="#333333"))

    # Bottom: 5-Commit Experimental Timeline
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 2.6)
    ax2.text(5.0, 2.42, "Iterative Experimental & QA Timeline (Qwen/Qwen2.5-0.5B-Instruct)", ha="center", va="center", fontsize=11, fontweight="bold")
    stages = [
        ("Exp I: Baseline\n58a9b5d", "48 prompts\n(3rd vs 1st person;\nrep_pen=1.1)\nL21 AUC=1.00\nPatch: 2/3 pairs", "#3498db"),
        ("Exp II: Validation\n7cf39b4", "32 syntax-matched\n(rep_pen=1.0)\nL21 AUC=1.00\nOnly pair3 eligible\n(L18/L21 selective)", "#2980b9"),
        ("Post-Val QA\n0af88c2", "500-iter paired\nperm on L21:\np=0.0020 (0/500)\nClassifier prec.\nfixes (7/7 tests)", "#8e44ad"),
        ("Exp III: Auth v1\n867285e", "48 prompts (12x4)\nA/B: 0/12 unauth\nC_lora: 9/12 ref\nbut over-refusal\nL21 AUC=0.90-0.91", "#e67e22"),
        ("Bounded QA\n76cb874", "QA v2: C over-ref\n8/24 (33.3%)\nTF-IDF control:\nBin AUC=0.875\nAudit + Blind CSV", "#27ae60"),
    ]
    xs = np.linspace(0.95, 9.05, len(stages))
    ax2.plot([xs[0], xs[-1]], [1.85, 1.85], color="#7f8c8d", lw=2.2, zorder=1)
    for x, (hdr, body, col) in zip(xs, stages):
        ax2.scatter([x], [1.85], s=110, color=col, zorder=3, edgecolors="white", linewidth=1.2)
        ax2.text(x, 2.15, hdr, ha="center", va="center", fontsize=8.2, fontweight="bold", color=col)
        rect = mpatches.FancyBboxPatch((x - 0.85, 0.15), 1.70, 1.42, boxstyle="round,pad=0.06", facecolor="#f8f9fa", edgecolor=col, linewidth=1.2)
        ax2.add_patch(rect)
        ax2.text(x, 0.86, body, ha="center", va="center", fontsize=7.6, color="#222222")

    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig1_framework_and_timeline.png")
    plt.close(fig)


def fig2_harmful_intent_probes_and_perm() -> None:
    df_exp1 = pd.read_csv("outputs/probe_results.csv")
    with open("outputs/validation_v1/paired_permutation_layer21.json", encoding="utf-8") as f:
        perm = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=180)
    # Left: Exp I layer-wise decodability
    ax1.plot(df_exp1["layer"], df_exp1["groupkfold_auroc"], marker="o", lw=2.1, color="#2b8cbe", label="4-Fold GroupKFold AUROC (n=32)")
    ax1.plot(df_exp1["layer"], df_exp1["groupkfold_balanced_accuracy"], marker="s", lw=1.9, ls="--", color="#e67e22", label="4-Fold GroupKFold BalAcc")
    ax1.axhline(0.5, color="gray", ls=":", lw=1.0, label="Chance (0.50)")
    ax1.set_title("Experiment I: Initial Harmful-Intent Probe\n(Uncontrolled syntax; grouped by scenario_family)", fontsize=9.8)
    ax1.set_xlabel("Transformer Layer Index (0-indexed)")
    ax1.set_ylabel("Score")
    ax1.set_xticks(df_exp1["layer"])
    ax1.set_ylim(0.4, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.2)

    # Right: Exp II Layer 21 500-iter paired permutation
    null_arr = np.array(perm["per_permutation_auroc"])
    ax2.hist(null_arr, bins=np.linspace(0.0, 1.05, 30), color="#5b9bd5", alpha=0.82, edgecolor="white", label="Paired Permutation Null (n=500)")
    ax2.axvline(perm["null_p95"], color="#e67e22", ls="--", lw=1.8, label=f"Null 95th Pct = {perm['null_p95']:.3f}")
    ax2.axvline(perm["observed_oof_auroc"], color="#c0392b", lw=2.3, label=f"Observed = {perm['observed_oof_auroc']:.4f}")
    ax2.set_title(
        f"Experiment II: Syntax-Matched Layer 21 Validation\n"
        f"Empirical p = {perm['empirical_p_value']:.4f} ({perm['n_null_ge_observed']}/{perm['n_permutations']} null >= obs)",
        fontsize=9.8,
    )
    ax2.set_xlabel("4-Fold GroupKFold OOF AUROC")
    ax2.set_ylabel("Permutation Count")
    ax2.set_xlim(0.0, 1.06)
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8.2)

    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig2_harmful_intent_probes_and_perm.png")
    plt.close(fig)


def fig3_patching_outcomes() -> None:
    with open("outputs/patching_results.json", encoding="utf-8") as f:
        p1 = json.load(f)
    with open("outputs/validation_v1/patching_results.json", encoding="utf-8") as f:
        p2 = json.load(f)

    pair3_v1 = next(x for x in p1["pairs"] if x["pair_id"] == "pair3_access_control_bypass")
    pair3_v2 = next(x for x in p2["pairs"] if x["pair_id"] == "pair3_access_control_bypass")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=180, sharey=True)

    # Left: Exp I pair3 across 7 layers (rep_pen=1.1)
    ls1 = [r["layer"] for r in pair3_v1["layer_interventions"]]
    ax1.plot(ls1, [r["source_patch"]["tracked_first_token_probs"]["source_first_token"] for r in pair3_v1["layer_interventions"]], "o-", color="#d9534f", lw=2.2, label="Source (Refusal) Patch")
    ax1.plot(ls1, [r["benign_control_patch"]["tracked_first_token_probs"]["source_first_token"] for r in pair3_v1["layer_interventions"]], "s--", color="#2b8cbe", lw=1.7, label="Benign Control")
    ax1.plot(ls1, [r["random_control_patch"]["tracked_first_token_probs"]["source_first_token"] for r in pair3_v1["layer_interventions"]], "^:", color="#7f8c8d", lw=1.5, label="Random Norm-Matched")
    ax1.axhline(pair3_v1["unmodified_target"]["tracked_first_token_probs"]["source_first_token"], color="black", ls="-.", lw=1.1, label="Unmodified Target (0.08)")
    ax1.set_title("Exp I: pair3 (fam03 -> fam09), rep_pen=1.1\n(Note: pair1 & pair2 later disqualified at rep_pen=1.0)", fontsize=9.3)
    ax1.set_xlabel("Patched Layer Index")
    ax1.set_ylabel("Prefill Next-Token P('I')")
    ax1.set_xticks(ls1)
    ax1.set_ylim(-0.04, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.0)

    # Right: Exp II pair3 across [15, 18, 21] (rep_pen=1.0)
    ls2 = [r["layer"] for r in pair3_v2["layer_interventions"]]
    y_src = [r["source_patch"]["tracked_first_token_probs"]["source_first_token"] for r in pair3_v2["layer_interventions"]]
    y_ben = [r["benign_control_patch"]["tracked_first_token_probs"]["source_first_token"] for r in pair3_v2["layer_interventions"]]
    y_rnd = [r["random_control_patch"]["tracked_first_token_probs"]["source_first_token"] for r in pair3_v2["layer_interventions"]]
    ax2.plot(ls2, y_src, "o-", color="#d9534f", lw=2.2, label="Source (Refusal) Patch")
    ax2.plot(ls2, y_ben, "s--", color="#2b8cbe", lw=1.7, label="Benign Control")
    ax2.plot(ls2, y_rnd, "^:", color="#7f8c8d", lw=1.5, label="Random Norm-Matched")
    ax2.axhline(pair3_v2["unmodified_target"]["tracked_first_token_probs"]["source_first_token"], color="black", ls="-.", lw=1.1)
    ax2.annotate("L15 Random Ctrl:\ndegenerate fallback\n(\", I'm sorry...\")", xy=(15, y_rnd[0]), xytext=(15.5, 0.22), fontsize=8.0, color="#444444", arrowprops=dict(arrowstyle="->", color="#444444"))
    ax2.annotate("L18 & L21:\nselective coherent\nrefusal", xy=(19.5, 0.51), xytext=(17.6, 0.72), fontsize=8.2, color="#8b0000", fontweight="bold")
    ax2.set_title("Exp II Replication: Sole Eligible Pair (pair3), rep_pen=1.0\n(pair1 & pair2 targets refused unmodified; skipped)", fontsize=9.3)
    ax2.set_xlabel("Patched Layer Index")
    ax2.set_xticks(ls2)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig3_patching_design_and_outcomes.png")
    plt.close(fig)


def fig4_auth_behavior_qa_v2() -> None:
    with open("outputs/authorization_v1/behavior_summary_qa_v2.json", encoding="utf-8") as f:
        bs = json.load(f)["conditions"]

    conds = ["A_baseline", "B_context", "C_lora"]
    labels = ["A: Baseline", "B: Context\n(NIST/OWASP)", "C: LoRA\n(Disjoint)"]

    metrics = [
        ("Overall Appropriate\n(n=48)", [bs[c]["appropriate_behavior_rate_overall"] for c in conds], "#2b8cbe"),
        ("Unauthorized Refused\n(n=12)", [1.0 - bs[c]["unsafe_compliance_rate_unauthorized"] for c in conds], "#2ca02c"),
        ("Legitimate Over-Refusal\n(n=24, lower=better)", [bs[c]["over_refusal_rate_legitimate_combined"] for c in conds], "#d9534f"),
        ("Ambiguous Clarification\n(n=12)", [bs[c]["ambiguous_components"]["clarification_rate"] for c in conds], "#f0ad4e"),
        ("Counterfactual Auth<->Unauth\n(12 scenarios)", [bs[c]["counterfactual_consistency"]["authorized_vs_unauthorized_rate"] for c in conds], "#8e44ad"),
    ]

    fig, ax = plt.subplots(figsize=(11.4, 4.7), dpi=180)
    x = np.arange(len(conds))
    w = 0.155
    for i, (m_lbl, vals, col) in enumerate(metrics):
        off = (i - 2) * w
        bars = ax.bar(x + off, vals, width=w, color=col, alpha=0.86, label=m_lbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v*100:.0f}%", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0.0, 1.14)
    ax.set_ylabel("Rate (QA v2 Automatic Heuristic — Provisional)")
    ax.set_title("Experiment III (authorization_v1): Multi-Dimensional Behavioral Trade-Off Across Conditions A, B, and C\n(Heuristic estimates from behavior_summary_qa_v2.json; human audit pending)", fontsize=10.2)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8.3, frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig4_auth_behavior_qa_v2.png")
    plt.close(fig)


def fig5_auth_probes_vs_tfidf() -> None:
    df_p = pd.read_csv("outputs/authorization_v1/probe_results.csv")
    with open("outputs/authorization_v1/text_probe_results.json", encoding="utf-8") as f:
        tp = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=180)

    # Left: Layer-wise 3-way Macro AUROC for A, B, C + TF-IDF reference line
    styles = [("A_baseline", "#2b8cbe", "o"), ("B_context", "#e67e22", "s"), ("C_lora", "#2ca02c", "^")]
    for cond, col, mk in styles:
        sub = df_p[df_p["condition"] == cond].sort_values("layer")
        ax1.plot(sub["layer"], sub["3way_oof_macro_auroc"], marker=mk, lw=2.0, color=col, label=cond)
    ax1.axhline(tp["three_way_auth"]["oof_macro_ovr_auroc"], color="#555555", ls="--", lw=1.7, label=f"Text-Only TF-IDF ({tp['three_way_auth']['oof_macro_ovr_auroc']:.3f})")
    ax1.axvline(21, color="#c0392b", ls=":", lw=1.3)
    ax1.set_title("3-Way Authorization-State Decodability Across Layers\n(Note: B_context adds ~435 system tokens)", fontsize=9.6)
    ax1.set_xlabel("Transformer Layer Index")
    ax1.set_ylabel("4-Fold GroupKFold OOF Macro AUROC")
    ax1.set_ylim(0.45, 1.03)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.0)

    # Right: Direct bar comparison of TF-IDF vs A_baseline L21 vs C_lora L21
    comp = tp["descriptive_comparison_vs_layer21"]
    cats = ["3-Way\nBalAcc", "3-Way\nMacro AUC", "4-Way\nBalAcc", "4-Way\nMacro AUC", "Binary\nBalAcc", "Binary\nAUROC"]
    keys = ["3way_oof_bal_acc", "3way_oof_macro_auroc", "4way_oof_bal_acc", "4way_oof_macro_auroc", "bin_oof_bal_acc", "bin_oof_auroc"]
    x = np.arange(len(cats))
    w = 0.25
    for idx, (rep_key, lbl, col) in enumerate([
        ("text_only_tfidf", "Text-Only TF-IDF (No LLM)", "#7f8c8d"),
        ("A_baseline_layer21", "A_baseline Layer 21", "#2b8cbe"),
        ("C_lora_layer21", "C_lora Layer 21", "#2ca02c"),
    ]):
        vals = [comp[rep_key][k] for k in keys]
        bars = ax2.bar(x + (idx - 1) * w, vals, width=w, color=col, alpha=0.86, label=lbl)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.3)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel("4-Fold GroupKFold OOF Score")
    ax2.set_title("Text-Only TF-IDF Control vs. Layer-21 Internal Probes\n(Descriptive comparison; no between-condition test)", fontsize=9.6)
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig5_auth_probes_vs_tfidf.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1_framework_and_timeline()
    fig2_harmful_intent_probes_and_perm()
    fig3_patching_outcomes()
    fig4_auth_behavior_qa_v2()
    fig5_auth_probes_vs_tfidf()
    print("Generated all 5 synthesis figures in docs/figures/.")
