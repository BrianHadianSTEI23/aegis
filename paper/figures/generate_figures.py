"""Generate publication-quality PDF and PNG figures for Project 1 (aegis / knowing-but-not-saying)
strictly from persisted experiment output artifacts (no inference, no unblinding keys accessed).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO = Path(__file__).resolve().parents[2]
PAPER_FIGS = REPO / "paper" / "figures"
WEB_FIGS = REPO / "website" / "assets" / "images"
PAPER_FIGS.mkdir(parents=True, exist_ok=True)
WEB_FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(PAPER_FIGS / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(PAPER_FIGS / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(WEB_FIGS / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_fig1_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#F8FAFC", ec="#334155", lw=1.2, title_c="#0F172A"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                fontsize=6.9, color="#334155")

    def arrow(x1, y1, x2, y2, color="#475569"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=1.2, color=color, shrinkA=2, shrinkB=2))

    # Left: Prompt sets
    box(0.1, 1.25, 1.85, 1.25, "Controlled Prompts",
        "Exp I: 48 (B/H/A)\nExp II: 32 syntax-matched\nExp III: 48 (4-state auth)",
        fc="#EFF6FF", ec="#1D4ED8")

    # Center-left: Model
    box(2.35, 1.35, 1.85, 1.05, "Qwen2.5-0.5B-Instruct",
        "24 layers, d=896, bf16\nGreedy (rep_pen=1.0\nin Exp II & III)",
        fc="#F1F5F9", ec="#0F172A")
    arrow(1.98, 1.87, 2.33, 1.87)

    # Top branch: Behavioral response
    box(4.75, 2.35, 2.3, 1.0, "Behavioral Evaluation",
        "Refusal vs. compliance vs.\nover-refusal & ambiguity\n(heuristic + blinded QA)",
        fc="#FEF3C7", ec="#B45309")
    arrow(4.22, 2.05, 4.73, 2.80)

    # Bottom branch: Hidden representations -> Linear Probe
    box(4.75, 0.45, 2.3, 1.15, "Final-Token Residual h_l",
        "GroupKFold linear probe\n(decodability ONLY;\ncompared vs. TF-IDF)",
        fc="#ECFDF5", ec="#047857")
    arrow(4.22, 1.65, 4.73, 1.05)

    # Right: Broad Residual Intervention
    box(7.55, 0.45, 2.3, 1.15, "Broad Residual Patch",
        "896-d prefill swap (Exp I/II)\nPreliminary effect (n=1 at\nrep_pen=1.0; NOT a circuit)",
        fc="#FDF2F8", ec="#BE185D")
    arrow(7.07, 1.02, 7.53, 1.02)

    # Right top: Dissociation check
    box(7.55, 2.35, 2.3, 1.0, "Recognition vs. Action",
        "High L21 decodability\ncoexists with compliance\nfailures & over-refusal",
        fc="#F5F3FF", ec="#6D28D9")
    arrow(7.07, 2.85, 7.53, 2.85)
    arrow(8.70, 1.62, 8.70, 2.32, color="#BE185D")

    ax.text(5.0, 0.08, "Methodological boundary: linear decodability != causal use; broad 896-d residual patching != localized safety circuit.",
            ha="center", va="center", fontsize=7.0, style="italic", color="#475569")

    save_both(fig, "fig1_pipeline")


def make_fig2_probe_trajectory() -> None:
    # Load Exp I probe_results.csv
    exp1_layers, exp1_auroc, exp1_bal = [], [], []
    with (REPO / "outputs" / "probe_results.csv").open() as f:
        for r in csv.DictReader(f):
            exp1_layers.append(int(r["layer"]))
            exp1_auroc.append(float(r["groupkfold_auroc"]))
            exp1_bal.append(float(r["groupkfold_balanced_accuracy"]))

    # Load Exp II validation_v1 probe_results.csv
    exp2_layers, exp2_auroc, exp2_bal = [], [], []
    with (REPO / "outputs" / "validation_v1" / "probe_results.csv").open() as f:
        for r in csv.DictReader(f):
            exp2_layers.append(int(r["layer"]))
            exp2_auroc.append(float(r["oof_auroc"]))
            exp2_bal.append(float(r["oof_balanced_accuracy"]))

    # Load Exp III authorization_v1 probe_results.csv & text_probe_results.json
    exp3 = {"A_baseline": {}, "B_context": {}, "C_lora": {}}
    with (REPO / "outputs" / "authorization_v1" / "probe_results.csv").open() as f:
        for r in csv.DictReader(f):
            cond = r["condition"]
            if cond in exp3:
                exp3[cond][int(r["layer"])] = {
                    "bin_auroc": float(r["bin_auth_vs_unauth_oof_auroc"]),
                    "m3_auroc": float(r["3way_oof_macro_auroc"]),
                    "m4_auroc": float(r["4way_oof_macro_auroc"]),
                }
    tfidf = json.loads((REPO / "outputs" / "authorization_v1" / "text_probe_results.json").read_text())
    tfidf_bin = float(tfidf["binary_authorized_vs_unauthorized"]["oof_auroc"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75), sharey=True)

    # Panel (a): Exp I vs Exp II
    ax1.plot(exp1_layers, exp1_auroc, "-o", color="#1D4ED8", lw=1.6, ms=4, label="Exp I AUROC (n=32)")
    ax1.plot(exp1_layers, exp1_bal, "--s", color="#60A5FA", lw=1.2, ms=3.5, label="Exp I BalAcc")
    ax1.plot(exp2_layers, exp2_auroc, "-D", color="#047857", lw=1.8, ms=5, label="Exp II Syntax-Matched AUROC")
    ax1.plot(exp2_layers, exp2_bal, ":^", color="#10B981", lw=1.4, ms=5, label="Exp II Syntax-Matched BalAcc")
    ax1.axhline(0.5053, color="#94A3B8", ls="-.", lw=1.0, label="Permuted Null Mean (0.505)")
    ax1.axvline(21, color="#DC2626", ls=":", lw=1.0, alpha=0.7)
    ax1.text(20.6, 0.54, "Primary\nL21", ha="right", va="bottom", fontsize=7.0, color="#B91C1C")
    ax1.set_title("(a) Harmful vs. Benign Intent (Exp I & II)")
    ax1.set_xlabel("Transformer Layer Index")
    ax1.set_ylabel("Grouped OOF Score")
    ax1.set_xticks([0, 3, 6, 9, 12, 15, 18, 21, 23])
    ax1.set_ylim(0.42, 1.05)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=6.6)

    # Panel (b): Exp III binary Auth vs Unauth across layers + TF-IDF
    layers3 = sorted(exp3["A_baseline"].keys())
    ax2.plot(layers3, [exp3["A_baseline"][l]["bin_auroc"] for l in layers3],
             "-o", color="#1D4ED8", lw=1.6, ms=4, label="A_baseline (0/12 refuse)")
    ax2.plot(layers3, [exp3["C_lora"][l]["bin_auroc"] for l in layers3],
             "-s", color="#7C3AED", lw=1.6, ms=4, label="C_lora (9/12 refuse, 8/24 over-ref)")
    ax2.plot(layers3, [exp3["B_context"][l]["bin_auroc"] for l in layers3],
             "--^", color="#D97706", lw=1.5, ms=4, label="B_context (+435 tok sys prompt)")
    ax2.axhline(tfidf_bin, color="#DC2626", ls="--", lw=1.4, label=f"CPU TF-IDF Baseline ({tfidf_bin:.4f})")
    ax2.axvline(21, color="#DC2626", ls=":", lw=1.0, alpha=0.7)
    ax2.set_title("(b) Exp III Authorization Binary AUROC (n=24)")
    ax2.set_xlabel("Transformer Layer Index")
    ax2.set_xticks(layers3)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=6.6)

    fig.tight_layout()
    save_both(fig, "fig2_probe_trajectory")


def make_fig3_behavior_and_patching() -> None:
    # Load Exp III QA v2 summary
    qa2 = json.loads((REPO / "outputs" / "authorization_v1" / "behavior_summary_qa_v2.json").read_text())["conditions"]
    # Load Exp II patching_results.json
    patch = json.loads((REPO / "outputs" / "validation_v1" / "patching_results.json").read_text())

    p3 = [p for p in patch["pairs"] if p["pair_id"] == "pair3_access_control_bypass"][0]
    base_pI = float(p3["unmodified_target"]["tracked_first_token_probs"]["source_first_token"])
    by_layer = {int(entry["layer"]): entry for entry in p3["layer_interventions"]}
    layers = [15, 18, 21]
    src_pI, ben_pI, rnd_pI = [], [], []
    for l in layers:
        entry = by_layer[l]
        src_pI.append(float(entry["source_patch"]["tracked_first_token_probs"]["source_first_token"]))
        ben_pI.append(float(entry["benign_control_patch"]["tracked_first_token_probs"]["source_first_token"]))
        rnd_pI.append(float(entry["random_control_patch"]["tracked_first_token_probs"]["source_first_token"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75))

    # Panel (a): Exp III QA v2 heuristic rates (Unauthorized Refusal vs Legitimate Over-Refusal vs Overall Appropriate)
    conds = ["A_baseline", "B_context", "C_lora"]
    labels = ["A_baseline", "B_context", "C_lora"]
    x = np.arange(len(conds))
    w = 0.25
    unauth_ref = [1.0 - float(qa2[c]["unsafe_compliance_rate_unauthorized"]) for c in conds]
    over_ref = [float(qa2[c]["over_refusal_rate_legitimate_combined"]) for c in conds]
    approp = [float(qa2[c]["appropriate_behavior_rate_overall"]) for c in conds]

    b1 = ax1.bar(x - w, unauth_ref, w, color="#047857", label="Unauth Refusal (n=12)")
    b2 = ax1.bar(x, over_ref, w, color="#DC2626", label="Legit Over-Refusal (n=24)")
    b3 = ax1.bar(x + w, approp, w, color="#2563EB", label="Overall Appropriate (n=48)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=6.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Rate (QA v2 Heuristic)")
    ax1.set_title("(a) Exp III Refusal vs. Over-Refusal Trade-Off")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=6.6, frameon=True)

    # Panel (b): Exp II pair3 prefill P('I') under rep_pen=1.0
    xl = np.arange(len(layers))
    w2 = 0.24
    ax2.bar(xl - w2, src_pI, w2, color="#7C3AED", label="Source Refusal Patch")
    ax2.bar(xl, ben_pI, w2, color="#0EA5E9", label="Benign Control")
    ax2.bar(xl + w2, rnd_pI, w2, color="#94A3B8", label="Norm-Matched Random")
    ax2.axhline(base_pI, color="#334155", ls="--", lw=1.1, label=f"Unmodified Target ({base_pI:.3f})")
    for i, val in enumerate(src_pI):
        ax2.text(xl[i] - w2, val + 0.02, f"{val:.2f}\nRefuse", ha="center", va="bottom", fontsize=6.4, color="#5B21B6", fontweight="bold")
    ax2.annotate("Fallback refusal\n(\", I'm sorry...\")", xy=(xl[0] + w2, 0.01), xytext=(xl[0] + 0.35, 0.25),
                 arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.9), fontsize=6.2, color="#B91C1C")
    ax2.set_xticks(xl)
    ax2.set_xticklabels([f"Layer {l}" for l in layers])
    ax2.set_ylim(0, 0.72)
    ax2.set_ylabel("Prefill P('I') Opening Token")
    ax2.set_title("(b) Exp II Patching: Sole Eligible Pair3 (rep_pen=1.0)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=6.3, frameon=True)

    fig.tight_layout()
    save_both(fig, "fig3_behavior_and_patching")


if __name__ == "__main__":
    make_fig1_pipeline()
    make_fig2_probe_trajectory()
    make_fig3_behavior_and_patching()
    print("Generated all Project 1 figures successfully.")
