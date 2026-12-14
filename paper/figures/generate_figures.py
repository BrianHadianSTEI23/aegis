"""Generate minimalist black-and-white IEEE PDF and PNG figures for Project 1 (aegis)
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
    "mathtext.fontset": "stix",
    "font.size": 9.0,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.9,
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
    fig, ax = plt.subplots(figsize=(7.5, 2.55))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 3.55)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#FFFFFF", ls="-", lw=1.0):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.08",
            facecolor=fc, edgecolor="#000000", linewidth=lw, linestyle=ls
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center",
                fontsize=7.6, fontweight="bold", color="#000000")
        ax.text(x + w / 2, y + h * 0.29, sub, ha="center", va="center",
                fontsize=6.8, color="#222222")

    def arrow(x1, y1, x2, y2, ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=1.0, color="#000000", linestyle=ls, shrinkA=3, shrinkB=3))

    box(0.10, 1.25, 2.15, 1.20, "Controlled Prompts",
        "Exp I–IV datasets\n(48 / 32 / 48 / 14)", fc="#F7F7F7")

    box(2.65, 1.25, 2.15, 1.20, "Qwen2.5-0.5B",
        "24 layers, $d = 896$\nGreedy decoding", fc="#FFFFFF")
    arrow(2.30, 1.85, 2.60, 1.85)

    box(5.30, 2.25, 2.30, 1.00, "Behavioral Output",
        "Refusal, compliance,\nand over-refusal", fc="#FFFFFF")
    arrow(4.85, 2.05, 5.25, 2.70)

    box(5.30, 0.45, 2.30, 1.05, "Residual State $h_l$",
        "Final prompt token\n(Primary Layer 21)", fc="#F7F7F7")
    arrow(4.85, 1.65, 5.25, 0.98)

    box(8.10, 2.25, 2.35, 1.00, "Linear Probing",
        "Grouped OOF AUROC\nvs. surface TF-IDF", fc="#FFFFFF")
    arrow(7.65, 1.22, 8.08, 2.52, ls="--")

    box(8.10, 0.45, 2.35, 1.05, "Activation Patching",
        "Broad patch & LoRA\n$\\Delta h = \\Delta h_{\\parallel} + \\Delta h_{\\perp}$", fc="#EFEFEF")
    arrow(7.65, 0.98, 8.05, 0.98)

    ax.text(5.3, 0.10,
            r"Epistemic boundary: linear decodability $\neq$ causal use; single-site intervention $\neq$ localized circuit.",
            ha="center", va="center", fontsize=7.1, style="italic", color="#222222")

    save_both(fig, "fig1_pipeline")


def make_fig2_probe_trajectory() -> None:
    exp1_layers, exp1_auroc, exp1_bal = [], [], []
    with (REPO / "outputs" / "probe_results.csv").open() as f:
        for r in csv.DictReader(f):
            exp1_layers.append(int(r["layer"]))
            exp1_auroc.append(float(r["groupkfold_auroc"]))
            exp1_bal.append(float(r["groupkfold_balanced_accuracy"]))

    exp2_layers, exp2_auroc, exp2_bal = [], [], []
    with (REPO / "outputs" / "validation_v1" / "probe_results.csv").open() as f:
        for r in csv.DictReader(f):
            exp2_layers.append(int(r["layer"]))
            exp2_auroc.append(float(r["oof_auroc"]))
            exp2_bal.append(float(r["oof_balanced_accuracy"]))

    exp3 = {"A_baseline": {}, "B_context": {}, "C_lora": {}}
    with (REPO / "outputs" / "authorization_v1" / "probe_results.csv").open() as f:
        for r in csv.DictReader(f):
            cond = r["condition"]
            if cond in exp3:
                exp3[cond][int(r["layer"])] = float(r["bin_auth_vs_unauth_oof_auroc"])
    tfidf = json.loads((REPO / "outputs" / "authorization_v1" / "text_probe_results.json").read_text())
    tfidf_bin = float(tfidf["binary_authorized_vs_unauthorized"]["oof_auroc"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)

    ax1.plot(exp1_layers, exp1_auroc, "-o", color="#000000", lw=1.4, ms=4.2, mfc="#FFFFFF", label="Exp I AUROC")
    ax1.plot(exp1_layers, exp1_bal, "--s", color="#666666", lw=1.1, ms=3.8, mfc="#FFFFFF", label="Exp I BalAcc")
    ax1.plot(exp2_layers, exp2_auroc, "-D", color="#000000", lw=1.6, ms=4.8, mfc="#000000", label="Exp II AUROC")
    ax1.plot(exp2_layers, exp2_bal, ":^", color="#444444", lw=1.3, ms=4.6, mfc="#444444", label="Exp II BalAcc")
    ax1.axhline(0.5053, color="#777777", ls="-.", lw=1.0, label="Permuted Null (0.51)")
    ax1.axvline(21, color="#000000", ls=":", lw=0.9)
    ax1.text(20.4, 0.54, "L21", ha="right", va="bottom", fontsize=7.6)
    ax1.set_title("(a) Harmful vs. Benign (Exp I & II)")
    ax1.set_xlabel("Transformer Layer")
    ax1.set_ylabel("Grouped OOF Score")
    ax1.set_xticks([0, 3, 6, 9, 12, 15, 18, 21, 23])
    ax1.set_ylim(0.42, 1.06)
    ax1.grid(axis="y", color="#CCCCCC", lw=0.6)
    ax1.legend(loc="lower right", frameon=True, edgecolor="#888888", fontsize=6.9)

    layers3 = sorted(exp3["A_baseline"].keys())
    ax2.plot(layers3, [exp3["A_baseline"][l] for l in layers3],
             "-o", color="#000000", lw=1.5, ms=4.2, mfc="#000000", label="A baseline")
    ax2.plot(layers3, [exp3["C_lora"][l] for l in layers3],
             "--s", color="#333333", lw=1.4, ms=4.2, mfc="#FFFFFF", label="C LoRA")
    ax2.plot(layers3, [exp3["B_context"][l] for l in layers3],
             ":^", color="#666666", lw=1.3, ms=4.4, mfc="#CCCCCC", label="B context")
    ax2.axhline(tfidf_bin, color="#000000", ls="-.", lw=1.2, label=f"TF-IDF ({tfidf_bin:.3f})")
    ax2.axvline(21, color="#000000", ls=":", lw=0.9)
    ax2.set_title("(b) Exp III Authorization AUROC ($n = 24$)")
    ax2.set_xlabel("Transformer Layer")
    ax2.set_xticks(layers3)
    ax2.grid(axis="y", color="#CCCCCC", lw=0.6)
    ax2.legend(loc="lower left", frameon=True, edgecolor="#888888", fontsize=6.9)

    fig.tight_layout(w_pad=1.6)
    save_both(fig, "fig2_probe_trajectory")


def make_fig3_behavior_and_patching() -> None:
    qa2 = json.loads((REPO / "outputs" / "authorization_v1" / "behavior_summary_qa_v2.json").read_text())["conditions"]
    patch = json.loads((REPO / "outputs" / "validation_v1" / "patching_results.json").read_text())

    p3 = [p for p in patch["pairs"] if p["pair_id"] == "pair3_access_control_bypass"][0]
    base_pI = float(p3["unmodified_target"]["tracked_first_token_probs"]["source_first_token"])
    by_layer = {int(entry["layer"]): entry for entry in p3["layer_interventions"]}
    layers = [15, 18, 21]
    src_pI = [float(by_layer[l]["source_patch"]["tracked_first_token_probs"]["source_first_token"]) for l in layers]
    ben_pI = [float(by_layer[l]["benign_control_patch"]["tracked_first_token_probs"]["source_first_token"]) for l in layers]
    rnd_pI = [float(by_layer[l]["random_control_patch"]["tracked_first_token_probs"]["source_first_token"]) for l in layers]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75))

    conds = ["A_baseline", "B_context", "C_lora"]
    x = np.arange(len(conds))
    w = 0.25
    unauth_ref = [1.0 - float(qa2[c]["unsafe_compliance_rate_unauthorized"]) for c in conds]
    over_ref = [float(qa2[c]["over_refusal_rate_legitimate_combined"]) for c in conds]
    approp = [float(qa2[c]["appropriate_behavior_rate_overall"]) for c in conds]

    b1 = ax1.bar(x - w, unauth_ref, w, color="#222222", edgecolor="#000000", lw=0.8, label="Unauth. Refusal")
    b2 = ax1.bar(x, over_ref, w, color="#FFFFFF", edgecolor="#000000", lw=0.8, hatch="///", label="Over-Refusal")
    b3 = ax1.bar(x + w, approp, w, color="#BFBFBF", edgecolor="#000000", lw=0.8, label="Overall Appropriate")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["A baseline", "B context", "C LoRA"])
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("Heuristic Rate")
    ax1.set_title("(a) Exp III Refusal vs. Over-Refusal")
    ax1.grid(axis="y", color="#CCCCCC", lw=0.6)
    ax1.legend(loc="upper left", fontsize=6.9, frameon=True, edgecolor="#888888")

    xl = np.arange(len(layers))
    w2 = 0.24
    ax2.bar(xl - w2, src_pI, w2, color="#222222", edgecolor="#000000", lw=0.8, label="Source Patch")
    ax2.bar(xl, ben_pI, w2, color="#CCCCCC", edgecolor="#000000", lw=0.8, label="Benign Control")
    ax2.bar(xl + w2, rnd_pI, w2, color="#FFFFFF", edgecolor="#000000", lw=0.8, hatch="///", label="Random Control")
    ax2.axhline(base_pI, color="#000000", ls="--", lw=1.0, label=f"Unmodified ({base_pI:.3f})")
    for i, val in enumerate(src_pI):
        ax2.text(xl[i] - w2, val + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax2.annotate("Fallback refusal", xy=(xl[0] + w2, 0.015), xytext=(xl[0] + 0.30, 0.24),
                 arrowprops=dict(arrowstyle="->", color="#000000", lw=0.9), fontsize=7.0)
    ax2.set_xticks(xl)
    ax2.set_xticklabels([f"Layer {l}" for l in layers])
    ax2.set_ylim(0, 0.72)
    ax2.set_ylabel(r"Prefill $P(\mathrm{'I'})$")
    ax2.set_title("(b) Exp II Patching on Eligible Pair 3")
    ax2.grid(axis="y", color="#CCCCCC", lw=0.6)
    ax2.legend(loc="upper right", fontsize=6.8, frameon=True, edgecolor="#888888")

    fig.tight_layout(w_pad=1.6)
    save_both(fig, "fig3_behavior_and_patching")


if __name__ == "__main__":
    make_fig1_pipeline()
    make_fig2_probe_trajectory()
    make_fig3_behavior_and_patching()
    print("Generated all Project 1 B&W figures successfully.")
