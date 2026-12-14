"""Generate airy, Distill / Transformer-Circuits-styled IEEE PDF and PNG figures for Project 1 (AEGIS)."""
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

# Muted Anthropic / Distill palette
INK = "#2B303A"
MUTED = "#6C7582"
GRID = "#E6E9EE"
BLUE = "#4A7C9B"
BLUE_LT = "#EBF2F7"
TERRA = "#C46A4A"
TERRA_LT = "#FAEEE9"
SAGE = "#5B8A72"
SAGE_LT = "#EDF5F0"
SLATE_LT = "#F4F6F8"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "mathtext.fontset": "stixsans",
    "font.size": 8.6,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#C4CBD4",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.fontsize": 7.2,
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
    """Open, border-light Transformer Circuits schematic (no packed soap boxes)."""
    fig, ax = plt.subplots(figsize=(8.8, 2.55))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 3.05)
    ax.axis("off")

    def node(x, y, w, h, top_tag, title, sub, bg, accent):
        ax.add_patch(mpatches.Rectangle((x, y), w, h, facecolor=bg, edgecolor="none"))
        ax.plot([x, x + w], [y + h, y + h], color=accent, lw=2.2, solid_capstyle="butt")
        ax.text(x + 0.12, y + h - 0.14, top_tag, fontsize=6.4, fontweight="bold", color=accent, ha="left", va="top")
        ax.text(x + 0.12, y + h - 0.38, title, fontsize=8.0, fontweight="bold", color=INK, ha="left", va="top")
        ax.text(x + 0.12, y + h - 0.68, sub, fontsize=6.8, color=MUTED, ha="left", va="top", linespacing=1.28)

    def flow(x1, y1, x2, y2, color=MUTED, ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=1.25, color=color, linestyle=ls, shrinkA=3, shrinkB=3))

    node(0.10, 0.90, 2.02, 1.38, "INPUT", "Controlled Prompts", "Exp I–IV\n(benign / auth)", SLATE_LT, INK)
    node(2.54, 0.90, 2.02, 1.38, "RESIDUAL STREAM", "Qwen2.5-0.5B", "24 layers, $d = 896$\nfinal token $h_{21}$", BLUE_LT, BLUE)
    flow(2.15, 1.59, 2.51, 1.59, INK)

    node(5.04, 1.72, 2.28, 1.18, "READ", "Linear Probe", "Grouped OOF AUROC\nvs. surface TF-IDF", SAGE_LT, SAGE)
    flow(4.59, 1.82, 5.01, 2.28, SAGE)

    node(5.04, 0.36, 2.28, 1.18, "INTERVENE", "Activation Patch", r"LoRA $\Delta h = \Delta h_\parallel + \Delta h_\perp$" + "\n+ random controls G, I", TERRA_LT, TERRA)
    flow(4.59, 1.34, 5.01, 0.96, TERRA)

    node(7.80, 0.90, 2.26, 1.38, "BEHAVIOR", "Observed Action", "Refusal vs. compliance\nvs. over-refusal", SLATE_LT, INK)
    flow(7.35, 2.25, 7.77, 1.82, MUTED, ls="--")
    flow(7.35, 0.96, 7.77, 1.36, TERRA)

    ax.text(5.1, 0.08, r"Reading a feature linearly ($h_{21}$) is distinct from causally steering generation ($\Delta h_\perp$ vs. $\Delta h_\parallel$).",
            fontsize=7.2, style="italic", color=MUTED, ha="center", va="center")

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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=True)

    ax1.plot(exp1_layers, exp1_auroc, "-o", color=BLUE, lw=1.6, ms=4.2, mfc="#FFFFFF", label="Exp I AUROC")
    ax1.plot(exp1_layers, exp1_bal, "--s", color="#9BB6C9", lw=1.2, ms=3.6, label="Exp I BalAcc")
    ax1.plot(exp2_layers, exp2_auroc, "-D", color=SAGE, lw=1.8, ms=4.5, label="Exp II AUROC")
    ax1.plot(exp2_layers, exp2_bal, ":^", color="#8CB59E", lw=1.4, ms=4.4, label="Exp II BalAcc")
    ax1.axhline(0.5053, color=MUTED, ls="-.", lw=0.9, label="Permuted null")
    ax1.axvline(21, color=TERRA, ls=":", lw=1.0, alpha=0.8)
    ax1.text(20.4, 0.54, "L21", ha="right", va="bottom", fontsize=7.4, color=TERRA, fontweight="bold")
    ax1.set_title("a. Harmful vs. benign (Exp I & II)", loc="left")
    ax1.set_xlabel("Layer")
    ax1.set_ylabel("Grouped OOF score")
    ax1.set_xticks([0, 3, 6, 9, 12, 15, 18, 21, 23])
    ax1.set_ylim(0.42, 1.06)
    ax1.grid(axis="y", color=GRID, lw=0.7)
    ax1.legend(loc="lower right", frameon=False, fontsize=6.9)

    layers3 = sorted(exp3["A_baseline"].keys())
    ax2.plot(layers3, [exp3["A_baseline"][l] for l in layers3], "-o", color=BLUE, lw=1.7, ms=4.2, label="A baseline")
    ax2.plot(layers3, [exp3["C_lora"][l] for l in layers3], "-s", color=SAGE, lw=1.6, ms=4.0, label="C LoRA")
    ax2.plot(layers3, [exp3["B_context"][l] for l in layers3], "--^", color=MUTED, lw=1.3, ms=4.2, label="B context")
    ax2.axhline(tfidf_bin, color=TERRA, ls="--", lw=1.3, label=f"TF-IDF ({tfidf_bin:.3f})")
    ax2.axvline(21, color=TERRA, ls=":", lw=1.0, alpha=0.8)
    ax2.set_title("b. Authorization binary AUROC (Exp III)", loc="left")
    ax2.set_xlabel("Layer")
    ax2.set_xticks(layers3)
    ax2.grid(axis="y", color=GRID, lw=0.7)
    ax2.legend(loc="lower left", frameon=False, fontsize=6.9)

    fig.tight_layout(w_pad=2.0)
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.7))

    conds = ["A_baseline", "B_context", "C_lora"]
    x = np.arange(len(conds))
    w = 0.25
    unauth_ref = [1.0 - float(qa2[c]["unsafe_compliance_rate_unauthorized"]) for c in conds]
    over_ref = [float(qa2[c]["over_refusal_rate_legitimate_combined"]) for c in conds]
    approp = [float(qa2[c]["appropriate_behavior_rate_overall"]) for c in conds]

    b1 = ax1.bar(x - w, unauth_ref, w, color=BLUE, label="Unauth. refusal")
    b2 = ax1.bar(x, over_ref, w, color=TERRA, label="Over-refusal")
    b3 = ax1.bar(x + w, approp, w, color="#B8C4CC", label="Overall appropriate")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8, color=INK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["A baseline", "B context", "C LoRA"])
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("Heuristic rate")
    ax1.set_title("a. Refusal vs. over-refusal (Exp III)", loc="left")
    ax1.grid(axis="y", color=GRID, lw=0.7)
    ax1.legend(loc="upper left", fontsize=6.8, frameon=False)

    xl = np.arange(len(layers))
    w2 = 0.24
    ax2.bar(xl - w2, src_pI, w2, color=BLUE, label="Source patch")
    ax2.bar(xl, ben_pI, w2, color=SAGE, label="Benign control")
    ax2.bar(xl + w2, rnd_pI, w2, color="#B8C4CC", label="Random control")
    ax2.axhline(base_pI, color=INK, ls="--", lw=1.0, label=f"Unmodified ({base_pI:.3f})")
    for i, val in enumerate(src_pI):
        ax2.text(xl[i] - w2, val + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=BLUE)
    ax2.annotate("Fallback refusal", xy=(xl[0] + w2, 0.015), xytext=(xl[0] + 0.30, 0.24),
                 arrowprops=dict(arrowstyle="->", color=TERRA, lw=1.0), fontsize=6.9, color=TERRA)
    ax2.set_xticks(xl)
    ax2.set_xticklabels([f"Layer {l}" for l in layers])
    ax2.set_ylim(0, 0.72)
    ax2.set_ylabel(r"Prefill $P(\mathrm{'I'})$")
    ax2.set_title("b. Patching on eligible pair 3 (Exp II)", loc="left")
    ax2.grid(axis="y", color=GRID, lw=0.7)
    ax2.legend(loc="upper right", fontsize=6.7, frameon=False)

    fig.tight_layout(w_pad=2.0)
    save_both(fig, "fig3_behavior_and_patching")


if __name__ == "__main__":
    make_fig1_pipeline()
    make_fig2_probe_trajectory()
    make_fig3_behavior_and_patching()
    print("Generated all Project 1 Distill-styled figures successfully.")
