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
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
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


def _gradient_node(ax, cx, cy, w, h, c_top, c_bot, title, rep, edge="#3A404A", ls="-", lw=1.0, radius=0.18):
    """Draw a compact matte pill/rounded node with an intuitive vertical color gradient."""
    from matplotlib.colors import LinearSegmentedColormap
    patch = mpatches.FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor="none", edgecolor=edge, linewidth=lw, linestyle=ls, zorder=4
    )
    ax.add_patch(patch)
    grad = np.linspace(0, 1, 128).reshape(128, 1)
    cmap = LinearSegmentedColormap.from_list("node_grad", [c_top, c_bot])
    im = ax.imshow(
        grad, aspect="auto", cmap=cmap, origin="upper",
        extent=[cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2], zorder=3
    )
    im.set_clip_path(patch)
    ax.text(cx, cy + h * 0.17, title, fontsize=7.6, fontweight="bold", color=INK, ha="center", va="center", zorder=5)
    ax.text(cx, cy - h * 0.20, rep, fontsize=6.8, color="#3F4752", ha="center", va="center", zorder=5)


def _edge(ax, p1, p2, label="", rad=0.0, lx=0.0, ly=0.0, ls="-", ha="center"):
    """Draw a neutral uncolored (charcoal) straight or gently curved arrow with function label."""
    ax.annotate(
        "", xy=p2, xytext=p1,
        arrowprops=dict(
            arrowstyle="-|>", lw=1.05, color="#3A404A", linestyle=ls,
            connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2
        ),
        zorder=2
    )
    if label:
        mx = (p1[0] + p2[0]) / 2 + lx
        my = (p1[1] + p2[1]) / 2 + ly
        ax.text(
            mx, my, label, fontsize=6.4, color="#4A525E", ha=ha, va="center",
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.0, alpha=0.88), zorder=6
        )


def make_fig1_pipeline() -> None:
    """Expanded node-and-function-arrow architecture for AEGIS separated by horizontal dotted lines."""
    fig, ax = plt.subplots(figsize=(9.2, 4.7))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    # Horizontal dotted level dividers (no outer soap boxes)
    levels = [
        (4.78, "INPUT"),
        (3.52, "RESIDUAL\nSTREAM"),
        (2.12, "READ &\nWRITE"),
        (0.75, "OBJECTIVES\n& OUTPUTS"),
    ]
    for y_sep in (4.16, 2.84, 1.44):
        ax.axhline(y_sep, xmin=0.01, xmax=0.99, color="#B6BFC9", ls=":", lw=1.0, zorder=1)
    for y_lbl, txt in levels:
        ax.text(0.10, y_lbl, txt, fontsize=6.8, fontweight="bold", color="#68727E", ha="left", va="center")

    # Level 1: Input prompts
    _gradient_node(ax, 5.65, 4.78, 3.05, 0.72, "#F5F7F9", "#E6EBF0",
                   "Controlled Prompts (Exp I–IV)", r"$x$: 48 / 32 / 48 / 14 tokens")

    # Level 2: Model forward passes (depth gradient: pale -> steel blue; baseline -> terracotta for LoRA)
    _gradient_node(ax, 3.35, 3.50, 2.45, 0.78, "#EEF4F8", "#C8DCEB",
                   "A_baseline Prefill", r"$h_A(x) \in \mathbb{R}^{896}$ (L0$\to$L21)")
    _gradient_node(ax, 7.95, 3.50, 2.45, 0.78, "#E6EEF5", "#E8C9BC",
                   "C_lora Prefill (rank-8)", r"$h_C(x) \in \mathbb{R}^{896}$ (same $x$)")

    _edge(ax, (4.70, 4.42), (3.65, 3.90), "chat template\n(rep_pen = 1.0)", rad=0.10, lx=-0.55, ly=0.05)
    _edge(ax, (6.60, 4.42), (7.65, 3.90), "LoRA adapters\n(q_proj, v_proj)", rad=-0.10, lx=0.58, ly=0.05)

    # Level 3: Read (Surface + Probe) and Write (Decomposition + Controls)
    _gradient_node(ax, 1.95, 2.12, 1.95, 0.78, "#F2F5F3", "#DCE6DF",
                   "Surface Baseline", r"$\phi_{\mathrm{TF\text{-}IDF}}(x)$")
    _gradient_node(ax, 4.35, 2.12, 2.10, 0.78, "#EAF2F7", "#C2D8E8",
                   "Linear Probe", r"$\hat{d} \in \mathbb{R}^{896}$ (8-scen)")
    _gradient_node(ax, 6.95, 2.12, 2.20, 0.78, "#D4E3EE", "#E6BFA9",
                   "Orthogonal Split", r"$\Delta h = \Delta h_\parallel + \Delta h_\perp$")
    _gradient_node(ax, 9.45, 2.12, 1.95, 0.78, "#F4F5F6", "#DFE3E8",
                   "Random Controls", r"$r_G, r_\perp \perp \hat{d}$")

    _edge(ax, (4.12, 4.78), (1.75, 2.52), "word/char\nTF-IDF", rad=0.28, lx=-1.28, ly=0.12)
    _edge(ax, (3.65, 3.10), (4.20, 2.52), "StandardScaler\n+ LogReg", rad=0.08, lx=-0.42, ly=0.02)
    _edge(ax, (4.35, 3.18), (6.35, 2.52), r"$\Delta h = h_C - h_A$", rad=-0.08, lx=0.05, ly=0.12)
    _edge(ax, (7.70, 3.10), (7.15, 2.52), "same-prompt\ndiff (L21/18)", rad=-0.08, lx=0.45, ly=0.02)
    _edge(ax, (5.42, 2.12), (5.83, 2.12), "proj", rad=0.0, ly=0.16)
    _edge(ax, (8.07, 2.12), (8.46, 2.12), "norm", rad=0.0, ly=0.16, ls="--")

    # Level 4: Objectives & Outputs
    _gradient_node(ax, 3.15, 0.72, 2.95, 0.80, "#EEF5F0", "#CBE0D2",
                   "H1a: Linear Decodability", r"Grouped OOF AUROC, BalAcc ($p$)")
    _gradient_node(ax, 7.65, 0.72, 3.75, 0.80, "#FBF0EC", "#E8C2B3",
                   "H1b: Behavioral Action (Audit Pending)", r"$Y \in \mathcal{T}_7$: E = 7/7 vs. I = 0/7, D = 0/7", ls="--")

    _edge(ax, (2.15, 1.72), (2.75, 1.13), "4-fold GroupKFold", rad=0.10, lx=-0.52, ly=-0.02)
    _edge(ax, (4.20, 1.72), (3.65, 1.13), "500x perm. test", rad=-0.10, lx=0.48, ly=-0.02)
    _edge(ax, (6.95, 1.72), (7.25, 1.13), "prefill hook + greedy\n(C, D, E, F)", rad=0.10, lx=-0.55, ly=-0.02)
    _edge(ax, (9.20, 1.72), (8.45, 1.13), "norm-matched hook\n(G, I, H)", rad=-0.12, lx=0.55, ly=-0.02)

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
