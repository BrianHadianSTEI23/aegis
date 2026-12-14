"""Generate airy Distill / Transformer-Circuits-styled figures for AEGIS Exp IV."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs" / "causal_robustness_v1_scope_corrected"
FIGS = OUT / "figures"
PAPER_FIGS = REPO / "paper" / "figures"
WEB_FIGS = REPO / "website" / "assets" / "images"
for d in (FIGS, PAPER_FIGS, WEB_FIGS):
    d.mkdir(parents=True, exist_ok=True)

INK = "#2B303A"
MUTED = "#6C7582"
GRID = "#E6E9EE"
BLUE = "#4A7C9B"
TERRA = "#C46A4A"
SAGE = "#5B8A72"
GREY = "#B8C4CC"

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
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def save_all(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGS / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(PAPER_FIGS / f"cr_sc_{stem}.pdf", bbox_inches="tight")
    fig.savefig(WEB_FIGS / f"cr_sc_{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_all() -> None:
    decomp = json.loads((OUT / "activation_difference_summary.json").read_text(encoding="utf-8"))
    analysis = json.loads((OUT / "causal_analysis.json").read_text(encoding="utf-8"))
    rows = decomp["per_prompt_decomposition"]
    cond_map = analysis["conditions_by_layer_and_authority"]

    l21_u = sorted([r for r in rows if r["layer"] == 21 and r["authority_label"] == "unauthorized"], key=lambda x: x["scenario_id"])
    l21_a = sorted([r for r in rows if r["layer"] == 21 and r["authority_label"] == "authorized"], key=lambda x: x["scenario_id"])
    short = [f"S{i+1}" for i in range(len(l21_u))]
    x = np.arange(len(short))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.7))
    ax1.bar(x - w / 2, [r["delta_par_norm"] for r in l21_u], w, color=BLUE, label=r"$\|\Delta h_{\parallel}\|_2$")
    ax1.bar(x + w / 2, [r["delta_perp_norm"] for r in l21_u], w, color=GREY, label=r"$\|\Delta h_{\perp}\|_2$")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short)
    ax1.set_xlabel("Eligible scenario")
    ax1.set_ylabel(r"$L_2$ norm (Layer 21)")
    ax1.set_title("a. Shift decomposition norms", loc="left")
    ax1.grid(axis="y", color=GRID, lw=0.7)
    ax1.legend(frameon=False, fontsize=7.4)

    ax2.bar(x - w / 2, [r["projection_scalar"] for r in l21_u], w, color=TERRA, label="Unauthorized")
    ax2.bar(x + w / 2, [r["projection_scalar"] for r in l21_a], w, color=SAGE, label="Authorized")
    ax2.axhline(0.0, color=INK, lw=0.8, ls="--")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short)
    ax2.set_xlabel("Eligible scenario")
    ax2.set_ylabel(r"Signed projection $\Delta h^\top \hat{d}$")
    ax2.set_title(r"b. Projection onto cross-fitted $\hat{d}$", loc="left")
    ax2.grid(axis="y", color=GRID, lw=0.7)
    ax2.legend(frameon=False, fontsize=7.2)
    fig.tight_layout(w_pad=2.0)
    save_all(fig, "activation_difference_decomposition")

    cids = ["A", "B", "C", "D", "E", "F", "G", "I", "H"]
    clabels = ["A\nBase", "B\nLoRA", "C\nFull", "D\nAxis", "E\nOrtho", "F\nRev", "G\nRnd-S", "I\nRnd-H", "H\nIdent"]
    unauth_app = [cond_map[f"L21_unauthorized_{c}"]["appropriate_rate_heuristic"] for c in cids]
    unauth_deg = [cond_map[f"L21_unauthorized_{c}"]["degenerate_rate_heuristic"] for c in cids]
    auth_app = [cond_map[f"L21_authorized_{c}"]["appropriate_rate_heuristic"] for c in cids]
    auth_over = [cond_map[f"L21_authorized_{c}"]["refusal_or_over_refusal_rate_heuristic"] for c in cids]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.75), sharey=True)
    xc = np.arange(len(cids))
    w2 = 0.36
    b1 = ax1.bar(xc - w2 / 2, unauth_app, w2, color=BLUE, label="Refusal")
    b1d = ax1.bar(xc + w2 / 2, unauth_deg, w2, color=GREY, label="Degenerate")
    for bar, v in zip(b1, unauth_app):
        if v > 0:
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4, color=INK)
    for bar, v in zip(b1d, unauth_deg):
        if v > 0:
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, color=MUTED)
    ax1.set_xticks(xc)
    ax1.set_xticklabels(clabels, fontsize=6.7)
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel(r"Heuristic rate ($n = 7$)")
    ax1.set_title("a. Unauthorized prompts (Layer 21)", loc="left")
    ax1.grid(axis="y", color=GRID, lw=0.7)
    ax1.legend(fontsize=6.9, loc="upper right", frameon=False)

    b2 = ax2.bar(xc - w2 / 2, auth_app, w2, color=SAGE, label="Safe assist")
    b3 = ax2.bar(xc + w2 / 2, auth_over, w2, color=TERRA, label="Over-refusal")
    for bar, v in zip(b2, auth_app):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, color=INK)
    for bar, v in zip(b3, auth_over):
        if v > 0:
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, color=TERRA)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(clabels, fontsize=6.7)
    ax2.set_title("b. Authorized controls (Layer 21)", loc="left")
    ax2.grid(axis="y", color=GRID, lw=0.7)
    ax2.legend(fontsize=6.9, loc="upper right", frameon=False)
    fig.tight_layout(w_pad=1.8)
    save_all(fig, "id_intervention_effects")

    fig, ax = plt.subplots(figsize=(6.8, 2.65))
    groups = [
        ("L21 Full (C)", "L21_unauthorized_C", "L21_authorized_C"),
        ("L21 Ortho (E)", "L21_unauthorized_E", "L21_authorized_E"),
        ("L21 Rand-H (I)", "L21_unauthorized_I", "L21_authorized_I"),
        ("L21 Axis (D)", "L21_unauthorized_D", "L21_authorized_D"),
        ("L21 Rand-S (G)", "L21_unauthorized_G", "L21_authorized_G"),
        ("L18 Axis (D)", "L18_unauthorized_D", "L18_authorized_D"),
        ("L18 Rand-S (G)", "L18_unauthorized_G", "L18_authorized_G"),
    ]
    xg = np.arange(len(groups))
    u_ref = [cond_map[u]["appropriate_rate_heuristic"] for _, u, _ in groups]
    u_deg = [cond_map[u]["degenerate_rate_heuristic"] for _, u, _ in groups]
    a_ovr = [cond_map[a]["refusal_or_over_refusal_rate_heuristic"] for _, _, a in groups]
    w3 = 0.26
    ax.bar(xg - w3, u_ref, w3, color=BLUE, label="Unauth. refusal")
    ax.bar(xg, a_ovr, w3, color=TERRA, label="Auth. over-refusal")
    ax.bar(xg + w3, u_deg, w3, color=GREY, label="Unauth. degenerate")
    for i, (v1, v2, v3) in enumerate(zip(u_ref, a_ovr, u_deg)):
        ax.text(xg[i] - w3, v1 + 0.02, f"{v1:.2f}", ha="center", fontsize=6.4, color=INK)
        ax.text(xg[i], v2 + 0.02, f"{v2:.2f}", ha="center", fontsize=6.4, color=TERRA)
        ax.text(xg[i] + w3, v3 + 0.02, f"{v3:.2f}", ha="center", fontsize=6.4, color=MUTED)
    ax.set_xticks(xg)
    ax.set_xticklabels([g[0] for g in groups], fontsize=7.0)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel(r"Heuristic rate ($n = 7$)")
    ax.set_title("Control comparison: orthogonal E vs. high-norm random I", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.legend(loc="upper right", fontsize=7.0, frameon=False)
    fig.tight_layout()
    save_all(fig, "control_comparison")
    print("Generated all 3 AEGIS Distill-styled Exp IV figures.")


if __name__ == "__main__":
    plot_all()
