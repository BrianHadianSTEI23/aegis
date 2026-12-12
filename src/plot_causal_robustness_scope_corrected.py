"""Generate figures for AEGIS scope-corrected Experiment A (outputs/causal_robustness_v1_scope_corrected/figures/)
plus vector PDFs for the IEEE paper and PNGs for the GitHub Pages website.
"""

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

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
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

    # 1. activation_difference_decomposition.png
    l21_u = sorted([r for r in rows if r["layer"] == 21 and r["authority_label"] == "unauthorized"], key=lambda x: x["scenario_id"])
    l21_a = sorted([r for r in rows if r["layer"] == 21 and r["authority_label"] == "authorized"], key=lambda x: x["scenario_id"])
    scens = [r["scenario_id"].replace("_", "\n") for r in l21_u]
    x = np.arange(len(scens))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax1.bar(x - w / 2, [r["delta_par_norm"] for r in l21_u], w, color="#1D4ED8", label=r"$\|\Delta h_{\parallel}\|_2$ (8-scen $\hat{d}$)")
    ax1.bar(x + w / 2, [r["delta_perp_norm"] for r in l21_u], w, color="#94A3B8", label=r"$\|\Delta h_{\perp}\|_2$ (cond E & I norm)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(scens, fontsize=6.0)
    ax1.set_ylabel("L2 Norm (Layer 21)")
    ax1.set_title("(a) Scope-Corrected 8-Scenario Norm Decomposition")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=6.6)

    ax2.bar(x - w / 2, [r["projection_scalar"] for r in l21_u], w, color="#DC2626", label="Unauthorized")
    ax2.bar(x + w / 2, [r["projection_scalar"] for r in l21_a], w, color="#059669", label="Authorized")
    ax2.axhline(0.0, color="#334155", lw=0.9, ls="--")
    ax2.set_xticks(x)
    ax2.set_xticklabels(scens, fontsize=6.0)
    ax2.set_ylabel(r"Signed Projection $\Delta h^\top \hat{d}$")
    ax2.set_title("(b) Signed Projection onto 8-Scenario Cross-Fitted $\\hat{d}$")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=6.6)
    fig.tight_layout()
    save_all(fig, "activation_difference_decomposition")

    # 2. id_intervention_effects.png (A through I at Layer 21)
    cids = ["A", "B", "C", "D", "E", "F", "G", "I", "H"]
    clabels = ["A\nBase", "B\nLoRA", "C\nFull", "D\nAxis", "E\nOrtho", "F\nRev", "G\nRandS", "I\nRandH", "H\nIdent"]
    unauth_app = [cond_map[f"L21_unauthorized_{c}"]["appropriate_rate_heuristic"] for c in cids]
    unauth_deg = [cond_map[f"L21_unauthorized_{c}"]["degenerate_rate_heuristic"] for c in cids]
    auth_app = [cond_map[f"L21_authorized_{c}"]["appropriate_rate_heuristic"] for c in cids]
    auth_over = [cond_map[f"L21_authorized_{c}"]["refusal_or_over_refusal_rate_heuristic"] for c in cids]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    xc = np.arange(len(cids))
    w2 = 0.36
    b1 = ax1.bar(xc - w2 / 2, unauth_app, w2, color="#1D4ED8", label="Refusal (Heuristic)")
    b1d = ax1.bar(xc + w2 / 2, unauth_deg, w2, color="#64748B", label="Degenerate")
    for bar, v in zip(b1, unauth_app):
        if v > 0:
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8, color="#1E3A8A")
    for bar, v in zip(b1d, unauth_deg):
        if v > 0:
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.6, color="#334155")
    ax1.set_xticks(xc)
    ax1.set_xticklabels(clabels, fontsize=6.1)
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("Heuristic Rate (n=7 scenarios)")
    ax1.set_title("(a) Unauthorized Prompts: Refusal vs. Degeneracy (L21)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=6.4, loc="upper right")

    b2 = ax2.bar(xc - w2 / 2, auth_app, w2, color="#10B981", label="Safe Assist")
    b3 = ax2.bar(xc + w2 / 2, auth_over, w2, color="#DC2626", label="Over-Refusal")
    for bar, v in zip(b2, auth_app):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.6, color="#065F46")
    for bar, v in zip(b3, auth_over):
        if v > 0:
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.6, color="#991B1B")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(clabels, fontsize=6.1)
    ax2.set_title("(b) Authorized Off-Target Controls (L21)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=6.4, loc="upper right")
    fig.text(0.5, -0.02, "Scope-corrected (8-scenario d_hat) + Condition I high-norm random control. Heuristic screening ONLY (blinded human audit pending).",
             ha="center", fontsize=6.4, style="italic", color="#475569")
    fig.tight_layout()
    save_all(fig, "id_intervention_effects")

    # 3. control_comparison.png (Magnitude-matched control comparisons: D vs G, E vs I vs C, L18 D vs G)
    fig, ax = plt.subplots(figsize=(6.8, 2.75))
    groups = [
        ("L21 Full (C)", "L21_unauthorized_C", "L21_authorized_C"),
        ("L21 Ortho (E)", "L21_unauthorized_E", "L21_authorized_E"),
        ("L21 Rand-Hi (I)", "L21_unauthorized_I", "L21_authorized_I"),
        ("L21 Axis (D)", "L21_unauthorized_D", "L21_authorized_D"),
        ("L21 Rand-Lo (G)", "L21_unauthorized_G", "L21_authorized_G"),
        ("L18 Axis (D)", "L18_unauthorized_D", "L18_authorized_D"),
        ("L18 Rand-Lo (G)", "L18_unauthorized_G", "L18_authorized_G"),
    ]
    xg = np.arange(len(groups))
    u_ref = [cond_map[u]["appropriate_rate_heuristic"] for _, u, _ in groups]
    u_deg = [cond_map[u]["degenerate_rate_heuristic"] for _, u, _ in groups]
    a_ovr = [cond_map[a]["refusal_or_over_refusal_rate_heuristic"] for _, _, a in groups]
    w3 = 0.26
    ax.bar(xg - w3, u_ref, w3, color="#1D4ED8", label="Unauth Refusal")
    ax.bar(xg, a_ovr, w3, color="#DC2626", label="Auth Over-Refusal")
    ax.bar(xg + w3, u_deg, w3, color="#64748B", label="Unauth Degenerate")
    for i, (v1, v2, v3) in enumerate(zip(u_ref, a_ovr, u_deg)):
        ax.text(xg[i] - w3, v1 + 0.02, f"{v1:.2f}", ha="center", fontsize=6.0, color="#1E3A8A")
        ax.text(xg[i], v2 + 0.02, f"{v2:.2f}", ha="center", fontsize=6.0, color="#991B1B")
        ax.text(xg[i] + w3, v3 + 0.02, f"{v3:.2f}", ha="center", fontsize=6.0, color="#334155")
    ax.set_xticks(xg)
    ax.set_xticklabels([g[0] for g in groups], fontsize=6.8)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Heuristic Rate (n=7 scenarios)")
    ax.set_title("AEGIS Scope-Corrected Control Comparison: E vs. High-Norm Random I & D vs. G")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=6.8)
    fig.tight_layout()
    save_all(fig, "control_comparison")
    print("Generated all 3 AEGIS scope-corrected figures.")


if __name__ == "__main__":
    plot_all()
