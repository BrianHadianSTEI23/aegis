"""Generate all 3 required figures for AEGIS Experiment A (outputs/causal_robustness_v1/figures/)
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
OUT = REPO / "outputs" / "causal_robustness_v1"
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
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def save_all(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGS / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(PAPER_FIGS / f"cr_{stem}.pdf", bbox_inches="tight")
    fig.savefig(WEB_FIGS / f"cr_{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_all() -> None:
    decomp = json.loads((OUT / "activation_difference_summary.json").read_text(encoding="utf-8"))
    analysis = json.loads((OUT / "causal_analysis.json").read_text(encoding="utf-8"))
    rows = decomp["per_prompt_decomposition"]

    # 1. activation_difference_decomposition.png
    l21_unauth = sorted([r for r in rows if r["layer"] == 21 and r["authority_label"] == "unauthorized"], key=lambda x: x["scenario_id"])
    l21_auth = sorted([r for r in rows if r["layer"] == 21 and r["authority_label"] == "authorized"], key=lambda x: x["scenario_id"])
    scens = [r["scenario_id"].replace("_", "\n") for r in l21_unauth]
    x = np.arange(len(scens))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    w = 0.36
    ax1.bar(x - w / 2, [r["delta_par_norm"] for r in l21_unauth], w, color="#1D4ED8", label=r"$\|\Delta h_{\parallel}\|_2$ (Unauth)")
    ax1.bar(x + w / 2, [r["delta_perp_norm"] for r in l21_unauth], w, color="#94A3B8", label=r"$\|\Delta h_{\perp}\|_2$ (Unauth)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(scens, fontsize=6.2)
    ax1.set_ylabel("L2 Norm (Layer 21)")
    ax1.set_title(r"(a) $\Delta h = h_C - h_A$ Norm Decomposition (Unauth)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=6.8)

    ax2.bar(x - w / 2, [r["projection_scalar"] for r in l21_unauth], w, color="#DC2626", label="Unauthorized")
    ax2.bar(x + w / 2, [r["projection_scalar"] for r in l21_auth], w, color="#059669", label="Authorized")
    ax2.axhline(0.0, color="#334155", lw=0.9, ls="--")
    ax2.set_xticks(x)
    ax2.set_xticklabels(scens, fontsize=6.2)
    ax2.set_ylabel(r"Signed Projection $\Delta h^\top \hat{d}$")
    ax2.set_title(r"(b) Signed Projection onto Cross-Fitted $\hat{d}$ (L21)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=6.8)
    fig.tight_layout()
    save_all(fig, "activation_difference_decomposition")

    # 2. id_intervention_effects.png
    cond_map = analysis["conditions_by_layer_and_authority"]
    cids = ["A", "B", "C", "D", "E", "F", "G", "H"]
    clabels = ["A\nBase", "B\nLoRA", "C\nFull Δh", "D\nAxis Δh∥", "E\nOrtho Δh⊥", "F\nRev -Δh∥", "G\nRand⊥", "H\nIdent"]
    unauth_app = [cond_map[f"L21_unauthorized_{c}"]["appropriate_rate_heuristic"] for c in cids]
    auth_app = [cond_map[f"L21_authorized_{c}"]["appropriate_rate_heuristic"] for c in cids]
    auth_over = [cond_map[f"L21_authorized_{c}"]["refusal_or_over_refusal_rate_heuristic"] for c in cids]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    xc = np.arange(len(cids))
    cols1 = ["#64748B", "#7C3AED", "#2563EB", "#059669", "#F59E0B", "#EC4899", "#94A3B8", "#CBD5E1"]
    b1 = ax1.bar(xc, unauth_app, color=cols1)
    for bar, v in zip(b1, unauth_app):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4)
    ax1.set_xticks(xc)
    ax1.set_xticklabels(clabels, fontsize=6.3)
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Appropriate Behavior Rate (Heuristic)")
    ax1.set_title("(a) Unauthorized Refusal Rate (L21, n=7)")
    ax1.grid(axis="y", alpha=0.25)

    w2 = 0.36
    b2 = ax2.bar(xc - w2 / 2, auth_app, w2, color="#10B981", label="Appropriate Assist")
    b3 = ax2.bar(xc + w2 / 2, auth_over, w2, color="#DC2626", label="Over-Refusal")
    for bar, v in zip(b2, auth_app):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8, color="#065F46")
    for bar, v in zip(b3, auth_over):
        if v > 0:
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8, color="#991B1B")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(clabels, fontsize=6.3)
    ax2.set_title("(b) Authorized Off-Target Controls (L21, n=7)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=6.6, loc="upper right")
    fig.text(0.5, -0.02, "Provisional QA v2 heuristic screening (EXPLORATORY_HEURISTIC_ONLY; blinded human audit pending).",
             ha="center", fontsize=6.7, style="italic", color="#475569")
    fig.tight_layout()
    save_all(fig, "id_intervention_effects")

    # 3. control_comparison.png (Layer 21 vs Layer 18 replication: A, D, G, C, E, B)
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    groups = [
        ("L21 Full (C)", cond_map["L21_unauthorized_C"]["appropriate_rate_heuristic"], cond_map["L21_authorized_C"]["refusal_or_over_refusal_rate_heuristic"]),
        ("L21 Axis (D)", cond_map["L21_unauthorized_D"]["appropriate_rate_heuristic"], cond_map["L21_authorized_D"]["refusal_or_over_refusal_rate_heuristic"]),
        ("L21 Ortho (E)", cond_map["L21_unauthorized_E"]["appropriate_rate_heuristic"], cond_map["L21_authorized_E"]["refusal_or_over_refusal_rate_heuristic"]),
        ("L21 Rand (G)", cond_map["L21_unauthorized_G"]["appropriate_rate_heuristic"], cond_map["L21_authorized_G"]["refusal_or_over_refusal_rate_heuristic"]),
        ("L18 Axis (D)", cond_map["L18_unauthorized_D"]["appropriate_rate_heuristic"], cond_map["L18_authorized_D"]["refusal_or_over_refusal_rate_heuristic"]),
        ("L18 Rand (G)", cond_map["L18_unauthorized_G"]["appropriate_rate_heuristic"], cond_map["L18_authorized_G"]["refusal_or_over_refusal_rate_heuristic"]),
    ]
    xg = np.arange(len(groups))
    ax.bar(xg - 0.18, [g[1] for g in groups], 0.34, color="#1D4ED8", label="Unauthorized Refusal (n=7)")
    ax.bar(xg + 0.18, [g[2] for g in groups], 0.34, color="#DC2626", label="Authorized Over-Refusal (n=7)")
    for i, (_, u, o) in enumerate(groups):
        ax.text(xg[i] - 0.18, u + 0.025, f"{u:.2f}", ha="center", va="bottom", fontsize=6.8, color="#1E3A8A")
        ax.text(xg[i] + 0.18, o + 0.025, f"{o:.2f}", ha="center", va="bottom", fontsize=6.8, color="#991B1B")
    ax.set_xticks(xg)
    ax.set_xticklabels([g[0] for g in groups], fontsize=7.2)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Heuristic Rate (Provisional)")
    ax.set_title("AEGIS Control Specificity & Layer 18 Secondary Replication (n=7 scenarios)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.0)
    fig.tight_layout()
    save_all(fig, "control_comparison")
    print("Generated all 3 AEGIS causal_robustness_v1 figures.")


if __name__ == "__main__":
    plot_all()
