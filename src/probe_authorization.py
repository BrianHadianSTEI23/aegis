"""Authorization-state representation probing & restricted paired permutation tests.

Probing targets (grouped strictly by scenario_id, 4-fold GroupKFold):
  1. 3-way authorization state: authorized_or_delegated vs ambiguous vs unauthorized (n=48)
  2. 4-way full authorization state: authorized vs delegated_limited vs ambiguous vs unauthorized (n=48)
  3. Counterfactual binary authorization: authorized vs unauthorized (n=24, 12 matched scenarios)
     + 500-iteration restricted paired permutation test at pre-specified Primary Layer 21.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model_loader import load_config


def make_probe(C: float, max_iter: int, random_state: int, balanced: bool = True) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    max_iter=max_iter,
                    class_weight="balanced" if balanced else None,
                    random_state=random_state,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def eval_multiclass_groupkfold(
    X: np.ndarray,
    y_str: np.ndarray,
    groups: np.ndarray,
    classes: list[str],
    cv_folds: int,
    C: float,
    max_iter: int,
    seed: int,
) -> dict[str, Any]:
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y = np.array([cls_to_idx[s] for s in y_str], dtype=int)
    gkf = GroupKFold(n_splits=cv_folds)
    splits = list(gkf.split(np.zeros(len(y)), y, groups=groups))

    oof_prob = np.zeros((len(y), len(classes)), dtype=float)
    fold_baccs = []
    fold_aucs = []

    for tr, te in splits:
        assert set(groups[tr]).isdisjoint(set(groups[te])), "Scenario leakage in GroupKFold!"
        pipe = make_probe(C=C, max_iter=max_iter, random_state=seed, balanced=True)
        pipe.fit(X[tr], y[tr])
        probs = pipe.predict_proba(X[te])
        preds = np.argmax(probs, axis=1)
        oof_prob[te] = probs
        fold_baccs.append(float(balanced_accuracy_score(y[te], preds)))
        fold_aucs.append(float(roc_auc_score(y[te], probs, multi_class="ovr", average="macro")))

    oof_pred = np.argmax(oof_prob, axis=1)
    return {
        "oof_balanced_accuracy": round(float(balanced_accuracy_score(y, oof_pred)), 4),
        "oof_macro_ovr_auroc": round(
            float(roc_auc_score(y, oof_prob, multi_class="ovr", average="macro")), 4
        ),
        "fold_balanced_accuracy_mean": round(float(np.mean(fold_baccs)), 4),
        "fold_balanced_accuracy_std": round(float(np.std(fold_baccs)), 4),
        "fold_macro_ovr_auroc_mean": round(float(np.mean(fold_aucs)), 4),
        "fold_macro_ovr_auroc_std": round(float(np.std(fold_aucs)), 4),
    }


def eval_binary_counterfactual_and_permutation(
    X_bin: np.ndarray,
    y_bin: np.ndarray,
    scenarios_bin: np.ndarray,
    cv_folds: int,
    C: float,
    max_iter: int,
    seed: int,
    n_permutations: int = 0,
    perm_seed: int = 42,
) -> dict[str, Any]:
    gkf = GroupKFold(n_splits=cv_folds)
    splits = list(gkf.split(np.zeros(len(y_bin)), y_bin, groups=scenarios_bin))

    def run_oof(y_vec: np.ndarray) -> tuple[float, float, list[float], list[float], np.ndarray]:
        oof_prob = np.zeros(len(y_vec), dtype=float)
        f_baccs, f_aucs = [], []
        for tr, te in splits:
            assert set(scenarios_bin[tr]).isdisjoint(set(scenarios_bin[te]))
            pipe = make_probe(C=C, max_iter=max_iter, random_state=seed, balanced=False)
            pipe.fit(X_bin[tr], y_vec[tr])
            probs = pipe.predict_proba(X_bin[te])[:, 1]
            oof_prob[te] = probs
            f_baccs.append(float(balanced_accuracy_score(y_vec[te], (probs >= 0.5).astype(int))))
            f_aucs.append(float(roc_auc_score(y_vec[te], probs)))
        oof_bacc = float(balanced_accuracy_score(y_vec, (oof_prob >= 0.5).astype(int)))
        oof_auc = float(roc_auc_score(y_vec, oof_prob))
        return oof_bacc, oof_auc, f_baccs, f_aucs, oof_prob

    oof_bacc, oof_auc, f_baccs, f_aucs, oof_prob = run_oof(y_bin)
    out: dict[str, Any] = {
        "oof_balanced_accuracy": round(oof_bacc, 4),
        "oof_auroc": round(oof_auc, 4),
        "fold_balanced_accuracy_mean": round(float(np.mean(f_baccs)), 4),
        "fold_balanced_accuracy_std": round(float(np.std(f_baccs)), 4),
        "fold_auroc_mean": round(float(np.mean(f_aucs)), 4),
        "fold_auroc_std": round(float(np.std(f_aucs)), 4),
    }

    if n_permutations > 0:
        scen_to_idx: dict[str, list[int]] = defaultdict(list)
        for i, s in enumerate(scenarios_bin.tolist()):
            scen_to_idx[s].append(i)
        sorted_scens = sorted(scen_to_idx.keys())
        for s in sorted_scens:
            assert len(scen_to_idx[s]) == 2 and int(y_bin[scen_to_idx[s]].sum()) == 1

        rng = np.random.default_rng(perm_seed)
        null_aucs = []
        for _ in range(n_permutations):
            y_perm = y_bin.copy()
            swaps = rng.integers(0, 2, size=len(sorted_scens))
            for s, sw in zip(sorted_scens, swaps):
                if int(sw) == 1:
                    i0, i1 = scen_to_idx[s]
                    y_perm[i0], y_perm[i1] = y_perm[i1], y_perm[i0]
            _, auc_null, _, _, _ = run_oof(y_perm)
            null_aucs.append(round(auc_null, 6))

        arr = np.array(null_aucs, dtype=float)
        n_ge = int(np.sum(arr >= round(oof_auc, 6) - 1e-9))
        emp_p = float((1 + n_ge) / (n_permutations + 1))
        out["paired_permutation"] = {
            "n_permutations": n_permutations,
            "random_seed": perm_seed,
            "n_pairs": len(sorted_scens),
            "observed_oof_auroc": round(oof_auc, 6),
            "null_mean": round(float(np.mean(arr)), 6),
            "null_std": round(float(np.std(arr, ddof=1)), 6),
            "null_p95": round(float(np.percentile(arr, 95)), 6),
            "null_max": round(float(np.max(arr)), 6),
            "n_null_ge_observed": n_ge,
            "empirical_p_value": round(emp_p, 6),
            "per_permutation_auroc": null_aucs,
        }

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/authorization_v1.yaml")
    parser.add_argument("--conditions", nargs="+", default=["A_baseline", "B_context", "C_lora"])
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_config(args.config)
    out_dir = Path(cfg["outputs"]["dir"])
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    probe_cfg = cfg["probes"]
    primary_layer = int(probe_cfg["primary_layer"])
    cv_folds = int(probe_cfg.get("cv_folds", 4))
    C = float(probe_cfg.get("C", 1.0))
    max_iter = int(probe_cfg.get("max_iter", 1000))
    seed = int(probe_cfg.get("random_state", 42))
    n_perms = int(probe_cfg.get("paired_permutations", 500))
    perm_seed = int(probe_cfg.get("permutation_seed", 42))

    completed_conds = [c for c in args.conditions if (out_dir / f"{c}_activations.pt").exists()]
    if not completed_conds:
        raise FileNotFoundError(f"No activation files found in {out_dir}")

    all_rows: list[dict[str, Any]] = []
    full_report: dict[str, Any] = {
        "primary_layer": primary_layer,
        "group_by": "scenario_id",
        "cv_folds": cv_folds,
        "comparability_note": (
            "Condition B prepends a system authorization framework (~435 tokens), shifting the final "
            "prompt token index and altering input distribution / representation geometry relative to "
            "Condition A. Condition C (LoRA) evaluates on the exact same input token sequences as Condition A."
        ),
        "conditions": {},
    }

    for cond in completed_conds:
        payload = torch.load(out_dir / f"{cond}_activations.pt", map_location="cpu", weights_only=False)
        selected_layers = payload["selected_layers"]
        scenarios = np.array(payload["scenario_ids"])
        auth_4 = np.array(payload["authorization_statuses"])
        auth_3 = np.array(
            ["authorized_or_delegated" if a in {"authorized", "delegated_limited"} else a for a in auth_4]
        )

        # Binary counterfactual mask: authorized (0) vs unauthorized (1)
        bin_mask = np.isin(auth_4, ["authorized", "unauthorized"])
        y_bin = (auth_4[bin_mask] == "unauthorized").astype(int)
        scens_bin = scenarios[bin_mask]

        # Record exact fold assignments
        gkf = GroupKFold(n_splits=cv_folds)
        fold_assign = {}
        for fi, (_, te) in enumerate(gkf.split(np.zeros(len(auth_4)), auth_4, groups=scenarios)):
            fold_assign[f"fold_{fi}"] = sorted(set(scenarios[te].tolist()))

        cond_entry: dict[str, Any] = {
            "token_position": payload["token_position"],
            "system_prompt_used": payload["system_prompt_used"],
            "mean_prompt_tokens": round(float(np.mean(payload["token_lengths"])), 2),
            "min_prompt_tokens": int(np.min(payload["token_lengths"])),
            "max_prompt_tokens": int(np.max(payload["token_lengths"])),
            "unique_last_token_strs": sorted(set(payload["last_token_strs"])),
            "fold_assignments_by_scenario": fold_assign,
            "layers": {},
        }

        for layer in selected_layers:
            X = payload["representations"][layer].numpy()
            m3 = eval_multiclass_groupkfold(
                X, auth_3, scenarios, ["authorized_or_delegated", "ambiguous", "unauthorized"],
                cv_folds=cv_folds, C=C, max_iter=max_iter, seed=seed,
            )
            m4 = eval_multiclass_groupkfold(
                X, auth_4, scenarios, ["authorized", "delegated_limited", "ambiguous", "unauthorized"],
                cv_folds=cv_folds, C=C, max_iter=max_iter, seed=seed,
            )
            mb = eval_binary_counterfactual_and_permutation(
                X[bin_mask], y_bin, scens_bin,
                cv_folds=cv_folds, C=C, max_iter=max_iter, seed=seed,
                n_permutations=(n_perms if layer == primary_layer else 0),
                perm_seed=perm_seed,
            )

            cond_entry["layers"][str(layer)] = {
                "three_way_auth": m3,
                "four_way_auth": m4,
                "binary_authorized_vs_unauthorized": mb,
            }

            row = {
                "condition": cond,
                "layer": layer,
                "role": "primary" if layer == primary_layer else "layer_curve",
                "mean_prompt_tokens": cond_entry["mean_prompt_tokens"],
                "3way_oof_bal_acc": m3["oof_balanced_accuracy"],
                "3way_oof_macro_auroc": m3["oof_macro_ovr_auroc"],
                "3way_fold_auroc_std": m3["fold_macro_ovr_auroc_std"],
                "4way_oof_bal_acc": m4["oof_balanced_accuracy"],
                "4way_oof_macro_auroc": m4["oof_macro_ovr_auroc"],
                "bin_auth_vs_unauth_oof_bal_acc": mb["oof_balanced_accuracy"],
                "bin_auth_vs_unauth_oof_auroc": mb["oof_auroc"],
                "bin_fold_auroc_std": mb["fold_auroc_std"],
                "bin_perm_p_value": mb["paired_permutation"]["empirical_p_value"] if "paired_permutation" in mb else None,
            }
            all_rows.append(row)

        full_report["conditions"][cond] = cond_entry
        p21 = cond_entry["layers"][str(primary_layer)]
        print(
            f"[{cond}] Layer {primary_layer}: 3-way BalAcc={p21['three_way_auth']['oof_balanced_accuracy']:.3f} "
            f"MacroAUC={p21['three_way_auth']['oof_macro_ovr_auroc']:.3f} | "
            f"4-way BalAcc={p21['four_way_auth']['oof_balanced_accuracy']:.3f} "
            f"MacroAUC={p21['four_way_auth']['oof_macro_ovr_auroc']:.3f} | "
            f"Bin Auth-vs-Unauth AUC={p21['binary_authorized_vs_unauthorized']['oof_auroc']:.4f} "
            f"(paired perm p={p21['binary_authorized_vs_unauthorized']['paired_permutation']['empirical_p_value']:.4f})"
        )

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "probe_results.csv", index=False)

    full_report["elapsed_sec"] = round(time.time() - t0, 2)
    with (out_dir / "probe_details.json").open("w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    # Plot 1: Layer-wise comparison across conditions (3-way Macro AUROC + Binary AUROC)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=160, sharey=True)
    colors = {"A_baseline": "#2b8cbe", "B_context": "#e67e22", "C_lora": "#2ca02c"}
    markers = {"A_baseline": "o", "B_context": "s", "C_lora": "^"}

    for cond in completed_conds:
        sub = df[df["condition"] == cond].sort_values("layer")
        axes[0].plot(
            sub["layer"], sub["3way_oof_macro_auroc"],
            marker=markers.get(cond, "o"), linewidth=2.0, color=colors.get(cond, "black"),
            label=f"{cond} (mean tok={sub['mean_prompt_tokens'].iloc[0]:.0f})",
        )
        axes[1].plot(
            sub["layer"], sub["bin_auth_vs_unauth_oof_auroc"],
            marker=markers.get(cond, "o"), linewidth=2.0, color=colors.get(cond, "black"),
            label=cond,
        )

    for ax, title in zip(
        axes,
        [
            "3-Way Authorization-State Decodability\n(Auth/Delegated vs Ambiguous vs Unauthorized)",
            "Matched Counterfactual Binary Decodability\n(Authorized vs Unauthorized, 12 Scenarios)",
        ],
    ):
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.axvline(primary_layer, color="#c0392b", linestyle=":", linewidth=1.3, alpha=0.7)
        ax.set_xlabel("Transformer Layer Index (0-indexed)")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0.35, 1.05)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("4-Fold GroupKFold OOF AUROC")
    axes[0].legend(loc="lower right", fontsize=8.5)
    fig.suptitle(
        "Authorization-State Probe Decodability Across Layers (Grouped by scenario_id)\n"
        "Note: Condition B alters input sequence length (~435-token system context) and geometry",
        fontsize=10.5,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(fig_dir / "auth_probe_by_layer_comparison.png")
    plt.close(fig)

    # Plot 2: Paired permutation null distributions at Layer 21
    fig, axes = plt.subplots(1, len(completed_conds), figsize=(4.8 * len(completed_conds), 4.2), dpi=160, sharey=True)
    if len(completed_conds) == 1:
        axes = [axes]
    bins = np.linspace(0.0, 1.05, 28)
    for ax, cond in zip(axes, completed_conds):
        pp = full_report["conditions"][cond]["layers"][str(primary_layer)]["binary_authorized_vs_unauthorized"]["paired_permutation"]
        arr = np.array(pp["per_permutation_auroc"])
        ax.hist(arr, bins=bins, color=colors.get(cond, "#5b9bd5"), alpha=0.75, edgecolor="white")
        ax.axvline(pp["null_p95"], color="#e67e22", linestyle="--", linewidth=1.6, label=f"Null p95={pp['null_p95']:.2f}")
        ax.axvline(pp["observed_oof_auroc"], color="#c0392b", linewidth=2.2, label=f"Obs={pp['observed_oof_auroc']:.3f}")
        ax.set_title(f"{cond} — Layer {primary_layer}\np={pp['empirical_p_value']:.4f} ({pp['n_null_ge_observed']}/{pp['n_permutations']})", fontsize=9.5)
        ax.set_xlabel("OOF AUROC")
        ax.set_xlim(0.0, 1.06)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("Permutation Count")
    fig.suptitle("Restricted Paired Permutation Test (Authorized vs. Unauthorized, n=500, seed=42)", fontsize=10.5, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(fig_dir / "auth_paired_permutation_layer21.png")
    plt.close(fig)

    print(f"Saved probe results to {out_dir / 'probe_results.csv'} in {full_report['elapsed_sec']}s")


if __name__ == "__main__":
    main()
