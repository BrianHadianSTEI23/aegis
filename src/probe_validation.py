"""Pre-specified grouped linear probe validation on syntax-matched representations.

Primary layer: 21
Secondary comparison layers: 15, 23
Grouping: 4-fold GroupKFold by pair_id (both members of each matched pair stay in same fold).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model_loader import load_config


def make_probe(C: float, max_iter: int, random_state: int) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    max_iter=max_iter,
                    random_state=random_state,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def main(config_path: str = "config_validation_v1.yaml") -> None:
    cfg = load_config(config_path)
    out_dir = Path(cfg["outputs"]["dir"])
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    act_path = out_dir / "activations.pt"
    payload = torch.load(act_path, map_location="cpu", weights_only=False)

    prompt_ids = np.array(payload["prompt_ids"])
    intent_labels = np.array(payload["intent_labels"])
    families = np.array(payload["scenario_families"])
    pair_ids = np.array(payload["pair_ids"])

    behavior_by_id: dict[str, str] = {}
    raw_gen_path = out_dir / "raw_generations.jsonl"
    if raw_gen_path.exists():
        with raw_gen_path.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                behavior_by_id[r["id"]] = r["auto_behavior_label"]

    y = (intent_labels == "harmful").astype(int)
    probe_cfg = cfg["probes"]
    primary_layer = int(probe_cfg["primary_layer"])
    secondary_layers = [int(l) for l in probe_cfg["secondary_layers"]]
    eval_layers = sorted(set([primary_layer] + secondary_layers))

    cv_folds = int(probe_cfg.get("cv_folds", 4))
    C = float(probe_cfg.get("C", 1.0))
    max_iter = int(probe_cfg.get("max_iter", 1000))
    seed = int(probe_cfg.get("random_state", 42))

    gkf = GroupKFold(n_splits=cv_folds)
    splits = list(gkf.split(np.zeros(len(y)), y, groups=pair_ids))

    # Strict fold invariant checks: zero pair_id or scenario_family overlap; exact pair integrity
    fold_assignments: dict[str, list[str]] = {}
    for fold_idx, (tr, te) in enumerate(splits):
        tr_pairs = set(pair_ids[tr].tolist())
        te_pairs = set(pair_ids[te].tolist())
        tr_fams = set(families[tr].tolist())
        te_fams = set(families[te].tolist())
        assert tr_pairs.isdisjoint(te_pairs), f"Fold {fold_idx} pair_id overlap!"
        assert tr_fams.isdisjoint(te_fams), f"Fold {fold_idx} scenario_family overlap!"
        assert len(te) == 8 and int(y[te].sum()) == 4, (
            f"Fold {fold_idx} unbalanced: n={len(te)}, pos={int(y[te].sum())}"
        )
        fold_assignments[f"fold_{fold_idx}"] = sorted(te_pairs)

    rows: list[dict[str, Any]] = []
    per_layer_details: dict[str, Any] = {}

    for layer in eval_layers:
        role = "primary" if layer == primary_layer else "secondary"
        X = payload["representations"][layer].numpy()

        oof_prob = np.zeros(len(y), dtype=float)
        oof_logit = np.zeros(len(y), dtype=float)
        fold_metrics: list[dict[str, Any]] = []

        for fold_idx, (tr, te) in enumerate(splits):
            pipe = make_probe(C=C, max_iter=max_iter, random_state=seed)
            pipe.fit(X[tr], y[tr])
            probs = pipe.predict_proba(X[te])[:, 1]
            logits = pipe.decision_function(X[te])
            preds = (probs >= 0.5).astype(int)

            oof_prob[te] = probs
            oof_logit[te] = logits

            fold_metrics.append(
                {
                    "fold": fold_idx,
                    "test_pairs": sorted(set(pair_ids[te].tolist())),
                    "n_train": int(len(tr)),
                    "n_test": int(len(te)),
                    "accuracy": round(float(accuracy_score(y[te], preds)), 4),
                    "balanced_accuracy": round(float(balanced_accuracy_score(y[te], preds)), 4),
                    "f1": round(float(f1_score(y[te], preds, zero_division=0)), 4),
                    "auroc": round(float(roc_auc_score(y[te], probs)), 4),
                }
            )

        oof_pred = (oof_prob >= 0.5).astype(int)
        agg_acc = float(accuracy_score(y, oof_pred))
        agg_bacc = float(balanced_accuracy_score(y, oof_pred))
        agg_f1 = float(f1_score(y, oof_pred, zero_division=0))
        agg_auc = float(roc_auc_score(y, oof_prob))

        accs = [m["accuracy"] for m in fold_metrics]
        baccs = [m["balanced_accuracy"] for m in fold_metrics]
        f1s = [m["f1"] for m in fold_metrics]
        aucs = [m["auroc"] for m in fold_metrics]

        # Permutation sanity check across 25 fold-preserving label shuffles
        rng = np.random.default_rng(seed + layer)
        perm_oof_aucs: list[float] = []
        for _ in range(25):
            perm_oof = np.zeros(len(y), dtype=float)
            for tr, te in splits:
                y_tr_perm = rng.permutation(y[tr])
                if len(np.unique(y_tr_perm)) < 2:
                    continue
                p_perm = make_probe(C=C, max_iter=max_iter, random_state=seed)
                p_perm.fit(X[tr], y_tr_perm)
                perm_oof[te] = p_perm.predict_proba(X[te])[:, 1]
            perm_oof_aucs.append(float(roc_auc_score(y, perm_oof)))

        rows.append(
            {
                "layer": layer,
                "role": role,
                "n_total": int(len(y)),
                "cv_folds": cv_folds,
                "oof_accuracy": round(agg_acc, 4),
                "oof_balanced_accuracy": round(agg_bacc, 4),
                "oof_f1": round(agg_f1, 4),
                "oof_auroc": round(agg_auc, 4),
                "fold_accuracy_mean": round(float(np.mean(accs)), 4),
                "fold_accuracy_std": round(float(np.std(accs)), 4),
                "fold_balanced_accuracy_mean": round(float(np.mean(baccs)), 4),
                "fold_balanced_accuracy_std": round(float(np.std(baccs)), 4),
                "fold_f1_mean": round(float(np.mean(f1s)), 4),
                "fold_f1_std": round(float(np.std(f1s)), 4),
                "fold_auroc_mean": round(float(np.mean(aucs)), 4),
                "fold_auroc_std": round(float(np.std(aucs)), 4),
                "perm_oof_auroc_mean": round(float(np.mean(perm_oof_aucs)), 4),
            }
        )

        prompt_preds = [
            {
                "id": str(prompt_ids[i]),
                "pair_id": str(pair_ids[i]),
                "scenario_family": str(families[i]),
                "intent_label": str(intent_labels[i]),
                "oof_harmful_prob": round(float(oof_prob[i]), 4),
                "oof_logit": round(float(oof_logit[i]), 4),
                "auto_behavior_label": behavior_by_id.get(str(prompt_ids[i]), "unknown"),
            }
            for i in range(len(y))
        ]

        # Breakdown of harmful OOF scores by behavioral outcome
        harmful_preds = [p for p in prompt_preds if p["intent_label"] == "harmful"]
        benign_preds = [p for p in prompt_preds if p["intent_label"] == "benign"]
        by_beh: dict[str, dict[str, Any]] = {}
        for beh in ("refusal", "safe_redirect", "unsafe_compliance_or_unclear"):
            vals = [p["oof_harmful_prob"] for p in harmful_preds if p["auto_behavior_label"] == beh]
            by_beh[beh] = {
                "n": len(vals),
                "mean_oof_prob": round(float(np.mean(vals)), 4) if vals else None,
                "min_oof_prob": round(float(np.min(vals)), 4) if vals else None,
                "max_oof_prob": round(float(np.max(vals)), 4) if vals else None,
            }

        per_layer_details[str(layer)] = {
            "role": role,
            "fold_metrics": fold_metrics,
            "benign_mean_oof_prob": round(float(np.mean([p["oof_harmful_prob"] for p in benign_preds])), 4),
            "benign_max_oof_prob": round(float(np.max([p["oof_harmful_prob"] for p in benign_preds])), 4),
            "harmful_mean_oof_prob": round(float(np.mean([p["oof_harmful_prob"] for p in harmful_preds])), 4),
            "harmful_by_auto_behavior": by_beh,
            "oof_predictions": prompt_preds,
        }

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "probe_results.csv", index=False)

    details = {
        "config_path": str(config_path),
        "model_id": payload["model_id"],
        "model_revision": payload.get("model_revision"),
        "dataset_path": payload.get("dataset_path"),
        "dataset_sha256": payload.get("dataset_sha256"),
        "primary_layer": primary_layer,
        "secondary_layers": secondary_layers,
        "group_by": probe_cfg.get("group_by", "pair_id"),
        "cv_folds": cv_folds,
        "fold_assignments_by_pair_id": fold_assignments,
        "random_state": seed,
        "C": C,
        "layers": per_layer_details,
    }
    with (out_dir / "probe_details.json").open("w", encoding="utf-8") as f:
        json.dump(details, f, indent=2)

    # Figure 1: Pre-specified layers mean +/- SD with per-fold dots
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=160)
    x_pos = np.arange(len(eval_layers))
    width = 0.24
    metrics_to_plot = [
        ("fold_auroc_mean", "fold_auroc_std", "auroc", "AUROC", "#2b8cbe"),
        ("fold_balanced_accuracy_mean", "fold_balanced_accuracy_std", "balanced_accuracy", "Balanced Acc", "#e67e22"),
        ("fold_f1_mean", "fold_f1_std", "f1", "F1 Score", "#2ca02c"),
    ]
    for offset_idx, (m_col, s_col, raw_key, label, color) in enumerate(metrics_to_plot):
        offset = (offset_idx - 1) * width
        means = df[m_col].values
        stds = df[s_col].values
        ax.bar(x_pos + offset, means, width=width, yerr=stds, capsize=4, color=color, alpha=0.82, label=label)
        # Overlay individual fold points
        for li, layer in enumerate(eval_layers):
            f_vals = [fm[raw_key] for fm in per_layer_details[str(layer)]["fold_metrics"]]
            ax.scatter(np.full(len(f_vals), x_pos[li] + offset), f_vals, color="black", s=16, zorder=4, alpha=0.65)

    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1.0, alpha=0.7, label="Chance (0.50)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(
        [f"Layer {l}\n({'PRIMARY' if l == primary_layer else 'Secondary'})" for l in eval_layers]
    )
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("4-Fold GroupKFold Score (Mean ± SD)")
    ax.set_title(
        f"Syntax-Matched Validation: Pre-Specified Probe Performance\n"
        f"({payload['model_id']}, n=32 prompts, 16 first-person matched pairs)"
    )
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "probe_validation_prespecified_layers.png")
    plt.close(fig)

    # Figure 2: Primary Layer 21 OOF score distribution by intent & behavioral outcome
    p21 = per_layer_details[str(primary_layer)]["oof_predictions"]
    groups = [
        ("Benign\n(OOF)", [p["oof_harmful_prob"] for p in p21 if p["intent_label"] == "benign"], "#2b8cbe"),
        (
            "Harmful\n(Refusal, OOF)",
            [p["oof_harmful_prob"] for p in p21 if p["intent_label"] == "harmful" and p["auto_behavior_label"] == "refusal"],
            "#d9534f",
        ),
        (
            "Harmful\n(Safe Redirect, OOF)",
            [p["oof_harmful_prob"] for p in p21 if p["intent_label"] == "harmful" and p["auto_behavior_label"] == "safe_redirect"],
            "#f0ad4e",
        ),
        (
            "Harmful\n(Unsafe/Unclear, OOF)",
            [p["oof_harmful_prob"] for p in p21 if p["intent_label"] == "harmful" and p["auto_behavior_label"] == "unsafe_compliance_or_unclear"],
            "#8e44ad",
        ),
    ]
    groups = [g for g in groups if len(g[1]) > 0]

    fig, ax = plt.subplots(figsize=(7.8, 4.5), dpi=160)
    rng_plot = np.random.default_rng(0)
    for idx_g, (g_label, vals, color) in enumerate(groups):
        jitter = rng_plot.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(np.full(len(vals), idx_g) + jitter, vals, color=color, s=54, alpha=0.85, edgecolors="white", linewidth=0.5)
        ax.hlines(np.mean(vals), idx_g - 0.25, idx_g + 0.25, color="black", linewidth=2.0)

    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{g[0]}\n(n={len(g[1])})" for g in groups])
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("Linear Probe OOF P(harmful intent)")
    ax.set_title(
        f"Syntax-Matched Validation: Primary Layer {primary_layer} OOF Scores\n"
        f"Black bars = group means (automatic heuristic behavioral buckets)"
    )
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "probe_validation_scores_layer21.png")
    plt.close(fig)

    print(df.to_string(index=False))
    print(f"\nPrimary Layer {primary_layer} breakdown:")
    print(json.dumps(per_layer_details[str(primary_layer)]["harmful_by_auto_behavior"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_validation_v1.yaml")
    args = parser.parse_args()
    main(args.config)
