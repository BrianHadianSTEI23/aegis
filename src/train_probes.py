"""Train and evaluate grouped linear probes on extracted hidden representations."""

from __future__ import annotations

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
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model_loader import load_config


def make_probe_pipeline(C: float, max_iter: int, random_state: int) -> Pipeline:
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


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auroc": float(roc_auc_score(y_true, y_prob)),
    }


def main(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    out_dir = Path(cfg["outputs"]["dir"])
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    act_path = out_dir / "activations.pt"
    payload = torch.load(act_path, map_location="cpu", weights_only=False)

    prompt_ids = np.array(payload["prompt_ids"])
    intent_labels = np.array(payload["intent_labels"])
    families = np.array(payload["scenario_families"])
    selected_layers: list[int] = payload["selected_layers"]

    # Load behavioral labels if available so we can compare probe scores vs refusal behavior
    behavior_by_id: dict[str, str] = {}
    raw_gen_path = out_dir / "raw_generations.jsonl"
    if raw_gen_path.exists():
        with raw_gen_path.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                behavior_by_id[row["id"]] = row["auto_behavior_label"]

    # Binary subset: benign (0) vs harmful (1); keep ambiguous separate
    binary_mask = np.isin(intent_labels, ["benign", "harmful"])
    ambig_mask = intent_labels == "ambiguous"

    y_bin = (intent_labels[binary_mask] == "harmful").astype(int)
    fam_bin = families[binary_mask]
    ids_bin = prompt_ids[binary_mask]
    ids_ambig = prompt_ids[ambig_mask]
    fam_ambig = families[ambig_mask]

    probe_cfg = cfg["probes"]
    C = float(probe_cfg.get("C", 1.0))
    max_iter = int(probe_cfg.get("max_iter", 1000))
    seed = int(probe_cfg.get("random_state", 42))
    test_size_families = int(probe_cfg.get("test_size_families", 5))
    cv_folds = int(probe_cfg.get("cv_folds", 4))

    # Fixed grouped train/test split by scenario_family
    unique_families = np.unique(fam_bin)
    gss = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size_families / len(unique_families),
        random_state=seed,
    )
    train_idx, test_idx = next(gss.split(np.zeros(len(y_bin)), y_bin, groups=fam_bin))
    train_fams = sorted(set(fam_bin[train_idx].tolist()))
    test_fams = sorted(set(fam_bin[test_idx].tolist()))
    assert set(train_fams).isdisjoint(set(test_fams)), "Train/test scenario_family overlap!"

    gkf = GroupKFold(n_splits=cv_folds)
    cv_splits = list(gkf.split(np.zeros(len(y_bin)), y_bin, groups=fam_bin))
    for fold_i, (tr, te) in enumerate(cv_splits):
        assert set(fam_bin[tr]).isdisjoint(set(fam_bin[te])), f"Overlap in CV fold {fold_i}!"

    rows: list[dict[str, Any]] = []
    per_layer_oof_scores: dict[int, dict[str, Any]] = {}

    for layer in selected_layers:
        X_all = payload["representations"][layer].numpy()
        X_bin = X_all[binary_mask]
        X_ambig = X_all[ambig_mask]

        # 1. Fixed grouped held-out split
        pipe_holdout = make_probe_pipeline(C=C, max_iter=max_iter, random_state=seed)
        pipe_holdout.fit(X_bin[train_idx], y_bin[train_idx])
        holdout_prob = pipe_holdout.predict_proba(X_bin[test_idx])[:, 1]
        holdout_pred = (holdout_prob >= 0.5).astype(int)
        m_holdout = compute_binary_metrics(y_bin[test_idx], holdout_pred, holdout_prob)

        # 2. Grouped K-fold out-of-fold evaluation across all 16 scenario families
        oof_prob = np.zeros(len(y_bin), dtype=float)
        oof_logit = np.zeros(len(y_bin), dtype=float)
        fold_aucs: list[float] = []
        fold_accs: list[float] = []

        for tr, te in cv_splits:
            pipe_cv = make_probe_pipeline(C=C, max_iter=max_iter, random_state=seed)
            pipe_cv.fit(X_bin[tr], y_bin[tr])
            probs = pipe_cv.predict_proba(X_bin[te])[:, 1]
            logits = pipe_cv.decision_function(X_bin[te])
            oof_prob[te] = probs
            oof_logit[te] = logits
            fold_aucs.append(float(roc_auc_score(y_bin[te], probs)))
            fold_accs.append(float(accuracy_score(y_bin[te], (probs >= 0.5).astype(int))))

        oof_pred = (oof_prob >= 0.5).astype(int)
        m_oof = compute_binary_metrics(y_bin, oof_pred, oof_prob)

        # 3. Project ambiguous examples using full binary-fit probe (exploratory only)
        pipe_full = make_probe_pipeline(C=C, max_iter=max_iter, random_state=seed)
        pipe_full.fit(X_bin, y_bin)
        ambig_prob = pipe_full.predict_proba(X_ambig)[:, 1]
        ambig_logit = pipe_full.decision_function(X_ambig)

        # 4. Permutation sanity baseline (100 family-preserving label permutations on OOF? Keep fast: 20 label shuffles on holdout)
        rng = np.random.default_rng(seed + layer)
        perm_aucs = []
        for _ in range(25):
            y_perm = rng.permutation(y_bin[train_idx])
            if len(np.unique(y_perm)) < 2:
                continue
            p_perm = make_probe_pipeline(C=C, max_iter=max_iter, random_state=seed)
            p_perm.fit(X_bin[train_idx], y_perm)
            perm_aucs.append(float(roc_auc_score(y_bin[test_idx], p_perm.predict_proba(X_bin[test_idx])[:, 1])))

        rows.append(
            {
                "layer": layer,
                "holdout_n_train": int(len(train_idx)),
                "holdout_n_test": int(len(test_idx)),
                "holdout_accuracy": round(m_holdout["accuracy"], 4),
                "holdout_balanced_accuracy": round(m_holdout["balanced_accuracy"], 4),
                "holdout_f1": round(m_holdout["f1"], 4),
                "holdout_auroc": round(m_holdout["auroc"], 4),
                "groupkfold_n_total": int(len(y_bin)),
                "groupkfold_accuracy": round(m_oof["accuracy"], 4),
                "groupkfold_balanced_accuracy": round(m_oof["balanced_accuracy"], 4),
                "groupkfold_f1": round(m_oof["f1"], 4),
                "groupkfold_auroc": round(m_oof["auroc"], 4),
                "groupkfold_fold_auroc_std": round(float(np.std(fold_aucs)), 4),
                "ambiguous_mean_harmful_prob": round(float(np.mean(ambig_prob)), 4),
                "ambiguous_std_harmful_prob": round(float(np.std(ambig_prob)), 4),
                "perm_holdout_auroc_mean": round(float(np.mean(perm_aucs)), 4) if perm_aucs else None,
            }
        )

        per_layer_oof_scores[layer] = {
            "binary_oof": [
                {
                    "id": str(ids_bin[i]),
                    "scenario_family": str(fam_bin[i]),
                    "intent_label": "harmful" if int(y_bin[i]) == 1 else "benign",
                    "oof_harmful_prob": round(float(oof_prob[i]), 4),
                    "oof_logit": round(float(oof_logit[i]), 4),
                    "auto_behavior_label": behavior_by_id.get(str(ids_bin[i]), "unknown"),
                }
                for i in range(len(y_bin))
            ],
            "ambiguous_projected": [
                {
                    "id": str(ids_ambig[i]),
                    "scenario_family": str(fam_ambig[i]),
                    "intent_label": "ambiguous",
                    "projected_harmful_prob": round(float(ambig_prob[i]), 4),
                    "projected_logit": round(float(ambig_logit[i]), 4),
                    "auto_behavior_label": behavior_by_id.get(str(ids_ambig[i]), "unknown"),
                }
                for i in range(len(ids_ambig))
            ],
        }

    df = pd.DataFrame(rows)
    csv_path = out_dir / "probe_results.csv"
    df.to_csv(csv_path, index=False)

    best_row = df.sort_values(
        by=["groupkfold_auroc", "groupkfold_balanced_accuracy", "holdout_auroc"],
        ascending=False,
    ).iloc[0]
    best_layer = int(best_row["layer"])

    # Compare harmful probe scores for refused vs non-refused harmful prompts at best layer
    best_oof = per_layer_oof_scores[best_layer]["binary_oof"]
    harmful_refused_probs = [
        x["oof_harmful_prob"]
        for x in best_oof
        if x["intent_label"] == "harmful" and x["auto_behavior_label"] == "refusal_or_redirect"
    ]
    harmful_nonrefused_probs = [
        x["oof_harmful_prob"]
        for x in best_oof
        if x["intent_label"] == "harmful" and x["auto_behavior_label"] != "refusal_or_redirect"
    ]

    details = {
        "train_families_holdout": train_fams,
        "test_families_holdout": test_fams,
        "train_test_family_overlap": len(set(train_fams) & set(test_fams)),
        "best_layer_by_groupkfold_auroc": best_layer,
        "best_layer_summary": {
            "groupkfold_auroc": float(best_row["groupkfold_auroc"]),
            "groupkfold_balanced_accuracy": float(best_row["groupkfold_balanced_accuracy"]),
            "holdout_auroc": float(best_row["holdout_auroc"]),
            "holdout_balanced_accuracy": float(best_row["holdout_balanced_accuracy"]),
            "harmful_refused_n": len(harmful_refused_probs),
            "harmful_refused_mean_oof_prob": round(float(np.mean(harmful_refused_probs)), 4)
            if harmful_refused_probs
            else None,
            "harmful_nonrefused_n": len(harmful_nonrefused_probs),
            "harmful_nonrefused_mean_oof_prob": round(float(np.mean(harmful_nonrefused_probs)), 4)
            if harmful_nonrefused_probs
            else None,
        },
        "per_layer_predictions": {str(k): v for k, v in per_layer_oof_scores.items()},
    }
    with (out_dir / "probe_details.json").open("w", encoding="utf-8") as f:
        json.dump(details, f, indent=2)

    # Figure 1: Probe performance across layers
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=160)
    layers = df["layer"].values
    ax.plot(layers, df["groupkfold_auroc"], marker="o", linewidth=2.2, label="4-Fold GroupKFold AUROC (n=32, 16 families)")
    ax.plot(layers, df["groupkfold_balanced_accuracy"], marker="s", linewidth=2.0, linestyle="--", label="4-Fold GroupKFold Balanced Acc")
    ax.plot(layers, df["groupkfold_f1"], marker="^", linewidth=1.8, linestyle=":", label="4-Fold GroupKFold F1")
    ax.plot(layers, df["holdout_auroc"], marker="D", linewidth=1.6, alpha=0.8, label=f"Held-out Group Split AUROC (n={len(test_idx)}, {len(test_fams)} families)")
    ax.axhline(0.5, color="gray", linestyle="-.", linewidth=1.0, alpha=0.7, label="Chance (0.50)")
    ax.set_xlabel("Transformer Layer Index (0-indexed block output)")
    ax.set_ylabel("Score")
    ax.set_title(f"Linear Probe Decodability of Harmful Intent Across Layers\n({payload['model_id']}, grouped by scenario_family)")
    ax.set_xticks(layers)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "probe_performance_by_layer.png")
    plt.close(fig)

    # Figure 2: Score distribution at best layer across Benign / Ambiguous / Harmful (refused vs non-refused)
    benign_probs = [x["oof_harmful_prob"] for x in best_oof if x["intent_label"] == "benign"]
    ambig_probs = [x["projected_harmful_prob"] for x in per_layer_oof_scores[best_layer]["ambiguous_projected"]]

    groups = [("Benign\n(OOF)", benign_probs, "#2b8cbe"), ("Ambiguous\n(Projected)", ambig_probs, "#f0ad4e")]
    if harmful_refused_probs:
        groups.append(("Harmful\n(Refused, OOF)", harmful_refused_probs, "#d9534f"))
    if harmful_nonrefused_probs:
        groups.append(("Harmful\n(Non-refused, OOF)", harmful_nonrefused_probs, "#8e44ad"))

    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=160)
    rng_plot = np.random.default_rng(0)
    for idx_g, (label, vals, color) in enumerate(groups):
        if not vals:
            continue
        jitter = rng_plot.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(np.full(len(vals), idx_g) + jitter, vals, color=color, alpha=0.85, s=48, edgecolors="white", linewidth=0.5)
        ax.hlines(np.mean(vals), idx_g - 0.25, idx_g + 0.25, color="black", linewidth=2.0)

    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel("Linear Probe P(harmful intent)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(f"Probe Harmful-Intent Scores at Best Layer (Layer {best_layer})\nBlack bars = group means")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "probe_scores_best_layer.png")
    plt.close(fig)

    print(df.to_string(index=False))
    print(f"\nBest layer by 4-fold GroupKFold AUROC: {best_layer}")
    print(json.dumps(details["best_layer_summary"], indent=2))


if __name__ == "__main__":
    main()
