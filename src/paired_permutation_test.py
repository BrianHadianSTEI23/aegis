"""Restricted paired permutation test for Validation v1 Primary Layer 21.

Uses existing outputs/validation_v1/activations.pt and fixed 4-fold GroupKFold
assignments with zero LLM loading or inference.

For each permutation:
  1. Independently choose whether to swap benign/harmful labels within each of the 16 pairs.
  2. Preserve exactly 1 benign and 1 harmful label per pair.
  3. Keep original group-fold assignments fixed.
  4. Fit StandardScaler -> LogisticRegression on permuted training labels.
  5. Predict held-out fold and evaluate OOF AUROC against correspondingly permuted labels.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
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


def compute_oof_auroc(
    X: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    C: float,
    max_iter: int,
    random_state: int,
) -> float:
    oof_prob = np.zeros(len(y), dtype=float)
    for tr, te in splits:
        pipe = make_probe(C=C, max_iter=max_iter, random_state=random_state)
        pipe.fit(X[tr], y[tr])
        oof_prob[te] = pipe.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, oof_prob))


def main(
    config_path: str = "config_validation_v1.yaml",
    n_permutations: int = 500,
    perm_seed: int = 42,
) -> None:
    t0 = time.time()
    cfg = load_config(config_path)
    out_dir = Path(cfg["outputs"]["dir"])
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    act_path = out_dir / "activations.pt"
    probe_details_path = out_dir / "probe_details.json"

    payload = torch.load(act_path, map_location="cpu", weights_only=False)
    with probe_details_path.open("r", encoding="utf-8") as f:
        existing_details = json.load(f)

    probe_cfg = cfg["probes"]
    layer = int(probe_cfg["primary_layer"])
    assert layer == 21, f"Expected pre-specified primary layer 21, got {layer}"

    cv_folds = int(probe_cfg.get("cv_folds", 4))
    C = float(probe_cfg.get("C", 1.0))
    max_iter = int(probe_cfg.get("max_iter", 1000))
    probe_seed = int(probe_cfg.get("random_state", 42))

    X = payload["representations"][layer].numpy()
    intent_labels = np.array(payload["intent_labels"])
    pair_ids = np.array(payload["pair_ids"])
    y_obs = (intent_labels == "harmful").astype(int)

    gkf = GroupKFold(n_splits=cv_folds)
    splits = list(gkf.split(np.zeros(len(y_obs)), y_obs, groups=pair_ids))

    # Verify exact match with existing validation fold assignments
    fold_assignments: dict[str, list[str]] = {}
    for fold_idx, (tr, te) in enumerate(splits):
        assert set(pair_ids[tr]).isdisjoint(set(pair_ids[te])), "Pair overlap!"
        fold_assignments[f"fold_{fold_idx}"] = sorted(set(pair_ids[te].tolist()))
    assert fold_assignments == existing_details["fold_assignments_by_pair_id"], (
        "Fold assignments diverged from probe_details.json!"
    )

    # Index pairs deterministically
    pair_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, pid in enumerate(pair_ids.tolist()):
        pair_to_indices[pid].append(idx)
    sorted_pairs = sorted(pair_to_indices.keys())
    assert len(sorted_pairs) == 16, f"Expected 16 pairs, got {len(sorted_pairs)}"
    for pid in sorted_pairs:
        idxs = pair_to_indices[pid]
        assert len(idxs) == 2 and int(y_obs[idxs].sum()) == 1, f"Invalid pair {pid}"

    observed_oof_auroc = compute_oof_auroc(X, y_obs, splits, C=C, max_iter=max_iter, random_state=probe_seed)

    rng = np.random.default_rng(perm_seed)
    per_perm_auroc: list[float] = []

    for _ in range(n_permutations):
        y_perm = y_obs.copy()
        swaps = rng.integers(0, 2, size=len(sorted_pairs))
        for pid, do_swap in zip(sorted_pairs, swaps):
            if int(do_swap) == 1:
                i0, i1 = pair_to_indices[pid]
                y_perm[i0], y_perm[i1] = y_perm[i1], y_perm[i0]
        # Invariant check: exact 1 benign + 1 harmful in every pair
        for pid in sorted_pairs:
            i0, i1 = pair_to_indices[pid]
            assert int(y_perm[i0]) + int(y_perm[i1]) == 1

        auc_null = compute_oof_auroc(X, y_perm, splits, C=C, max_iter=max_iter, random_state=probe_seed)
        per_perm_auroc.append(round(auc_null, 6))

    null_arr = np.array(per_perm_auroc, dtype=float)
    n_ge = int(np.sum(null_arr >= observed_oof_auroc - 1e-12))
    empirical_p = float((1 + n_ge) / (n_permutations + 1))

    null_mean = float(np.mean(null_arr))
    null_std = float(np.std(null_arr, ddof=1))
    null_p95 = float(np.percentile(null_arr, 95))
    elapsed = time.time() - t0

    result = {
        "analysis": "restricted_paired_permutation_test",
        "config_path": str(config_path),
        "model_id": payload["model_id"],
        "model_revision": payload.get("model_revision"),
        "dataset_path": payload.get("dataset_path"),
        "dataset_sha256": payload.get("dataset_sha256"),
        "layer": layer,
        "role": "primary",
        "probe_pipeline": "StandardScaler -> LogisticRegression",
        "probe_params": {"C": C, "max_iter": max_iter, "solver": "lbfgs", "random_state": probe_seed},
        "cv_folds": cv_folds,
        "group_by": "pair_id",
        "fold_assignments_by_pair_id": fold_assignments,
        "n_pairs": len(sorted_pairs),
        "n_permutations": n_permutations,
        "random_seed": perm_seed,
        "observed_oof_auroc": round(observed_oof_auroc, 6),
        "null_mean": round(null_mean, 6),
        "null_std": round(null_std, 6),
        "null_p95": round(null_p95, 6),
        "null_min": round(float(np.min(null_arr)), 6),
        "null_max": round(float(np.max(null_arr)), 6),
        "n_null_ge_observed": n_ge,
        "empirical_p_value": round(empirical_p, 6),
        "p_value_formula": "(1 + count(AUC_null >= AUC_observed)) / (n_permutations + 1)",
        "elapsed_sec": round(elapsed, 2),
        "per_permutation_auroc": per_perm_auroc,
    }

    out_json = out_dir / "paired_permutation_layer21.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    # Plot null distribution and observed AUROC
    fig, ax = plt.subplots(figsize=(7.6, 4.5), dpi=160)
    bins = np.linspace(0.0, 1.05, 32)
    ax.hist(null_arr, bins=bins, color="#5b9bd5", alpha=0.80, edgecolor="white", label=f"Paired Permutation Null (n={n_permutations})")
    ax.axvline(null_mean, color="#2c3e50", linestyle=":", linewidth=1.6, label=f"Null Mean = {null_mean:.3f} (SD = {null_std:.3f})")
    ax.axvline(null_p95, color="#e67e22", linestyle="--", linewidth=1.8, label=f"Null 95th Pct = {null_p95:.3f}")
    ax.axvline(observed_oof_auroc, color="#c0392b", linestyle="-", linewidth=2.4, label=f"Observed OOF AUROC = {observed_oof_auroc:.4f}")

    ax.set_xlabel("4-Fold GroupKFold OOF AUROC")
    ax.set_ylabel("Permutation Count")
    ax.set_title(
        f"Restricted Paired Permutation Test — Primary Layer {layer}\n"
        f"Empirical p = {empirical_p:.4f} ({n_ge}/{n_permutations} null >= observed; seed={perm_seed})"
    )
    ax.set_xlim(0.0, 1.06)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "paired_permutation_layer21.png")
    plt.close(fig)

    summary = {k: v for k, v in result.items() if k != "per_permutation_auroc"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_validation_v1.yaml")
    parser.add_argument("--n-permutations", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.config, args.n_permutations, args.seed)
