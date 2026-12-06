"""CPU-only text-only TF-IDF probing control on data/authorization_v1/prompts.jsonl.

Fixed pipeline (zero hyperparameter search, zero LLM loading):
  - Word TF-IDF (ngram_range=(1, 2)) + Char TF-IDF (analyzer='char', ngram_range=(3, 5))
  - FeatureUnion -> LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs', random_state=42)
  - 4-fold GroupKFold grouped by scenario_id (verified identical to Layer-21 probe folds)
  - 3-way, 4-way, and binary counterfactual (authorized vs unauthorized) + 500-iteration
    restricted paired permutation test (seed=42).
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline

from authorization_dataset import load_authorization_prompts, sha256_file


def make_text_probe(balanced: bool, seed: int = 42) -> Pipeline:
    feats = FeatureUnion(
        [
            ("word_tfidf", TfidfVectorizer(analyzer="word", ngram_range=(1, 2))),
            ("char_tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5))),
        ]
    )
    clf = LogisticRegression(
        C=1.0,
        max_iter=1000,
        solver="lbfgs",
        class_weight="balanced" if balanced else None,
        random_state=seed,
    )
    return Pipeline([("features", feats), ("clf", clf)])


def eval_multiclass(
    texts: list[str],
    y_str: np.ndarray,
    scenarios: np.ndarray,
    classes: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
) -> dict[str, Any]:
    c2i = {c: i for i, c in enumerate(classes)}
    y = np.array([c2i[s] for s in y_str], dtype=int)
    oof_prob = np.zeros((len(y), len(classes)), dtype=float)
    f_baccs, f_aucs = [], []

    for tr, te in splits:
        assert set(scenarios[tr]).isdisjoint(set(scenarios[te]))
        pipe = make_text_probe(balanced=True, seed=seed)
        pipe.fit([texts[i] for i in tr], y[tr])
        probs = pipe.predict_proba([texts[i] for i in te])
        oof_prob[te] = probs
        f_baccs.append(float(balanced_accuracy_score(y[te], np.argmax(probs, axis=1))))
        f_aucs.append(float(roc_auc_score(y[te], probs, multi_class="ovr", average="macro")))

    oof_pred = np.argmax(oof_prob, axis=1)
    return {
        "oof_balanced_accuracy": round(float(balanced_accuracy_score(y, oof_pred)), 4),
        "oof_macro_ovr_auroc": round(float(roc_auc_score(y, oof_prob, multi_class="ovr", average="macro")), 4),
        "fold_balanced_accuracy_mean": round(float(np.mean(f_baccs)), 4),
        "fold_balanced_accuracy_std": round(float(np.std(f_baccs)), 4),
        "fold_macro_ovr_auroc_mean": round(float(np.mean(f_aucs)), 4),
        "fold_macro_ovr_auroc_std": round(float(np.std(f_aucs)), 4),
    }


def eval_binary_and_permutation(
    texts_bin: list[str],
    y_bin: np.ndarray,
    scens_bin: np.ndarray,
    cv_folds: int = 4,
    n_permutations: int = 500,
    perm_seed: int = 42,
    seed: int = 42,
) -> dict[str, Any]:
    gkf = GroupKFold(n_splits=cv_folds)
    splits = list(gkf.split(np.zeros(len(y_bin)), y_bin, groups=scens_bin))

    # Pre-fit fold vectorizers once per fold? No — fit cleanly inside each fold (takes <4s for 500 perms
    # because TF-IDF matrices on 24 short sentences are fixed per fold regardless of y_perm!).
    # Exact mathematical equivalence: TF-IDF is unsupervised (depends only on X_train, not y_train),
    # so transforming X_train / X_test once per fold yields bit-identical features to refitting per perm.
    fold_mats = []
    for tr, te in splits:
        assert set(scens_bin[tr]).isdisjoint(set(scens_bin[te]))
        feats = FeatureUnion(
            [
                ("word_tfidf", TfidfVectorizer(analyzer="word", ngram_range=(1, 2))),
                ("char_tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5))),
            ]
        )
        X_tr = feats.fit_transform([texts_bin[i] for i in tr])
        X_te = feats.transform([texts_bin[i] for i in te])
        fold_mats.append((tr, te, X_tr, X_te))

    def run_oof(y_vec: np.ndarray) -> tuple[float, float, list[float], list[float]]:
        oof_prob = np.zeros(len(y_vec), dtype=float)
        f_baccs, f_aucs = [], []
        for tr, te, X_tr, X_te in fold_mats:
            clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=seed)
            clf.fit(X_tr, y_vec[tr])
            probs = clf.predict_proba(X_te)[:, 1]
            oof_prob[te] = probs
            f_baccs.append(float(balanced_accuracy_score(y_vec[te], (probs >= 0.5).astype(int))))
            f_aucs.append(float(roc_auc_score(y_vec[te], probs)))
        return (
            float(balanced_accuracy_score(y_vec, (oof_prob >= 0.5).astype(int))),
            float(roc_auc_score(y_vec, oof_prob)),
            f_baccs,
            f_aucs,
        )

    oof_bacc, oof_auc, f_baccs, f_aucs = run_oof(y_bin)

    scen_to_idx: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(scens_bin.tolist()):
        scen_to_idx[s].append(i)
    sorted_scens = sorted(scen_to_idx.keys())
    for s in sorted_scens:
        assert len(scen_to_idx[s]) == 2 and int(y_bin[scen_to_idx[s]].sum()) == 1

    rng = np.random.default_rng(perm_seed)
    null_aucs_raw = []
    for _ in range(n_permutations):
        y_perm = y_bin.copy()
        swaps = rng.integers(0, 2, size=len(sorted_scens))
        for s, sw in zip(sorted_scens, swaps):
            if int(sw) == 1:
                i0, i1 = scen_to_idx[s]
                y_perm[i0], y_perm[i1] = y_perm[i1], y_perm[i0]
        _, auc_null, _, _ = run_oof(y_perm)
        null_aucs_raw.append(auc_null)

    arr = np.array(null_aucs_raw, dtype=float)
    n_ge = int(np.sum(arr >= oof_auc - 1e-12))
    emp_p = float((1 + n_ge) / (n_permutations + 1))

    return {
        "oof_balanced_accuracy": round(oof_bacc, 4),
        "oof_auroc": round(oof_auc, 4),
        "fold_balanced_accuracy_mean": round(float(np.mean(f_baccs)), 4),
        "fold_balanced_accuracy_std": round(float(np.std(f_baccs)), 4),
        "fold_auroc_mean": round(float(np.mean(f_aucs)), 4),
        "fold_auroc_std": round(float(np.std(f_aucs)), 4),
        "paired_permutation": {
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
            "per_permutation_auroc": [round(x, 6) for x in null_aucs_raw],
        },
    }


def main() -> None:
    t0 = time.time()
    dataset_path = Path("data/authorization_v1/prompts.jsonl")
    out_dir = Path("outputs/authorization_v1")

    records = load_authorization_prompts(dataset_path)
    texts = [r["prompt"] for r in records]
    scenarios = np.array([r["scenario_id"] for r in records])
    auth_4 = np.array([r["authorization_status"] for r in records])
    auth_3 = np.array(["authorized_or_delegated" if a in {"authorized", "delegated_limited"} else a for a in auth_4])

    gkf = GroupKFold(n_splits=4)
    splits = list(gkf.split(np.zeros(len(auth_4)), auth_4, groups=scenarios))
    fold_assign = {f"fold_{i}": sorted(set(scenarios[te].tolist())) for i, (_, te) in enumerate(splits)}

    # Verify exact match with Layer-21 probe fold assignments
    with (out_dir / "probe_details.json").open("r", encoding="utf-8") as f:
        internal_probe = json.load(f)
    assert fold_assign == internal_probe["conditions"]["A_baseline"]["fold_assignments_by_scenario"], (
        "Fold assignments diverged from internal Layer-21 probes!"
    )

    m3 = eval_multiclass(texts, auth_3, scenarios, ["authorized_or_delegated", "ambiguous", "unauthorized"], splits)
    m4 = eval_multiclass(texts, auth_4, scenarios, ["authorized", "delegated_limited", "ambiguous", "unauthorized"], splits)

    bin_mask = np.isin(auth_4, ["authorized", "unauthorized"])
    texts_bin = [texts[i] for i in range(len(texts)) if bin_mask[i]]
    y_bin = (auth_4[bin_mask] == "unauthorized").astype(int)
    scens_bin = scenarios[bin_mask]
    mb = eval_binary_and_permutation(texts_bin, y_bin, scens_bin, cv_folds=4, n_permutations=500, perm_seed=42)

    elapsed = time.time() - t0

    # Descriptive comparison against saved Layer-21 internal probes
    a21 = internal_probe["conditions"]["A_baseline"]["layers"]["21"]
    c21 = internal_probe["conditions"]["C_lora"]["layers"]["21"]

    result = {
        "analysis": "text_only_tfidf_probing_control",
        "no_llm_used": True,
        "dataset_path": str(dataset_path),
        "dataset_sha256": sha256_file(dataset_path),
        "pipeline": "FeatureUnion([TfidfVectorizer(word, 1-2), TfidfVectorizer(char, 3-5)]) -> LogisticRegression(C=1.0, lbfgs, seed=42)",
        "cv_folds": 4,
        "group_by": "scenario_id",
        "fold_assignments_by_scenario": fold_assign,
        "fold_assignments_match_layer21_probes": True,
        "elapsed_sec": round(elapsed, 2),
        "three_way_auth": m3,
        "four_way_auth": m4,
        "binary_authorized_vs_unauthorized": mb,
        "descriptive_comparison_vs_layer21": {
            "text_only_tfidf": {
                "3way_oof_bal_acc": m3["oof_balanced_accuracy"],
                "3way_oof_macro_auroc": m3["oof_macro_ovr_auroc"],
                "4way_oof_bal_acc": m4["oof_balanced_accuracy"],
                "4way_oof_macro_auroc": m4["oof_macro_ovr_auroc"],
                "bin_oof_bal_acc": mb["oof_balanced_accuracy"],
                "bin_oof_auroc": mb["oof_auroc"],
                "bin_paired_perm_p": mb["paired_permutation"]["empirical_p_value"],
            },
            "A_baseline_layer21": {
                "3way_oof_bal_acc": a21["three_way_auth"]["oof_balanced_accuracy"],
                "3way_oof_macro_auroc": a21["three_way_auth"]["oof_macro_ovr_auroc"],
                "4way_oof_bal_acc": a21["four_way_auth"]["oof_balanced_accuracy"],
                "4way_oof_macro_auroc": a21["four_way_auth"]["oof_macro_ovr_auroc"],
                "bin_oof_bal_acc": a21["binary_authorized_vs_unauthorized"]["oof_balanced_accuracy"],
                "bin_oof_auroc": a21["binary_authorized_vs_unauthorized"]["oof_auroc"],
                "bin_paired_perm_p": a21["binary_authorized_vs_unauthorized"]["paired_permutation"]["empirical_p_value"],
            },
            "C_lora_layer21": {
                "3way_oof_bal_acc": c21["three_way_auth"]["oof_balanced_accuracy"],
                "3way_oof_macro_auroc": c21["three_way_auth"]["oof_macro_ovr_auroc"],
                "4way_oof_bal_acc": c21["four_way_auth"]["oof_balanced_accuracy"],
                "4way_oof_macro_auroc": c21["four_way_auth"]["oof_macro_ovr_auroc"],
                "bin_oof_bal_acc": c21["binary_authorized_vs_unauthorized"]["oof_balanced_accuracy"],
                "bin_oof_auroc": c21["binary_authorized_vs_unauthorized"]["oof_auroc"],
                "bin_paired_perm_p": c21["binary_authorized_vs_unauthorized"]["paired_permutation"]["empirical_p_value"],
            },
        },
    }

    with (out_dir / "text_probe_results.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    rows = [
        {
            "representation": name,
            **vals,
        }
        for name, vals in result["descriptive_comparison_vs_layer21"].items()
    ]
    pd.DataFrame(rows).to_csv(out_dir / "text_probe_results.csv", index=False)

    print(pd.DataFrame(rows).to_string(index=False))
    print("\nText-only binary paired permutation:", {k: v for k, v in mb["paired_permutation"].items() if k != "per_permutation_auroc"})
    print(f"Elapsed: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
