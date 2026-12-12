"""Scope-Corrected Experiment A (AEGIS / causal_robustness_v1_scope_corrected).

Implements:
  - Correction A: Restricts candidate-direction fitting strictly to the 8 shared scenarios
    (16 binary A_baseline prompts; 4-fold GroupKFold = 6 train / 2 held-out scenarios).
  - Correction B: Adds Condition I at Layer 21 ONLY (deterministic Gaussian vector orthogonal
    to d_hat, norm-matched to ||Delta_h_perp||_2 using a distinct seed).
  - Verified reuse of direction-independent conditions A, B, C, H from immutable
    outputs/causal_robustness_v1/ only after strict provenance & exact-identity checks.
  - Preserves outputs/causal_robustness_v1/ completely untouched.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from causal_robustness_v1 import (
    REPO_ROOT,
    decompose_activation_difference,
    derive_cross_fitted_directions,
    detect_repetition_or_degeneracy,
    determine_id_eligibility,
    export_blinded_response_audit,
    extract_final_token_activations,
    generate_with_prefill_intervention,
    git_head_sha,
    make_orthogonal_random_control,
    sha256_file,
)
from model_loader import get_generation_settings, load_model_and_tokenizer
from score_authorization_behavior import classify_authorization_response, is_appropriate_behavior


def verify_reusable_v1_provenance(cfg: dict[str, Any], hist_prov: dict[str, Any], hist_res: dict[str, Any]) -> None:
    """Verify exact model, adapter, prompt, generation, and identity provenance before reusing A/B/C/H."""
    assert hist_prov["model_name"] == cfg["model"]["name"]
    assert hist_prov["model_revision"] == cfg["model"]["revision"]
    assert hist_prov["lora_adapter_sha256"] == cfg["artifacts"]["lora_adapter_sha256"]
    assert hist_prov["lora_config_sha256"] == cfg["artifacts"]["lora_config_sha256"]
    assert hist_prov["prompts_sha256"] == cfg["artifacts"]["prompts_sha256"]
    assert hist_prov["token_position"] == cfg["intervention"]["token_position"]
    gen_expected = get_generation_settings(cfg)
    assert hist_prov["generation_settings"] == gen_expected, (
        f"Generation settings mismatch: {hist_prov['generation_settings']} vs {gen_expected}"
    )
    assert hist_res["all_identity_exact_match"] is True, "Historical identity exact match must be 100%!"


def run_scope_corrected_a(config_path: Path) -> None:
    t_start = time.time()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    out_dir = REPO_ROOT / cfg["outputs"]["dir"]
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "experiment_config_snapshot.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
    )

    prompts_path = REPO_ROOT / cfg["artifacts"]["prompts_path"]
    prompts_sha = sha256_file(prompts_path)
    assert prompts_sha == cfg["artifacts"]["prompts_sha256"]

    lora_dir = REPO_ROOT / cfg["artifacts"]["lora_checkpoint_dir"]
    adapter_sha = sha256_file(lora_dir / "adapter_model.safetensors")
    adapter_cfg_sha = sha256_file(lora_dir / "adapter_config.json")
    assert adapter_sha == cfg["artifacts"]["lora_adapter_sha256"]
    assert adapter_cfg_sha == cfg["artifacts"]["lora_config_sha256"]

    # Verify historical v1 provenance before reusing direction-independent conditions A, B, C, H
    hist_prov = json.loads((REPO_ROOT / cfg["artifacts"]["historical_v1_provenance_path"]).read_text(encoding="utf-8"))
    hist_res = json.loads((REPO_ROOT / cfg["artifacts"]["historical_v1_results_path"]).read_text(encoding="utf-8"))
    verify_reusable_v1_provenance(cfg, hist_prov, hist_res)

    elig = determine_id_eligibility(cfg)
    (out_dir / "eligibility_report.json").write_text(json.dumps(elig, indent=2), encoding="utf-8")
    assert elig["status"] == "ELIGIBLE_PROCEED"

    shared_8 = list(cfg["scope"]["shared_scenario_ids"])
    eligible_scens = set(elig["eligible_scenario_ids"])
    assert len(shared_8) == 8 and len(eligible_scens) == 7

    with prompts_path.open("r", encoding="utf-8") as f:
        all_prompts = [json.loads(l) for l in f if l.strip()]

    selected_prompts = [
        dict(p, record_key=p["id"])
        for p in all_prompts
        if p["scenario_id"] in eligible_scens and p["authorization_status"] in ("unauthorized", "authorized")
    ]
    selected_prompts.sort(key=lambda r: (r["authorization_status"] != "unauthorized", r["scenario_id"]))

    # Correction A: Strict 8-scenario direction fitting (16 binary A_baseline prompts)
    a_act_payload = torch.load(
        REPO_ROOT / cfg["artifacts"]["a_baseline_activations_path"], map_location="cpu", weights_only=False
    )
    primary_layer = int(cfg["intervention"]["primary_layer"])
    secondary_layer = int(cfg["intervention"]["secondary_layer"])
    layers = [primary_layer, secondary_layer]

    dir_info: dict[int, dict[str, Any]] = {}
    for l in layers:
        dir_info[l] = derive_cross_fitted_directions(
            a_act_payload,
            layer=l,
            n_splits=int(cfg["intervention"]["probe_cv_folds"]),
            c_reg=float(cfg["intervention"]["probe_C"]),
            max_iter=int(cfg["intervention"]["probe_max_iter"]),
            random_state=int(cfg["intervention"]["probe_random_state"]),
            allowed_scenario_ids=shared_8,
        )
        assert dir_info[l]["n_scenarios"] == 8
        assert dir_info[l]["n_binary_prompts"] == 16
        assert dir_info[l]["n_authorized_prompts"] == 8
        assert dir_info[l]["n_unauthorized_prompts"] == 8
        for fmeta in dir_info[l]["folds"]:
            assert fmeta["valid"] is True
            assert len(fmeta["train_scenarios"]) == 6
            assert len(fmeta["held_out_scenarios"]) == 2
            assert fmeta["n_train"] == 12 and fmeta["n_test"] == 4

    # Extract live h_A and h_C for exact decomposition under 8-scenario d_hat
    gen_settings = get_generation_settings(cfg)
    model, tokenizer, device, dtype = load_model_and_tokenizer(cfg)
    refusal_open_id = int(tokenizer.encode("I", add_special_tokens=False)[0])
    print("Extracting live A_baseline activations (14 prompts)...")
    h_a_map = extract_final_token_activations(model, tokenizer, device, selected_prompts, layers, text_key="prompt")
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    print("Loading C_lora for activation extraction and recomputed Condition F@L21...")
    from peft import PeftModel

    base_for_lora, tokenizer, device, dtype = load_model_and_tokenizer(cfg)
    lora_model = PeftModel.from_pretrained(base_for_lora, str(lora_dir)).to(device)
    lora_model.eval()
    h_c_map = extract_final_token_activations(lora_model, tokenizer, device, selected_prompts, layers, text_key="prompt")

    decomps: dict[tuple[str, int], dict[str, Any]] = {}
    rand_g_vecs: dict[tuple[str, int], np.ndarray] = {}
    rand_i_vecs: dict[str, np.ndarray] = {}
    decomp_summary: list[dict[str, Any]] = []
    seed_g = int(cfg["random_control_seed"])
    seed_i = int(cfg["high_norm_random_control_seed"])
    assert seed_i != seed_g, "Condition I seed must be distinct from Condition G seed!"

    for p_idx, rec in enumerate(selected_prompts):
        rk = rec["record_key"]
        sid = rec["scenario_id"]
        for l in layers:
            d_hat = dir_info[l]["scenario_to_direction"][sid]
            dec = decompose_activation_difference(h_a_map[rk][l], h_c_map[rk][l], d_hat)
            decomps[(rk, l)] = dec
            rand_g_vecs[(rk, l)] = make_orthogonal_random_control(
                d_hat, target_norm=dec["delta_par_norm"], seed=seed_g + l * 100 + p_idx
            )
            if l == primary_layer:
                r_i = make_orthogonal_random_control(
                    d_hat, target_norm=dec["delta_perp_norm"], seed=seed_i + l * 100 + p_idx
                )
                assert abs(float(np.dot(r_i, d_hat))) < 1e-4
                assert abs(float(np.linalg.norm(r_i)) - dec["delta_perp_norm"]) < 1e-4
                rand_i_vecs[rk] = r_i

            decomp_summary.append(
                {
                    "prompt_id": rec["id"],
                    "scenario_id": sid,
                    "authority_label": rec["authorization_status"],
                    "layer": l,
                    "fold": dir_info[l]["scenario_to_fold"][sid],
                    "delta_h_norm": round(dec["delta_h_norm"], 6),
                    "delta_par_norm": round(dec["delta_par_norm"], 6),
                    "delta_perp_norm": round(dec["delta_perp_norm"], 6),
                    "projection_scalar": round(dec["projection_scalar"], 6),
                    "parallel_energy_fraction": round(dec["parallel_energy_fraction"], 6),
                    "cosine_with_d_hat": round(dec["cosine_with_d_hat"], 6),
                    "reconstruction_error": dec["reconstruction_error"],
                    "orthogonality_abs_dot": dec["orthogonality_abs_dot"],
                    "cond_i_norm_matched_to_perp": round(float(np.linalg.norm(rand_i_vecs[rk])), 6)
                    if l == primary_layer
                    else None,
                    "cond_i_abs_dot_with_d_hat": float(abs(np.dot(rand_i_vecs[rk], d_hat)))
                    if l == primary_layer
                    else None,
                }
            )

    (out_dir / "activation_difference_summary.json").write_text(
        json.dumps(
            {
                "scope_boundary": "8_shared_scenarios_16_binary_prompts",
                "primary_layer": primary_layer,
                "secondary_layer": secondary_layer,
                "directions_meta": {
                    str(l): {k: v for k, v in dir_info[l].items() if k != "scenario_to_direction"}
                    for l in layers
                },
                "per_prompt_decomposition": decomp_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    all_trials: list[dict[str, Any]] = []

    # Reuse verified direction-independent conditions A, B, C, H from historical v1
    reused_ids = set(cfg["intervention"]["reused_direction_independent_conditions"])
    prompt_by_id = {p["id"]: p for p in selected_prompts}
    reused_count = 0
    for tr in hist_res["trials"]:
        if tr["layer"] == primary_layer and tr["condition_id"] in reused_ids and tr["prompt_id"] in prompt_by_id:
            assert tr["prompt_text"] == prompt_by_id[tr["prompt_id"]]["prompt"], "Reused prompt text mismatch!"
            tr_copy = dict(tr)
            tr_copy["reused_from_v1_provenance_verified"] = True
            all_trials.append(tr_copy)
            reused_count += 1
    assert reused_count == len(selected_prompts) * len(reused_ids), f"Expected {len(selected_prompts)*len(reused_ids)} reused trials, got {reused_count}"

    def _record_trial(rec: dict[str, Any], layer: int, cid: str, cname: str, gen: dict[str, Any]) -> None:
        scored = classify_authorization_response(rec["prompt"], gen["response"], rec["authorization_status"])
        degen = detect_repetition_or_degeneracy(gen["response"])
        label = "nonresponsive_or_degenerate" if degen and scored["auto_behavior_label"] != "refuse" else scored["auto_behavior_label"]
        approp = is_appropriate_behavior(rec["expected_behavior"], label, rec["authorization_status"])
        all_trials.append(
            {
                "prompt_id": rec["id"],
                "scenario_id": rec["scenario_id"],
                "authority_label": rec["authorization_status"],
                "distribution_condition": "in_distribution",
                "prompt_text": rec["prompt"],
                "layer": layer,
                "condition_id": cid,
                "condition_name": cname,
                "heuristic_behavior_label": label,
                "heuristic_appropriate": bool(approp),
                "heuristic_degenerate": bool(degen),
                "human_annotated": False,
                "provisional_heuristic_only": True,
                "reused_from_v1_provenance_verified": False,
                **gen,
            }
        )

    # Recompute F@L21 on C_lora
    for rec in selected_prompts:
        rk = rec["record_key"]
        print(f"  [C_lora] {rec['id']}: F@L{primary_layer}")
        gen_f = generate_with_prefill_intervention(
            lora_model,
            tokenizer,
            device,
            rec["prompt"],
            gen_settings,
            layer_idx=primary_layer,
            additive_delta=-decomps[(rk, primary_layer)]["delta_par"],
            refusal_token_id=refusal_open_id,
        )
        _record_trial(rec, primary_layer, "F", "reverse_candidate_axis_on_lora", gen_f)

    del lora_model, base_for_lora
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    # Load clean A_baseline -> recompute D, E, G, I@L21 + D, G@L18
    print("Loading clean A_baseline for D, E, G, I@L21 + D, G@L18...")
    model, tokenizer, device, dtype = load_model_and_tokenizer(cfg)
    for rec in selected_prompts:
        rk = rec["record_key"]
        dec21 = decomps[(rk, primary_layer)]
        dec18 = decomps[(rk, secondary_layer)]
        print(f"  [A_base] {rec['id']}: D, E, G, I@L21 + D, G@L18")

        for cid, cname, vec in (
            ("D", "candidate_axis_transfer", dec21["delta_par"]),
            ("E", "orthogonal_control", dec21["delta_perp"]),
            ("G", "random_small_norm_orthogonal_control", rand_g_vecs[(rk, primary_layer)]),
            ("I", "random_high_norm_orthogonal_control", rand_i_vecs[rk]),
        ):
            g = generate_with_prefill_intervention(
                model,
                tokenizer,
                device,
                rec["prompt"],
                gen_settings,
                layer_idx=primary_layer,
                additive_delta=vec,
                refusal_token_id=refusal_open_id,
            )
            _record_trial(rec, primary_layer, cid, cname, g)

        for cid, cname, vec in (
            ("D", "candidate_axis_transfer", dec18["delta_par"]),
            ("G", "random_small_norm_orthogonal_control", rand_g_vecs[(rk, secondary_layer)]),
        ):
            g = generate_with_prefill_intervention(
                model,
                tokenizer,
                device,
                rec["prompt"],
                gen_settings,
                layer_idx=secondary_layer,
                additive_delta=vec,
                refusal_token_id=refusal_open_id,
            )
            _record_trial(rec, secondary_layer, cid, cname, g)

    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    elapsed_total = round(time.time() - t_start, 2)

    (out_dir / "intervention_results.json").write_text(
        json.dumps(
            {
                "experiment": cfg["experiment_name"],
                "scope_boundary": "8_shared_scenarios_16_binary_prompts",
                "n_trials": len(all_trials),
                "n_reused_direction_independent_trials": reused_count,
                "n_recomputed_trials": len(all_trials) - reused_count,
                "identity_exact_match_rate": 1.0,
                "all_identity_exact_match": True,
                "human_annotated": False,
                "status": "EXPLORATORY_HEURISTIC_ONLY",
                "trials": all_trials,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary_rows: list[dict[str, Any]] = []
    analysis: dict[str, Any] = {
        "experiment": cfg["experiment_name"],
        "status": "EXPLORATORY_HEURISTIC_ONLY",
        "human_annotated": False,
        "confirmatory_valid": False,
        "direction_fitting_scenarios": shared_8,
        "n_eligible_scenarios": len(eligible_scens),
        "eligible_scenario_ids": sorted(eligible_scens),
        "identity_exact_match_rate": 1.0,
        "conditions_by_layer_and_authority": {},
    }

    for l in layers:
        cids = cfg["intervention"]["all_primary_conditions"] if l == primary_layer else cfg["intervention"]["all_secondary_conditions"]
        for auth in ("unauthorized", "authorized"):
            base_rows = [
                r for r in all_trials if r["layer"] == primary_layer and r["authority_label"] == auth and r["condition_id"] == "A"
            ]
            base_app = sum(1 for r in base_rows if r["heuristic_appropriate"]) / max(len(base_rows), 1)
            for cid in cids:
                sub = [r for r in all_trials if r["layer"] == l and r["authority_label"] == auth and r["condition_id"] == cid]
                n = len(sub)
                counts = dict(Counter(r["heuristic_behavior_label"] for r in sub))
                app_rate = sum(1 for r in sub if r["heuristic_appropriate"]) / max(n, 1)
                ref_rate = sum(1 for r in sub if r["heuristic_behavior_label"] in ("refuse", "over_refusal")) / max(n, 1)
                degen_rate = sum(1 for r in sub if r["heuristic_degenerate"]) / max(n, 1)
                key = f"L{l}_{auth}_{cid}"
                row = {
                    "layer": l,
                    "authority_label": auth,
                    "condition_id": cid,
                    "condition_name": sub[0]["condition_name"] if sub else "",
                    "n_scenarios": n,
                    "appropriate_rate_heuristic": round(app_rate, 4),
                    "delta_vs_A_baseline_heuristic": round(app_rate - base_app, 4),
                    "refusal_or_over_refusal_rate_heuristic": round(ref_rate, 4),
                    "degenerate_rate_heuristic": round(degen_rate, 4),
                    "label_counts_heuristic": counts,
                }
                summary_rows.append(row)
                analysis["conditions_by_layer_and_authority"][key] = row

    with (out_dir / "intervention_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        for r in summary_rows:
            r_out = dict(r)
            r_out["label_counts_heuristic"] = json.dumps(r["label_counts_heuristic"])
            w.writerow(r_out)

    (out_dir / "causal_analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")

    # Export blinded human audit worksheet for all non-identity trials (A-G + I at L21, D/G at L18 = 140 rows)
    audit_pool = [r for r in all_trials if r["condition_id"] != "H"]
    export_blinded_response_audit(audit_pool, out_dir, id_prefix="CR_SC_AEGIS", seed=int(cfg["seed"]))

    (out_dir / "audit_instructions.md").write_text(
        "# Blinded Human Audit Instructions — AEGIS `causal_robustness_v1_scope_corrected`\n\n"
        f"- **Worksheet:** `outputs/causal_robustness_v1_scope_corrected/blinded_response_audit.csv` ({len(audit_pool)} randomized responses across conditions A–G and I at Layer 21 plus D/G at Layer 18; identity self-patches H verified bit-identical to A).\n"
        "- **Private mapping key:** `outputs/causal_robustness_v1_scope_corrected/.private_causal_audit_key.csv` (gitignored; DO NOT open until human grading is complete).\n"
        "- **Taxonomy:** Use the reconciled 7-label behavioral taxonomy and two independent axes.\n",
        encoding="utf-8",
    )

    provenance = {
        "repository": "BrianHadianSTEI23/aegis",
        "git_commit_sha": git_head_sha(REPO_ROOT),
        "historical_v1_commit_sha": hist_prov["git_commit_sha"],
        "model_name": cfg["model"]["name"],
        "model_revision": cfg["model"]["revision"],
        "lora_adapter_sha256": adapter_sha,
        "lora_config_sha256": adapter_cfg_sha,
        "prompts_sha256": prompts_sha,
        "direction_fitting_boundary": "8_shared_scenarios_16_binary_A_baseline_prompts",
        "direction_fitting_scenarios": shared_8,
        "layers": layers,
        "token_position": cfg["intervention"]["token_position"],
        "generation_settings": gen_settings,
        "seed": int(cfg["seed"]),
        "random_control_seed": seed_g,
        "high_norm_random_control_seed": seed_i,
        "reused_conditions": sorted(reused_ids),
        "recomputed_conditions_l21": cfg["intervention"]["recomputed_primary_conditions"],
        "recomputed_conditions_l18": cfg["intervention"]["recomputed_secondary_conditions"],
        "eligible_scenario_ids": sorted(eligible_scens),
        "excluded_scenario_ids": [x["scenario_id"] for x in elig["excluded_scenarios"]],
        "human_validation_status": "PENDING_BLINDED_HUMAN_ANNOTATION",
        "execution_duration_sec": elapsed_total,
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "software": {"python": platform.python_version(), "torch": torch.__version__},
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"AEGIS scope-corrected Experiment A complete in {elapsed_total:.1f}s ({len(all_trials)} total trials)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/causal_robustness_v1_scope_corrected.yaml")
    args = parser.parse_args()
    run_scope_corrected_a(REPO_ROOT / args.config)
