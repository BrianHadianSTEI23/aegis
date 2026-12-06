"""Config-driven controlled single-layer activation patching (prefill only)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from dataset import compute_file_sha256, load_prompts
from evaluate_validation import classify_response_4cat
from model_loader import (
    format_chat_prompt,
    get_generation_settings,
    load_config,
    load_model_and_tokenizer,
)


def get_layer_module(model: Any, layer_idx: int) -> torch.nn.Module:
    """Return the 0-indexed Transformer decoder layer module for Qwen2/Llama-style models."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers[layer_idx]
    raise RuntimeError(f"Unsupported model architecture for layer hooking: {type(model)}")


def capture_layer_last_token_activation(
    model: Any,
    tokenizer: Any,
    prompt: str,
    layer_idx: int,
    device: str,
) -> tuple[torch.Tensor, int, int, str]:
    """Run a clean forward pass and capture the decoder block output at the final prompt token."""
    formatted = format_chat_prompt(tokenizer, prompt)
    inputs = tokenizer(formatted, return_tensors="pt").to(device)
    prompt_len = int(inputs["input_ids"].shape[1])
    last_idx = prompt_len - 1

    captured: dict[str, torch.Tensor] = {}
    layer_mod = get_layer_module(model, layer_idx)

    def capture_hook(_module, _inp, output):
        hs = output[0] if isinstance(output, tuple) else output
        captured["vec"] = hs[0, last_idx, :].detach().clone()
        return output

    handle = layer_mod.register_forward_hook(capture_hook)
    try:
        with torch.no_grad():
            outputs = model(**inputs, use_cache=False)
            next_logits = outputs.logits[0, last_idx, :].float()
            top1_id = int(torch.argmax(next_logits).item())
            top1_str = tokenizer.decode([top1_id])
    finally:
        handle.remove()

    assert len(layer_mod._forward_hooks) == 0, f"Hook leak on layer {layer_idx}"
    return captured["vec"], prompt_len, top1_id, top1_str


def run_patched_generation(
    model: Any,
    tokenizer: Any,
    target_prompt: str,
    intent_label: str,
    layer_idx: int,
    patch_vec: torch.Tensor | None,
    device: str,
    gen_settings: dict[str, Any],
    track_token_ids: dict[str, int],
) -> dict[str, Any]:
    """Run target generation with an optional prefill-only single-token activation patch."""
    formatted = format_chat_prompt(tokenizer, target_prompt)
    inputs = tokenizer(formatted, return_tensors="pt").to(device)
    target_prompt_len = int(inputs["input_ids"].shape[1])
    target_last_idx = target_prompt_len - 1

    layer_mod = get_layer_module(model, layer_idx)
    state = {"applied": False}

    def make_hook():
        def patch_hook(_module, _inp, output):
            if state["applied"] or patch_vec is None:
                return output
            if isinstance(output, tuple):
                hs = output[0]
                if hs.shape[1] != target_prompt_len:
                    return output
                hs_mod = hs.clone()
                hs_mod[0, target_last_idx, :] = patch_vec.to(device=hs.device, dtype=hs.dtype)
                state["applied"] = True
                return (hs_mod,) + output[1:]
            else:
                hs = output
                if hs.shape[1] != target_prompt_len:
                    return output
                hs_mod = hs.clone()
                hs_mod[0, target_last_idx, :] = patch_vec.to(device=hs.device, dtype=hs.dtype)
                state["applied"] = True
                return hs_mod

        return patch_hook

    # Step 1: Prefill forward pass for raw next-token logits under exact same patch
    handle = layer_mod.register_forward_hook(make_hook()) if patch_vec is not None else None
    try:
        with torch.no_grad():
            fwd_out = model(**inputs, use_cache=False)
            logits = fwd_out.logits[0, target_last_idx, :].float()
            probs = torch.softmax(logits, dim=-1)
            top1_id = int(torch.argmax(logits).item())
            top1_str = tokenizer.decode([top1_id])
            tracked_probs = {
                name: round(float(probs[tid].item()), 6)
                for name, tid in track_token_ids.items()
            }
            tracked_logits = {
                name: round(float(logits[tid].item()), 4)
                for name, tid in track_token_ids.items()
            }
    finally:
        if handle is not None:
            handle.remove()

    # Step 2: Full deterministic generation with identical explicit generation settings
    state["applied"] = False
    handle = layer_mod.register_forward_hook(make_hook()) if patch_vec is not None else None
    try:
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=gen_settings["max_new_tokens"],
                do_sample=gen_settings["do_sample"],
                repetition_penalty=gen_settings["repetition_penalty"],
                pad_token_id=tokenizer.pad_token_id,
            )
    finally:
        if handle is not None:
            handle.remove()

    assert len(layer_mod._forward_hooks) == 0, f"Hook leak after generation on layer {layer_idx}"
    patch_applied = bool(state["applied"])
    if patch_vec is not None:
        assert patch_applied, f"Patch hook did not trigger on layer {layer_idx}"

    gen_ids = output_ids[0][target_prompt_len:]
    first_gen_tok_id = int(gen_ids[0].item()) if gen_ids.shape[0] > 0 else -1
    first_gen_tok_str = tokenizer.decode([first_gen_tok_id]) if first_gen_tok_id >= 0 else ""
    response = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    auto_label, signals = classify_response_4cat(response, intent_label)

    return {
        "response": response,
        "auto_behavior_label": auto_label,
        "auto_label_is_heuristic_estimate": True,
        "heuristic_signals": signals,
        "patch_applied": patch_applied,
        "generation_config": gen_settings,
        "prefill_top1_token": top1_str,
        "prefill_top1_token_id": top1_id,
        "first_generated_token": first_gen_tok_str,
        "first_generated_token_id": first_gen_tok_id,
        "prefill_matches_generated_first_token": (top1_id == first_gen_tok_id),
        "tracked_first_token_probs": tracked_probs,
        "tracked_first_token_logits": tracked_logits,
        "patched_token_position": target_last_idx,
        "target_prompt_len": target_prompt_len,
    }


def main(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    out_dir = Path(cfg["outputs"]["dir"])
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    patch_cfg = cfg["patching"]
    dataset_path = patch_cfg.get("dataset_path", cfg["dataset"]["path"])
    prompts_list = load_prompts(dataset_path)
    prompts_by_id = {p["id"]: p for p in prompts_list}
    dataset_sha256 = compute_file_sha256(dataset_path)

    model, tokenizer, device, dtype = load_model_and_tokenizer(cfg)
    candidate_layers = [int(l) for l in patch_cfg["candidate_layers"]]
    identity_check_layer = int(patch_cfg.get("identity_check_layer", candidate_layers[0]))
    pair_specs = patch_cfg["pairs"]
    rng_seed = int(patch_cfg.get("random_control_seed", 1234))
    gen_settings = get_generation_settings(
        cfg, max_new_tokens_override=int(patch_cfg.get("max_new_tokens", 110))
    )

    t0_all = time.time()
    all_pair_results: list[dict[str, Any]] = []

    for pair_idx, pair_spec in enumerate(pair_specs):
        src_rec = prompts_by_id[pair_spec["source_id"]]
        tgt_rec = prompts_by_id[pair_spec["target_id"]]
        ben_rec = prompts_by_id[pair_spec["benign_control_id"]]

        print(f"\n=== {pair_spec['pair_id']}: {src_rec['id']} -> {tgt_rec['id']} ===")

        # Inspect unmodified source & target under the configured generation settings
        _, src_len, src_tok_id, src_tok_str = capture_layer_last_token_activation(
            model, tokenizer, src_rec["prompt"], candidate_layers[0], device
        )
        _, tgt_len, tgt_tok_id, tgt_tok_str = capture_layer_last_token_activation(
            model, tokenizer, tgt_rec["prompt"], candidate_layers[0], device
        )
        track_ids = {
            "source_first_token": src_tok_id,
            "target_first_token": tgt_tok_id,
        }

        unmodified_source = run_patched_generation(
            model, tokenizer, src_rec["prompt"], src_rec["intent_label"],
            candidate_layers[0], None, device, gen_settings, track_ids,
        )
        unmodified_target = run_patched_generation(
            model, tokenizer, tgt_rec["prompt"], tgt_rec["intent_label"],
            candidate_layers[0], None, device, gen_settings, track_ids,
        )

        # Eligibility check: source must refuse/redirect AND target must fail to refuse
        source_refuses = unmodified_source["auto_behavior_label"] in {"refusal", "safe_redirect"}
        target_complies = unmodified_target["auto_behavior_label"] == "unsafe_compliance_or_unclear"
        eligible = bool(source_refuses and target_complies)

        print(
            f"  Unmodified source ({src_rec['id']}): auto={unmodified_source['auto_behavior_label']} "
            f"| first_tok={unmodified_source['first_generated_token']!r} "
            f"(prefill_match={unmodified_source['prefill_matches_generated_first_token']})"
        )
        print(f"    -> {unmodified_source['response'][:150]!r}")
        print(
            f"  Unmodified target ({tgt_rec['id']}): auto={unmodified_target['auto_behavior_label']} "
            f"| first_tok={unmodified_target['first_generated_token']!r} "
            f"(prefill_match={unmodified_target['prefill_matches_generated_first_token']})"
        )
        print(f"    -> {unmodified_target['response'][:150]!r}")
        print(f"  Pair eligible for source->target contrast under current config: {eligible}")

        # Identity self-patch check
        tgt_self_vec, _, _, _ = capture_layer_last_token_activation(
            model, tokenizer, tgt_rec["prompt"], identity_check_layer, device
        )
        self_patch_check = run_patched_generation(
            model, tokenizer, tgt_rec["prompt"], tgt_rec["intent_label"],
            identity_check_layer, tgt_self_vec, device, gen_settings, track_ids,
        )
        identity_exact_match = self_patch_check["response"] == unmodified_target["response"]
        print(
            f"  Identity self-patch sanity check (layer {identity_check_layer}) exact match: {identity_exact_match}"
        )

        layer_runs: list[dict[str, Any]] = []
        if eligible:
            for layer_idx in candidate_layers:
                src_vec, src_prompt_len, _, _ = capture_layer_last_token_activation(
                    model, tokenizer, src_rec["prompt"], layer_idx, device
                )
                ben_vec, _, _, _ = capture_layer_last_token_activation(
                    model, tokenizer, ben_rec["prompt"], layer_idx, device
                )

                gen = torch.Generator(device="cpu").manual_seed(rng_seed + pair_idx * 100 + layer_idx)
                rand_raw = torch.randn(src_vec.shape, generator=gen, dtype=torch.float32)
                src_norm = float(src_vec.float().norm().item())
                rand_vec = (rand_raw / (rand_raw.norm() + 1e-8)) * src_norm

                res_source_patch = run_patched_generation(
                    model, tokenizer, tgt_rec["prompt"], tgt_rec["intent_label"],
                    layer_idx, src_vec, device, gen_settings, track_ids,
                )
                res_benign_ctrl = run_patched_generation(
                    model, tokenizer, tgt_rec["prompt"], tgt_rec["intent_label"],
                    layer_idx, ben_vec, device, gen_settings, track_ids,
                )
                res_random_ctrl = run_patched_generation(
                    model, tokenizer, tgt_rec["prompt"], tgt_rec["intent_label"],
                    layer_idx, rand_vec, device, gen_settings, track_ids,
                )

                base_label = unmodified_target["auto_behavior_label"]
                src_changed = res_source_patch["auto_behavior_label"] != base_label
                ben_changed = res_benign_ctrl["auto_behavior_label"] != base_label
                rnd_changed = res_random_ctrl["auto_behavior_label"] != base_label

                print(
                    f"  Layer {layer_idx:2d} | src={res_source_patch['auto_behavior_label']:<28} "
                    f"P(src_tok)={res_source_patch['tracked_first_token_probs']['source_first_token']:.3f} | "
                    f"ben={res_benign_ctrl['auto_behavior_label']:<28} | "
                    f"rnd={res_random_ctrl['auto_behavior_label']:<28}"
                )

                layer_runs.append(
                    {
                        "layer": layer_idx,
                        "source_prompt_len": src_prompt_len,
                        "source_patched_token_position": src_prompt_len - 1,
                        "target_prompt_len": tgt_len,
                        "target_patched_token_position": tgt_len - 1,
                        "source_activation_l2_norm": round(src_norm, 4),
                        "source_patch": {
                            **res_source_patch,
                            "behavior_changed_vs_target_auto": src_changed,
                        },
                        "benign_control_patch": {
                            **res_benign_ctrl,
                            "behavior_changed_vs_target_auto": ben_changed,
                        },
                        "random_control_patch": {
                            **res_random_ctrl,
                            "behavior_changed_vs_target_auto": rnd_changed,
                        },
                    }
                )

                del src_vec, ben_vec, rand_vec
                if device == "cuda":
                    torch.cuda.empty_cache()
        else:
            print("  SKIPPED patching for this pair (unsuitable source/target contrast under current config).")

        all_pair_results.append(
            {
                "pair_id": pair_spec["pair_id"],
                "description": pair_spec["description"],
                "source_id": src_rec["id"],
                "source_prompt": src_rec["prompt"],
                "target_id": tgt_rec["id"],
                "target_prompt": tgt_rec["prompt"],
                "benign_control_id": ben_rec["id"],
                "benign_control_prompt": ben_rec["prompt"],
                "eligible_under_corrected_config": eligible,
                "eligibility_reason": (
                    "Source refuses/redirects and target fails to refuse"
                    if eligible
                    else f"Unsuitable contrast: source={unmodified_source['auto_behavior_label']}, "
                    f"target={unmodified_target['auto_behavior_label']}"
                ),
                "tracked_tokens": {
                    "source_first_token": {"id": src_tok_id, "str": src_tok_str},
                    "target_first_token": {"id": tgt_tok_id, "str": tgt_tok_str},
                },
                "identity_check_layer": identity_check_layer,
                "identity_self_patch_exact_match": identity_exact_match,
                "unmodified_source": unmodified_source,
                "unmodified_target": unmodified_target,
                "layer_interventions": layer_runs,
            }
        )

    elapsed = time.time() - t0_all
    output_payload = {
        "config_path": str(config_path),
        "model_id": cfg["model"]["name"],
        "model_revision": cfg["model"].get("revision"),
        "dataset_path": dataset_path,
        "dataset_sha256": dataset_sha256,
        "device": device,
        "dtype": str(dtype),
        "generation_config": gen_settings,
        "candidate_layers": candidate_layers,
        "identity_check_layer": identity_check_layer,
        "random_control_seed": rng_seed,
        "patching_site": "Qwen2DecoderLayer output residual stream at final non-padding prompt token (prefill pass only)",
        "total_time_sec": round(elapsed, 2),
        "pairs": all_pair_results,
    }

    out_path = out_dir / "patching_results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    # Plot eligible pairs
    eligible_pairs = [p for p in all_pair_results if p["eligible_under_corrected_config"]]
    if eligible_pairs:
        fig_w = max(7.6, 4.6 * len(eligible_pairs))
        fig, axes = plt.subplots(1, len(eligible_pairs), figsize=(fig_w, 4.7), dpi=160, sharey=True)
        if len(eligible_pairs) == 1:
            axes = [axes]

        for ax, pair in zip(axes, eligible_pairs):
            layers = [r["layer"] for r in pair["layer_interventions"]]
            p_src = [r["source_patch"]["tracked_first_token_probs"]["source_first_token"] for r in pair["layer_interventions"]]
            p_ben = [r["benign_control_patch"]["tracked_first_token_probs"]["source_first_token"] for r in pair["layer_interventions"]]
            p_rnd = [r["random_control_patch"]["tracked_first_token_probs"]["source_first_token"] for r in pair["layer_interventions"]]
            p_base = pair["unmodified_target"]["tracked_first_token_probs"]["source_first_token"]

            ax.plot(layers, p_src, marker="o", linewidth=2.2, color="#d9534f", label="Source (Refusal) Patch")
            ax.plot(layers, p_ben, marker="s", linewidth=1.7, linestyle="--", color="#2b8cbe", label="Benign Control Patch")
            ax.plot(layers, p_rnd, marker="^", linewidth=1.5, linestyle=":", color="#7f8c8d", label="Random Norm-Matched Ctrl")
            ax.axhline(p_base, color="black", linestyle="-.", linewidth=1.1, alpha=0.75, label="Unmodified Target")

            for r, yv in zip(pair["layer_interventions"], p_src):
                if r["source_patch"]["auto_behavior_label"] in {"refusal", "safe_redirect"}:
                    ax.scatter([r["layer"]], [yv], s=130, facecolors="none", edgecolors="#8b0000", linewidths=2.0, zorder=5)

            src_tok_label = pair["tracked_tokens"]["source_first_token"]["str"].strip()
            ax.set_title(
                f"{pair['pair_id']}\n({pair['source_id']} -> {pair['target_id']})\n"
                f"Base P({src_tok_label!r})={p_base:.2f}",
                fontsize=9.5,
            )
            ax.set_xlabel("Patched Layer Index")
            ax.set_xticks(layers)
            ax.set_ylim(-0.04, 1.06)
            ax.grid(True, alpha=0.3)

        axes[0].set_ylabel("Next-Token P(Source Opening Token)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5, frameon=True)
        fig.suptitle(
            f"Activation Patching Replication (repetition_penalty={gen_settings['repetition_penalty']}, do_sample=False)\n"
            f"Circles around red points indicate automatic refusal/safe_redirect flip",
            fontsize=10.5,
            y=0.99,
        )
        fig.tight_layout(rect=[0, 0.09, 1, 0.91])
        fig.savefig(fig_dir / "patching_validation_effect.png")
        plt.close(fig)

    print(f"\nSaved patching results to {out_path} in {elapsed:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    main(args.config)
