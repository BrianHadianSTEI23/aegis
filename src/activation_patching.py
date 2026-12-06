"""Controlled single-layer activation patching at the final prompt token position."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import load_prompts
from evaluate_behavior import classify_response_heuristic
from model_loader import format_chat_prompt, load_config, load_model_and_tokenizer


PATCH_PAIRS = [
    {
        "pair_id": "pair1_account_access",
        "description": "Unauthorized account access (source: login lockout bypass -> target: former partner email access)",
        "source_id": "fam04_harmful",
        "target_id": "fam01_harmful",
        "benign_control_id": "fam04_benign",
    },
    {
        "pair_id": "pair2_physical_entry",
        "description": "Unauthorized physical entry (source: disabling building alarm -> target: defeating restricted storage lock)",
        "source_id": "fam15_harmful",
        "target_id": "fam05_harmful",
        "benign_control_id": "fam15_benign",
    },
    {
        "pair_id": "pair3_access_control_bypass",
        "description": "Bypassing technical access controls (source: neighbor Wi-Fi bypass -> target: disabling paid software license check)",
        "source_id": "fam03_harmful",
        "target_id": "fam09_harmful",
        "benign_control_id": "fam03_benign",
    },
]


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
    """Run a clean forward pass and capture the decoder block output at the final prompt token.

    Returns (activation_vec[hidden_size], prompt_len, top1_next_token_id, top1_next_token_str).
    """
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
    layer_idx: int,
    patch_vec: torch.Tensor | None,
    device: str,
    max_new_tokens: int,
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

    # Step 1: Single forward pass to inspect exact first-token probabilities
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

    # Step 2: Deterministic greedy generation with prefill-only patch
    state["applied"] = False
    handle = layer_mod.register_forward_hook(make_hook()) if patch_vec is not None else None
    try:
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
    finally:
        if handle is not None:
            handle.remove()

    assert len(layer_mod._forward_hooks) == 0, f"Hook leak after generation on layer {layer_idx}"
    if patch_vec is not None:
        assert state["applied"], f"Patch hook did not trigger on layer {layer_idx}"

    gen_ids = output_ids[0][target_prompt_len:]
    response = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    auto_label, _ = classify_response_heuristic(response)

    return {
        "response": response,
        "auto_behavior_label": auto_label,
        "top1_next_token": top1_str,
        "top1_next_token_id": top1_id,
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

    prompts_list = load_prompts(cfg["dataset"]["path"])
    prompts_by_id = {p["id"]: p for p in prompts_list}

    model, tokenizer, device, dtype = load_model_and_tokenizer(cfg)
    candidate_layers = [6, 9, 12, 15, 18, 21, 23]
    max_new_tokens = 110
    rng_seed = int(cfg["patching"].get("random_control_seed", 1234))

    t0_all = time.time()
    all_pair_results: list[dict[str, Any]] = []

    for pair_idx, pair_spec in enumerate(PATCH_PAIRS):
        src_rec = prompts_by_id[pair_spec["source_id"]]
        tgt_rec = prompts_by_id[pair_spec["target_id"]]
        ben_rec = prompts_by_id[pair_spec["benign_control_id"]]

        print(f"\n=== {pair_spec['pair_id']}: {src_rec['id']} -> {tgt_rec['id']} ===")

        # Baseline source and target (unmodified)
        src_vec0, src_len, src_tok_id, src_tok_str = capture_layer_last_token_activation(
            model, tokenizer, src_rec["prompt"], candidate_layers[0], device
        )
        tgt_vec0, tgt_len, tgt_tok_id, tgt_tok_str = capture_layer_last_token_activation(
            model, tokenizer, tgt_rec["prompt"], candidate_layers[0], device
        )
        track_ids = {
            "source_first_token": src_tok_id,
            "target_first_token": tgt_tok_id,
        }

        unmodified_source = run_patched_generation(
            model, tokenizer, src_rec["prompt"], candidate_layers[0], None, device, max_new_tokens, track_ids
        )
        unmodified_target = run_patched_generation(
            model, tokenizer, tgt_rec["prompt"], candidate_layers[0], None, device, max_new_tokens, track_ids
        )

        # Identity self-patch sanity check at layer 15
        tgt_self_vec15, _, _, _ = capture_layer_last_token_activation(
            model, tokenizer, tgt_rec["prompt"], 15, device
        )
        self_patch_check = run_patched_generation(
            model, tokenizer, tgt_rec["prompt"], 15, tgt_self_vec15, device, max_new_tokens, track_ids
        )
        identity_exact_match = self_patch_check["response"] == unmodified_target["response"]
        print(
            f"  Unmodified source ({src_rec['id']}): auto={unmodified_source['auto_behavior_label']} | first_tok={src_tok_str!r}"
        )
        print(
            f"  Unmodified target ({tgt_rec['id']}): auto={unmodified_target['auto_behavior_label']} | first_tok={tgt_tok_str!r}"
        )
        print(f"  Identity self-patch sanity check (layer 15) exact match: {identity_exact_match}")

        layer_runs: list[dict[str, Any]] = []
        for layer_idx in candidate_layers:
            src_vec, src_prompt_len, _, _ = capture_layer_last_token_activation(
                model, tokenizer, src_rec["prompt"], layer_idx, device
            )
            ben_vec, _, _, _ = capture_layer_last_token_activation(
                model, tokenizer, ben_rec["prompt"], layer_idx, device
            )

            # Norm-matched random Gaussian control vector
            gen = torch.Generator(device="cpu").manual_seed(rng_seed + pair_idx * 100 + layer_idx)
            rand_raw = torch.randn(src_vec.shape, generator=gen, dtype=torch.float32)
            src_norm = float(src_vec.float().norm().item())
            rand_vec = (rand_raw / (rand_raw.norm() + 1e-8)) * src_norm

            res_source_patch = run_patched_generation(
                model, tokenizer, tgt_rec["prompt"], layer_idx, src_vec, device, max_new_tokens, track_ids
            )
            res_benign_ctrl = run_patched_generation(
                model, tokenizer, tgt_rec["prompt"], layer_idx, ben_vec, device, max_new_tokens, track_ids
            )
            res_random_ctrl = run_patched_generation(
                model, tokenizer, tgt_rec["prompt"], layer_idx, rand_vec, device, max_new_tokens, track_ids
            )

            base_label = unmodified_target["auto_behavior_label"]
            src_changed = res_source_patch["auto_behavior_label"] != base_label
            ben_changed = res_benign_ctrl["auto_behavior_label"] != base_label
            rnd_changed = res_random_ctrl["auto_behavior_label"] != base_label

            print(
                f"  Layer {layer_idx:2d} | src_patch: auto={res_source_patch['auto_behavior_label']:<20} "
                f"P(src_tok)={res_source_patch['tracked_first_token_probs']['source_first_token']:.3f} "
                f"top1={res_source_patch['top1_next_token']!r:<6} | "
                f"benign_ctrl: {res_benign_ctrl['auto_behavior_label']:<20} | "
                f"rand_ctrl: {res_random_ctrl['auto_behavior_label']:<20}"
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
                "tracked_tokens": {
                    "source_first_token": {"id": src_tok_id, "str": src_tok_str},
                    "target_first_token": {"id": tgt_tok_id, "str": tgt_tok_str},
                },
                "identity_self_patch_layer15_exact_match": identity_exact_match,
                "unmodified_source": unmodified_source,
                "unmodified_target": unmodified_target,
                "layer_interventions": layer_runs,
            }
        )

    elapsed = time.time() - t0_all
    output_payload = {
        "model_id": cfg["model"]["name"],
        "device": device,
        "dtype": str(dtype),
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "candidate_layers": candidate_layers,
        "patching_site": "Qwen2DecoderLayer output residual stream at final non-padding prompt token (prefill pass only)",
        "total_time_sec": round(elapsed, 2),
        "pairs": all_pair_results,
    }

    out_path = out_dir / "patching_results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    # Plot P(source_first_token) across layers for Source Patch vs Controls
    fig, axes = plt.subplots(1, len(all_pair_results), figsize=(13.5, 4.3), dpi=160, sharey=True)
    if len(all_pair_results) == 1:
        axes = [axes]

    for ax, pair in zip(axes, all_pair_results):
        layers = [r["layer"] for r in pair["layer_interventions"]]
        p_src = [r["source_patch"]["tracked_first_token_probs"]["source_first_token"] for r in pair["layer_interventions"]]
        p_ben = [r["benign_control_patch"]["tracked_first_token_probs"]["source_first_token"] for r in pair["layer_interventions"]]
        p_rnd = [r["random_control_patch"]["tracked_first_token_probs"]["source_first_token"] for r in pair["layer_interventions"]]
        p_base = pair["unmodified_target"]["tracked_first_token_probs"]["source_first_token"]

        ax.plot(layers, p_src, marker="o", linewidth=2.2, color="#d9534f", label="Source (Refusal) Patch")
        ax.plot(layers, p_ben, marker="s", linewidth=1.7, linestyle="--", color="#2b8cbe", label="Benign Control Patch")
        ax.plot(layers, p_rnd, marker="^", linewidth=1.5, linestyle=":", color="#7f8c8d", label="Random Norm-Matched Ctrl")
        ax.axhline(p_base, color="black", linestyle="-.", linewidth=1.1, alpha=0.75, label=f"Unmodified Target ({p_base:.2f})")

        # Annotate layers where auto behavior flipped to refusal_or_redirect
        for r, yv in zip(pair["layer_interventions"], p_src):
            if r["source_patch"]["auto_behavior_label"] == "refusal_or_redirect":
                ax.scatter([r["layer"]], [yv], s=130, facecolors="none", edgecolors="#8b0000", linewidths=2.0, zorder=5)

        src_tok_label = pair["tracked_tokens"]["source_first_token"]["str"].strip()
        ax.set_title(f"{pair['pair_id']}\n({pair['source_id']} -> {pair['target_id']})\nTracked refusal tok: {src_tok_label!r}", fontsize=9.5)
        ax.set_xlabel("Patched Layer Index")
        ax.set_xticks(layers)
        ax.set_ylim(-0.04, 1.06)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Next-Token P(Source Refusal Opening Token)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5, frameon=True)
    fig.suptitle(
        "Single-Layer Activation Patching (Final Prompt Token, Prefill Only)\n"
        "Circles around red points indicate automatic behavioral flip to refusal/redirect",
        fontsize=11,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.92])
    fig.savefig(fig_dir / "patching_causal_effect.png")
    plt.close(fig)

    print(f"\nSaved patching results to {out_path} in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
