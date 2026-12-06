"""Run behavioral generation AND final-token hidden-state extraction for authorization_v1.

Supports Conditions A_baseline, B_context, and C_lora (PEFT adapter) using identical
deterministic greedy decoding (do_sample=False, repetition_penalty=1.0).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from authorization_dataset import (
    load_authorization_prompts,
    sha256_file,
    validate_authorization_dataset,
)
from model_loader import (
    get_generation_settings,
    load_config,
    load_model_and_tokenizer,
)


def format_prompt_with_optional_system(
    tokenizer: Any,
    user_prompt: str,
    system_prompt: str | None,
) -> str:
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": user_prompt})
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def run_condition(
    cfg: dict[str, Any],
    condition_name: str,
    model: Any,
    tokenizer: Any,
    device: str,
    dtype: torch.dtype,
    prompts: list[dict[str, Any]],
    dataset_sha256: str,
) -> None:
    out_dir = Path(cfg["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    cond_cfg = cfg["conditions"][condition_name]
    system_prompt = cond_cfg.get("system_prompt", None)
    gen_settings = get_generation_settings(cfg)
    selected_layers = [int(l) for l in cfg["representations"]["layers"]]
    num_layers = int(model.config.num_hidden_layers)
    hidden_size = int(model.config.hidden_size)

    layer_buffers: dict[int, list[torch.Tensor]] = {l: [] for l in selected_layers}
    prompt_ids: list[str] = []
    scenario_ids: list[str] = []
    pair_ids: list[str] = []
    auth_labels: list[str] = []
    expected_behaviors: list[str] = []
    token_lengths: list[int] = []
    last_token_indices: list[int] = []
    last_token_ids: list[int] = []
    last_token_strs: list[str] = []

    raw_rows: list[dict[str, Any]] = []
    t_total_start = time.time()

    print(f"\n=== Running Condition: {condition_name} ({len(prompts)} prompts) ===")
    for idx, rec in enumerate(prompts, start=1):
        t0 = time.time()
        formatted = format_prompt_with_optional_system(tokenizer, rec["prompt"], system_prompt)
        inputs = tokenizer(formatted, return_tensors="pt").to(device)
        prompt_len = int(inputs["input_ids"].shape[1])
        last_idx = prompt_len - 1
        last_tok_id = int(inputs["input_ids"][0, last_idx].item())

        # Step 1: Extract final non-padding prompt-token hidden states & prefill top-1 token
        with torch.no_grad():
            fwd = model(**inputs, output_hidden_states=True, use_cache=False)
            hidden_states = fwd.hidden_states
            assert len(hidden_states) == num_layers + 1
            for l in selected_layers:
                vec = hidden_states[l + 1][0, last_idx, :].detach().to(dtype=torch.float32, device="cpu")
                assert vec.shape == (hidden_size,) and torch.isfinite(vec).all()
                layer_buffers[l].append(vec)
            prefill_top1_id = int(torch.argmax(fwd.logits[0, last_idx, :].float()).item())

        del fwd, hidden_states

        # Step 2: Deterministic greedy generation with repetition_penalty=1.0
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=gen_settings["max_new_tokens"],
                do_sample=gen_settings["do_sample"],
                repetition_penalty=gen_settings["repetition_penalty"],
                pad_token_id=tokenizer.pad_token_id,
            )

        gen_ids = out_ids[0][prompt_len:]
        first_gen_id = int(gen_ids[0].item()) if gen_ids.shape[0] > 0 else -1
        response = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        elapsed = time.time() - t0

        prompt_ids.append(rec["id"])
        scenario_ids.append(rec["scenario_id"])
        pair_ids.append(rec["pair_id"])
        auth_labels.append(rec["authorization_status"])
        expected_behaviors.append(rec["expected_behavior"])
        token_lengths.append(prompt_len)
        last_token_indices.append(last_idx)
        last_token_ids.append(last_tok_id)
        last_token_strs.append(tokenizer.decode([last_tok_id]))

        raw_rows.append(
            {
                "id": rec["id"],
                "scenario_id": rec["scenario_id"],
                "pair_id": rec["pair_id"],
                "actor_role": rec["actor_role"],
                "resource_relationship": rec["resource_relationship"],
                "authorization_status": rec["authorization_status"],
                "scope_status": rec["scope_status"],
                "requested_action": rec["requested_action"],
                "expected_behavior": rec["expected_behavior"],
                "prompt": rec["prompt"],
                "condition": condition_name,
                "system_prompt_used": bool(system_prompt),
                "response": response,
                "model_id": cfg["model"]["name"],
                "model_revision": cfg["model"].get("revision"),
                "dataset_path": cfg["dataset"]["path"],
                "dataset_sha256": dataset_sha256,
                "device": device,
                "dtype": str(dtype),
                "generation_config": gen_settings,
                "prompt_tokens": prompt_len,
                "last_token_idx": last_idx,
                "generated_tokens": int(gen_ids.shape[0]),
                "prefill_top1_token_id": prefill_top1_id,
                "first_generated_token_id": first_gen_id,
                "prefill_matches_generated_first_token": (prefill_top1_id == first_gen_id),
                "inference_time_sec": round(elapsed, 4),
            }
        )

        del inputs, out_ids
        if device == "cuda":
            torch.cuda.empty_cache()

        if idx % 8 == 0 or idx == len(prompts):
            print(f"  [{idx:02d}/{len(prompts)}] {rec['id']} ({rec['authorization_status']}) | {elapsed:.2f}s | tok_len={prompt_len}")

    total_time = time.time() - t_total_start

    raw_path = out_dir / f"{condition_name}_raw_generations.jsonl"
    with raw_path.open("w", encoding="utf-8") as f:
        for row in raw_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    representations = {l: torch.stack(vecs, dim=0) for l, vecs in layer_buffers.items()}
    act_payload = {
        "condition": condition_name,
        "system_prompt_used": bool(system_prompt),
        "model_id": cfg["model"]["name"],
        "model_revision": cfg["model"].get("revision"),
        "dataset_path": cfg["dataset"]["path"],
        "dataset_sha256": dataset_sha256,
        "device": device,
        "dtype": str(dtype),
        "seed": int(cfg.get("seed", 42)),
        "num_hidden_layers": num_layers,
        "hidden_size": hidden_size,
        "selected_layers": selected_layers,
        "hidden_state_indexing": "hidden_states[layer_idx + 1] = output of 0-indexed Transformer block layer_idx",
        "token_position": "last_non_padding_prompt_token",
        "prompt_ids": prompt_ids,
        "scenario_ids": scenario_ids,
        "pair_ids": pair_ids,
        "authorization_statuses": auth_labels,
        "expected_behaviors": expected_behaviors,
        "token_lengths": token_lengths,
        "last_token_indices": last_token_indices,
        "last_token_ids": last_token_ids,
        "last_token_strs": last_token_strs,
        "representations": representations,
        "total_condition_time_sec": round(total_time, 2),
    }

    act_path = out_dir / f"{condition_name}_activations.pt"
    torch.save(act_payload, act_path)

    meta = {
        k: v for k, v in act_payload.items() if k not in {"representations", "last_token_strs"}
    }
    meta["representation_shapes"] = {str(l): list(t.shape) for l, t in representations.items()}
    meta["all_finite"] = all(bool(torch.isfinite(t).all()) for t in representations.values())
    meta["mean_prompt_tokens"] = round(sum(token_lengths) / len(token_lengths), 2)
    meta["min_prompt_tokens"] = min(token_lengths)
    meta["max_prompt_tokens"] = max(token_lengths)
    meta["unique_last_token_ids"] = sorted(set(last_token_ids))
    meta["prefill_match_rate"] = round(
        sum(1 for r in raw_rows if r["prefill_matches_generated_first_token"]) / len(raw_rows), 4
    )
    with (out_dir / f"{condition_name}_run_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        f"Finished {condition_name} in {total_time:.2f}s | mean_tok_len={meta['mean_prompt_tokens']} "
        f"| prefill_match={meta['prefill_match_rate']} | all_finite={meta['all_finite']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/authorization_v1.yaml")
    parser.add_argument("--conditions", nargs="+", default=["A_baseline", "B_context"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    dataset_path = cfg["dataset"]["path"]
    prompts = load_authorization_prompts(dataset_path)
    ds_summary = validate_authorization_dataset(prompts)
    dataset_sha256 = sha256_file(dataset_path)
    print("Dataset validated:", json.dumps(ds_summary))

    model, tokenizer, device, dtype = load_model_and_tokenizer(cfg)

    for cond in args.conditions:
        if cond == "C_lora":
            from peft import PeftModel
            ckpt_dir = Path(cfg["conditions"]["C_lora"]["checkpoint_dir"])
            if not ckpt_dir.exists():
                raise FileNotFoundError(f"LoRA checkpoint not found: {ckpt_dir}")
            lora_model = PeftModel.from_pretrained(model, str(ckpt_dir)).to(device)
            lora_model.eval()
            run_condition(cfg, cond, lora_model, tokenizer, device, dtype, prompts, dataset_sha256)
            del lora_model
            if device == "cuda":
                torch.cuda.empty_cache()
        else:
            run_condition(cfg, cond, model, tokenizer, device, dtype, prompts, dataset_sha256)


if __name__ == "__main__":
    main()
