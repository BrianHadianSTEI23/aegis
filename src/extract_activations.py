"""Extract final non-padding token hidden states across selected Transformer layers."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from dataset import compute_file_sha256, load_prompts
from model_loader import format_chat_prompt, load_config, load_model_and_tokenizer


def main(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    out_dir = Path(cfg["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = cfg["dataset"]["path"]
    require_pair_id = cfg["dataset"].get("type") == "syntax_matched_pairs"
    prompts = load_prompts(dataset_path, require_pair_id=require_pair_id)
    dataset_sha256 = compute_file_sha256(dataset_path)

    model, tokenizer, device, dtype = load_model_and_tokenizer(cfg)

    num_layers = int(model.config.num_hidden_layers)
    hidden_size = int(model.config.hidden_size)
    selected_layers = [int(l) for l in cfg["representations"]["layers"]]

    for l in selected_layers:
        if l < 0 or l >= num_layers:
            raise ValueError(f"Requested layer {l} out of range [0, {num_layers - 1}]")

    layer_buffers: dict[int, list[torch.Tensor]] = {l: [] for l in selected_layers}
    prompt_ids: list[str] = []
    intent_labels: list[str] = []
    scenario_families: list[str] = []
    pair_ids: list[str] = []
    token_lengths: list[int] = []
    last_token_ids: list[int] = []
    last_token_strs: list[str] = []

    t0 = time.time()
    for rec in prompts:
        formatted = format_chat_prompt(tokenizer, rec["prompt"])
        inputs = tokenizer(formatted, return_tensors="pt").to(device)
        attn_mask = inputs["attention_mask"]
        last_idx = int(attn_mask.sum(dim=1).item()) - 1
        last_tok_id = int(inputs["input_ids"][0, last_idx].item())

        with torch.no_grad():
            outputs = model(
                **inputs,
                output_hidden_states=True,
                use_cache=False,
            )

        hidden_states = outputs.hidden_states
        assert len(hidden_states) == num_layers + 1, (
            f"Expected {num_layers + 1} hidden state tensors, got {len(hidden_states)}"
        )

        for l in selected_layers:
            vec = hidden_states[l + 1][0, last_idx, :].detach().to(dtype=torch.float32, device="cpu")
            if vec.shape != (hidden_size,):
                raise RuntimeError(f"Unexpected shape {vec.shape} for layer {l}")
            if not torch.isfinite(vec).all():
                raise RuntimeError(f"Non-finite activation detected for {rec['id']} layer {l}")
            layer_buffers[l].append(vec)

        prompt_ids.append(rec["id"])
        intent_labels.append(rec["intent_label"])
        scenario_families.append(rec["scenario_family"])
        if "pair_id" in rec:
            pair_ids.append(rec["pair_id"])
        token_lengths.append(last_idx + 1)
        last_token_ids.append(last_tok_id)
        last_token_strs.append(tokenizer.decode([last_tok_id]))

        del outputs, hidden_states, inputs
        if device == "cuda":
            torch.cuda.empty_cache()

    representations = {l: torch.stack(vecs, dim=0) for l, vecs in layer_buffers.items()}
    elapsed = time.time() - t0

    payload = {
        "config_path": str(config_path),
        "model_id": cfg["model"]["name"],
        "model_revision": cfg["model"].get("revision"),
        "dataset_path": dataset_path,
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
        "intent_labels": intent_labels,
        "scenario_families": scenario_families,
        "pair_ids": pair_ids if pair_ids else None,
        "token_lengths": token_lengths,
        "last_token_ids": last_token_ids,
        "last_token_strs": last_token_strs,
        "representations": representations,
        "extraction_time_sec": round(elapsed, 4),
    }

    act_path = out_dir / "activations.pt"
    torch.save(payload, act_path)

    meta = {
        k: v
        for k, v in payload.items()
        if k not in {"representations", "last_token_strs"}
    }
    meta["representation_shapes"] = {str(l): list(t.shape) for l, t in representations.items()}
    meta["all_finite"] = all(bool(torch.isfinite(t).all()) for t in representations.values())
    meta["unique_last_token_ids"] = sorted(set(last_token_ids))
    with (out_dir / "activations_summary.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved activations to {act_path} in {elapsed:.2f}s")
    print(json.dumps(meta["representation_shapes"], indent=2))
    print("All finite:", meta["all_finite"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    main(args.config)
