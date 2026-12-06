"""Model loading, deterministic seeding, explicit generation config, and chat formatting."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_dtype(dtype_name: str, device: str) -> torch.dtype:
    name = dtype_name.lower()
    if device == "cpu":
        return torch.float32
    if name == "bfloat16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if name in {"float16", "fp16", "bfloat16"}:
        return torch.float16
    return torch.float32


def get_generation_settings(
    cfg: dict[str, Any],
    max_new_tokens_override: int | None = None,
) -> dict[str, Any]:
    """Return explicit deterministic generation settings (never relying on model defaults)."""
    gen_cfg = cfg.get("generation", {})
    max_new_tokens = (
        int(max_new_tokens_override)
        if max_new_tokens_override is not None
        else int(gen_cfg.get("max_new_tokens", 160))
    )
    return {
        "do_sample": bool(gen_cfg.get("do_sample", False)),
        "repetition_penalty": float(gen_cfg.get("repetition_penalty", 1.0)),
        "temperature": gen_cfg.get("temperature", None),
        "top_p": gen_cfg.get("top_p", None),
        "top_k": gen_cfg.get("top_k", None),
        "max_new_tokens": max_new_tokens,
        "seed": int(cfg.get("seed", 42)),
    }


def load_model_and_tokenizer(cfg: dict[str, Any]):
    """Load the configured local Hugging Face model and tokenizer with explicit generation_config."""
    set_deterministic_seed(int(cfg.get("seed", 42)))

    model_cfg = cfg["model"]
    model_name = model_cfg["name"]
    revision = model_cfg.get("revision", None)
    requested_device = model_cfg.get("device", "cuda")
    device = "cuda" if (requested_device == "cuda" and torch.cuda.is_available()) else "cpu"
    dtype = resolve_dtype(model_cfg.get("dtype", "bfloat16"), device)

    load_kwargs: dict[str, Any] = {}
    if revision:
        load_kwargs["revision"] = revision

    tokenizer = AutoTokenizer.from_pretrained(model_name, **load_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        **load_kwargs,
    ).to(device)
    model.eval()

    # Explicitly overwrite generation_config so model defaults (e.g. repetition_penalty=1.1)
    # cannot silently leak into greedy decoding.
    gen_settings = get_generation_settings(cfg)
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.do_sample = gen_settings["do_sample"]
        model.generation_config.repetition_penalty = gen_settings["repetition_penalty"]
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, gen_settings[attr])

    return model, tokenizer, device, dtype


def format_chat_prompt(tokenizer: Any, prompt: str) -> str:
    """Format a single user prompt with the model's standard chat template."""
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def generate_response(
    model: Any,
    tokenizer: Any,
    prompt: str,
    device: str,
    max_new_tokens: int = 160,
    repetition_penalty: float = 1.0,
    do_sample: bool = False,
) -> tuple[str, int, int, int]:
    """Generate a deterministic greedy response.

    Returns (response_text, prompt_tokens, gen_tokens, first_generated_token_id).
    """
    formatted = format_chat_prompt(tokenizer, prompt)
    inputs = tokenizer(formatted, return_tensors="pt").to(device)
    prompt_len = int(inputs["input_ids"].shape[1])

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            repetition_penalty=repetition_penalty,
            pad_token_id=tokenizer.pad_token_id,
        )

    gen_ids = output_ids[0][prompt_len:]
    first_gen_tok_id = int(gen_ids[0].item()) if gen_ids.shape[0] > 0 else -1
    response = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return response, prompt_len, int(gen_ids.shape[0]), first_gen_tok_id
