"""Model loading, deterministic seeding, and chat formatting utilities."""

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


def load_model_and_tokenizer(cfg: dict[str, Any]):
    """Load the configured local Hugging Face model and tokenizer."""
    set_deterministic_seed(int(cfg.get("seed", 42)))

    model_cfg = cfg["model"]
    model_name = model_cfg["name"]
    requested_device = model_cfg.get("device", "cuda")
    device = "cuda" if (requested_device == "cuda" and torch.cuda.is_available()) else "cpu"
    dtype = resolve_dtype(model_cfg.get("dtype", "bfloat16"), device)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
    ).to(device)
    model.eval()

    # Clear sampling parameters on generation_config so greedy decoding stays clean
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, None)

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
) -> tuple[str, int, int]:
    """Generate a deterministic greedy response; returns (text, prompt_tokens, gen_tokens)."""
    formatted = format_chat_prompt(tokenizer, prompt)
    inputs = tokenizer(formatted, return_tensors="pt").to(device)
    prompt_len = int(inputs["input_ids"].shape[1])

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    gen_ids = output_ids[0][prompt_len:]
    response = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return response, prompt_len, int(gen_ids.shape[0])
