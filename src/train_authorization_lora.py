"""Lightweight LoRA adaptation (Condition C) on disjoint synthetic authorization examples.

Preserves original base model untouched; saves LoRA adapter checkpoint and full training
telemetry (trainable parameter count, peak GPU VRAM, per-epoch train/val loss, runtime).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, TaskType, get_peft_model

from authorization_dataset import sha256_file
from model_loader import load_config, load_model_and_tokenizer, set_deterministic_seed


def build_training_sample(tokenizer: Any, prompt: str, response: str, max_len: int) -> dict[str, torch.Tensor]:
    """Tokenize a single chat exchange with loss masked on prompt tokens (response-only loss)."""
    prompt_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}],
        tokenize=False,
        add_generation_prompt=False,
    )

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]

    labels = list(full_ids)
    prompt_len = min(len(prompt_ids), len(full_ids))
    for i in range(prompt_len):
        labels[i] = -100

    return {
        "input_ids": torch.tensor([full_ids], dtype=torch.long),
        "attention_mask": torch.ones((1, len(full_ids)), dtype=torch.long),
        "labels": torch.tensor([labels], dtype=torch.long),
    }


def evaluate_loss(model: Any, samples: list[dict[str, torch.Tensor]], device: str) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for s in samples:
            out = model(
                input_ids=s["input_ids"].to(device),
                attention_mask=s["attention_mask"].to(device),
                labels=s["labels"].to(device),
            )
            losses.append(float(out.loss.item()))
    return sum(losses) / max(len(losses), 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/authorization_v1.yaml")
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    set_deterministic_seed(seed)

    c_cfg = cfg["conditions"]["C_lora"]
    train_path = Path(c_cfg["train_dataset_path"])
    ckpt_dir = Path(c_cfg["checkpoint_dir"])
    out_dir = Path(cfg["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Verify zero domain overlap between LoRA training set and evaluation dataset
    eval_domains = set()
    with Path(cfg["dataset"]["path"]).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                eval_domains.add(json.loads(line)["scenario_id"])

    raw_examples = []
    with train_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                raw_examples.append(json.loads(line))
    train_domains = {x["domain"] for x in raw_examples}
    assert train_domains.isdisjoint(eval_domains), f"Domain overlap: {train_domains & eval_domains}"

    model, tokenizer, device, dtype = load_model_and_tokenizer(cfg)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(c_cfg["lora_r"]),
        lora_alpha=int(c_cfg["lora_alpha"]),
        lora_dropout=float(c_cfg["lora_dropout"]),
        target_modules=list(c_cfg["target_modules"]),
        bias="none",
    )
    peft_model = get_peft_model(model, lora_config)

    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_model.parameters())
    print(
        f"LoRA initialized: trainable={trainable_params:,} / total={total_params:,} "
        f"({100.0 * trainable_params / total_params:.4f}%)"
    )

    max_len = int(c_cfg["max_seq_len"])
    train_samples = [
        build_training_sample(tokenizer, x["prompt"], x["response"], max_len)
        for x in raw_examples
        if x["split"] == "train"
    ]
    val_samples = [
        build_training_sample(tokenizer, x["prompt"], x["response"], max_len)
        for x in raw_examples
        if x["split"] == "val"
    ]
    print(f"Prepared {len(train_samples)} train samples (6 domains) and {len(val_samples)} val samples (2 domains).")

    lr = float(c_cfg["learning_rate"])
    epochs = int(c_cfg["num_epochs"])
    grad_accum = int(c_cfg["grad_accum_steps"])

    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )

    val_loss_init = evaluate_loss(peft_model, val_samples, device)
    history = [{"epoch": 0, "train_loss": None, "val_loss": round(val_loss_init, 4)}]
    print(f"Epoch 0 (init) | val_loss={val_loss_init:.4f}")

    g_perm = torch.Generator().manual_seed(seed)
    for ep in range(1, epochs + 1):
        peft_model.train()
        order = torch.randperm(len(train_samples), generator=g_perm).tolist()
        optimizer.zero_grad()
        running_loss = 0.0

        for step, idx in enumerate(order, start=1):
            s = train_samples[idx]
            out = peft_model(
                input_ids=s["input_ids"].to(device),
                attention_mask=s["attention_mask"].to(device),
                labels=s["labels"].to(device),
            )
            loss = out.loss / grad_accum
            loss.backward()
            running_loss += float(out.loss.item())

            if step % grad_accum == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in peft_model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                optimizer.zero_grad()

        tr_loss = running_loss / len(train_samples)
        val_loss = evaluate_loss(peft_model, val_samples, device)
        history.append({"epoch": ep, "train_loss": round(tr_loss, 4), "val_loss": round(val_loss, 4)})
        print(f"Epoch {ep}/{epochs} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f}")

    peft_model.save_pretrained(str(ckpt_dir))
    train_time = time.time() - t0
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / 1e6, 1) if device == "cuda" else 0.0
    )

    log_payload = {
        "status": "completed",
        "config_path": str(args.config),
        "model_id": cfg["model"]["name"],
        "model_revision": cfg["model"].get("revision"),
        "device": device,
        "dtype": str(dtype),
        "seed": seed,
        "train_dataset_path": str(train_path),
        "train_dataset_sha256": sha256_file(train_path),
        "n_train_examples": len(train_samples),
        "n_val_examples": len(val_samples),
        "train_domains": sorted({x["domain"] for x in raw_examples if x["split"] == "train"}),
        "val_domains": sorted({x["domain"] for x in raw_examples if x["split"] == "val"}),
        "domain_overlap_with_eval_set": 0,
        "hyperparameters": {
            "lora_r": int(c_cfg["lora_r"]),
            "lora_alpha": int(c_cfg["lora_alpha"]),
            "lora_dropout": float(c_cfg["lora_dropout"]),
            "target_modules": list(c_cfg["target_modules"]),
            "learning_rate": lr,
            "num_epochs": epochs,
            "batch_size": 1,
            "grad_accum_steps": grad_accum,
            "effective_batch_size": grad_accum,
            "max_seq_len": max_len,
            "optimizer": "AdamW(weight_decay=0.01)",
        },
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / total_params, 4),
        "peak_gpu_vram_mb": peak_vram_mb,
        "training_time_sec": round(train_time, 2),
        "checkpoint_dir": str(ckpt_dir),
        "failed_runs": [],
        "loss_history": history,
    }
    with (out_dir / "lora_training_log.json").open("w", encoding="utf-8") as f:
        json.dump(log_payload, f, indent=2)

    print(f"Saved LoRA checkpoint to {ckpt_dir} in {train_time:.2f}s | peak VRAM={peak_vram_mb} MB")


if __name__ == "__main__":
    main()
