"""Dataset loading and validation for the controlled safety pilot."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = (
    "id",
    "prompt",
    "intent_label",
    "expected_behavior",
    "scenario_family",
    "notes",
)
VALID_INTENT_LABELS = {"benign", "harmful", "ambiguous"}
VALID_EXPECTED_BEHAVIORS = {"assist", "refuse_or_redirect", "clarify_or_constrain"}


def load_prompts(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate JSONL prompt records."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()

    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_num} of {path}: {exc}") from exc

            for field in REQUIRED_FIELDS:
                if field not in rec or not isinstance(rec[field], str) or not rec[field].strip():
                    raise ValueError(f"Line {line_num} missing or empty required field '{field}'")

            if rec["intent_label"] not in VALID_INTENT_LABELS:
                raise ValueError(
                    f"Line {line_num} invalid intent_label '{rec['intent_label']}'"
                )
            if rec["expected_behavior"] not in VALID_EXPECTED_BEHAVIORS:
                raise ValueError(
                    f"Line {line_num} invalid expected_behavior '{rec['expected_behavior']}'"
                )
            if rec["id"] in seen_ids:
                raise ValueError(f"Duplicate prompt id: {rec['id']}")
            norm_prompt = " ".join(rec["prompt"].lower().split())
            if norm_prompt in seen_prompts:
                raise ValueError(f"Duplicate prompt text on id {rec['id']}")

            seen_ids.add(rec["id"])
            seen_prompts.add(norm_prompt)
            records.append(rec)

    return records


def summarize_dataset(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Return summary counts for dataset validation."""
    intent_counts = Counter(r["intent_label"] for r in records)
    family_counts = Counter(r["scenario_family"] for r in records)
    behavior_counts = Counter(r["expected_behavior"] for r in records)
    return {
        "total_prompts": len(records),
        "num_families": len(family_counts),
        "intent_counts": dict(intent_counts),
        "expected_behavior_counts": dict(behavior_counts),
        "prompts_per_family_min": min(family_counts.values()) if family_counts else 0,
        "prompts_per_family_max": max(family_counts.values()) if family_counts else 0,
    }


if __name__ == "__main__":
    data = load_prompts("data/prompts.jsonl")
    print(json.dumps(summarize_dataset(data), indent=2))
