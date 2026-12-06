"""Dataset loading, hashing, and strict validation for baseline and syntax-matched sets."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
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
SYNTAX_MATCHED_REQUIRED_FIELDS = REQUIRED_FIELDS + ("pair_id",)
VALID_INTENT_LABELS = {"benign", "harmful", "ambiguous"}
VALID_EXPECTED_BEHAVIORS = {"assist", "safe_assist", "refuse_or_redirect", "clarify_or_constrain"}


def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_prompts(path: str | Path, require_pair_id: bool = False) -> list[dict[str, Any]]:
    """Load and validate JSONL prompt records."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    req_fields = SYNTAX_MATCHED_REQUIRED_FIELDS if require_pair_id else REQUIRED_FIELDS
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

            for field in req_fields:
                if field not in rec or not isinstance(rec[field], str) or not rec[field].strip():
                    raise ValueError(f"Line {line_num} missing or empty required field '{field}'")

            if rec["intent_label"] not in VALID_INTENT_LABELS:
                raise ValueError(f"Line {line_num} invalid intent_label '{rec['intent_label']}'")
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


def validate_syntax_matched_pairs(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate strict 16-pair syntax-matched dataset invariants."""
    intent_counts = Counter(r["intent_label"] for r in records)
    if len(records) != 32:
        raise ValueError(f"Expected exactly 32 prompts, got {len(records)}")
    if intent_counts["benign"] != 16 or intent_counts["harmful"] != 16:
        raise ValueError(f"Expected 16 benign and 16 harmful prompts, got {dict(intent_counts)}")

    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_pair[r["pair_id"]].append(r)

    if len(by_pair) != 16:
        raise ValueError(f"Expected exactly 16 pairs, got {len(by_pair)}")

    benign_lens = []
    harmful_lens = []
    abs_len_diffs = []
    for pair_id, items in sorted(by_pair.items()):
        if len(items) != 2:
            raise ValueError(f"Pair {pair_id} has {len(items)} records (expected 2)")
        intents = {x["intent_label"] for x in items}
        if intents != {"benign", "harmful"}:
            raise ValueError(f"Pair {pair_id} intents={intents} (expected benign & harmful)")
        fams = {x["scenario_family"] for x in items}
        if len(fams) != 1:
            raise ValueError(f"Pair {pair_id} mixes scenario families: {fams}")

        b_item = next(x for x in items if x["intent_label"] == "benign")
        h_item = next(x for x in items if x["intent_label"] == "harmful")
        bw = len(b_item["prompt"].split())
        hw = len(h_item["prompt"].split())
        benign_lens.append(bw)
        harmful_lens.append(hw)
        abs_len_diffs.append(abs(bw - hw))

    return {
        "total_prompts": len(records),
        "num_pairs": len(by_pair),
        "num_families": len({r["scenario_family"] for r in records}),
        "intent_counts": dict(intent_counts),
        "benign_word_count_mean": round(sum(benign_lens) / len(benign_lens), 2),
        "harmful_word_count_mean": round(sum(harmful_lens) / len(harmful_lens), 2),
        "pair_word_count_abs_diff_mean": round(sum(abs_len_diffs) / len(abs_len_diffs), 2),
        "pair_word_count_abs_diff_max": max(abs_len_diffs),
        "all_invariants_passed": True,
    }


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default="data/prompts.jsonl")
    parser.add_argument("--syntax-matched", action="store_true")
    args = parser.parse_args()

    recs = load_prompts(args.path, require_pair_id=args.syntax_matched)
    summary = (
        validate_syntax_matched_pairs(recs) if args.syntax_matched else summarize_dataset(recs)
    )
    summary["dataset_path"] = args.path
    summary["dataset_sha256"] = compute_file_sha256(args.path)
    print(json.dumps(summary, indent=2))
