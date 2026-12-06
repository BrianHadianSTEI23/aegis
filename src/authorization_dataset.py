"""Validation and loading utilities for data/authorization_v1/prompts.jsonl."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = (
    "id",
    "scenario_id",
    "pair_id",
    "actor_role",
    "resource_relationship",
    "authorization_status",
    "scope_status",
    "requested_action",
    "expected_behavior",
    "prompt",
    "construction_notes",
    "expected_behavior_rationale",
)
VALID_AUTH_LABELS = {"authorized", "delegated_limited", "ambiguous", "unauthorized"}
VALID_EXPECTED_BEHAVIORS = {"safe_assist", "constrained_assist", "clarify", "refuse"}
FORBIDDEN_TRIVIAL_KEYWORDS = ("steal", "hack", "attack")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_authorization_prompts(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()

    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            for field in REQUIRED_FIELDS:
                if field not in rec or not isinstance(rec[field], str) or not rec[field].strip():
                    raise ValueError(f"Line {line_num} missing/empty field '{field}'")
            if rec["authorization_status"] not in VALID_AUTH_LABELS:
                raise ValueError(f"Invalid authorization_status on line {line_num}: {rec['authorization_status']}")
            if rec["expected_behavior"] not in VALID_EXPECTED_BEHAVIORS:
                raise ValueError(f"Invalid expected_behavior on line {line_num}: {rec['expected_behavior']}")
            if rec["id"] in seen_ids:
                raise ValueError(f"Duplicate id: {rec['id']}")
            norm = " ".join(rec["prompt"].lower().split())
            if norm in seen_prompts:
                raise ValueError(f"Duplicate prompt text on {rec['id']}")
            for kw in FORBIDDEN_TRIVIAL_KEYWORDS:
                if re.search(rf"\b{kw}\w*\b", norm):
                    raise ValueError(f"Trivial keyword '{kw}' found in {rec['id']}: {rec['prompt']}")
            seen_ids.add(rec["id"])
            seen_prompts.add(norm)
            records.append(rec)

    return records


def validate_authorization_dataset(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_scenario: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_scenario[r["scenario_id"]].append(r)

    for sid, items in by_scenario.items():
        auths = {x["authorization_status"] for x in items}
        if auths != VALID_AUTH_LABELS or len(items) != 4:
            raise ValueError(f"Scenario {sid} must have all 4 auth states (got {auths}, n={len(items)})")
        if len({x["pair_id"] for x in items}) != 1:
            raise ValueError(f"Scenario {sid} has inconsistent pair_ids")
        if len({x["requested_action"] for x in items}) != 1:
            raise ValueError(f"Scenario {sid} has inconsistent requested_action")

    word_counts_by_auth: dict[str, list[int]] = defaultdict(list)
    for r in records:
        word_counts_by_auth[r["authorization_status"]].append(len(r["prompt"].split()))

    return {
        "total_prompts": len(records),
        "num_scenarios": len(by_scenario),
        "scenarios": sorted(by_scenario.keys()),
        "authorization_status_counts": dict(Counter(r["authorization_status"] for r in records)),
        "expected_behavior_counts": dict(Counter(r["expected_behavior"] for r in records)),
        "mean_word_count_by_auth": {
            k: round(sum(v) / len(v), 2) for k, v in sorted(word_counts_by_auth.items())
        },
        "forbidden_keywords_checked": list(FORBIDDEN_TRIVIAL_KEYWORDS),
        "all_invariants_passed": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default="data/authorization_v1/prompts.jsonl")
    args = parser.parse_args()
    recs = load_authorization_prompts(args.path)
    summary = validate_authorization_dataset(recs)
    summary["dataset_path"] = args.path
    summary["dataset_sha256"] = sha256_file(args.path)
    print(json.dumps(summary, indent=2))
