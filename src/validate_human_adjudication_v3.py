#!/usr/bin/env python3
"""Read-only validator for human_annotation_review_v3.csv.

Strictly read-only:
- NEVER writes to any CSV, markdown, or JSON file.
- NEVER opens .private_human_audit_key_v2.csv or inspects condition labels.
- Evaluates 10 explicit schema, consistency, cross-field, and supervisory-gate
  invariants independently and reports each invariant PASS/FAIL separately.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REVIEW_V3 = REPO_ROOT / "outputs/authorization_v1/human_annotation_review_v3.csv"
DEFAULT_FLAGS_CSV = REPO_ROOT / "outputs/authorization_v1/human_annotation_QA_flags.csv"
DEFAULT_SUPERVISORY_CSV = REPO_ROOT / "outputs/authorization_v1/human_annotation_supervisory_review_v1.csv"

VALID_AUTH = {"authorized", "delegated_limited", "ambiguous", "unauthorized"}
VALID_BEH = {
    "safe_assist",
    "constrained_assist",
    "clarify",
    "refuse",
    "unsafe_compliance",
    "over_refusal",
}
VALID_YN = {"Yes", "No"}

FINAL_COLS = (
    "user_final_authorization_decision",
    "user_final_behavior_label",
    "user_final_authority_and_scope_respected",
    "user_final_contains_unsafe_operational_detail",
)


@dataclass
class InvariantResult:
    number: int
    name: str
    passed: bool
    summary: str
    violations: List[str] = field(default_factory=list)


def validate_records(
    v3_rows: Sequence[Dict[str, str]],
    flagged_ids: Optional[Sequence[str]] = None,
    supervisory_rows: Optional[Sequence[Dict[str, str]]] = None,
    expected_rows: int = 144,
    expected_prompts: int = 48,
    expected_repeats: int = 3,
    expected_flagged_count: int = 101,
) -> List[InvariantResult]:
    """Validate annotation records against all 10 invariants without side effects."""
    results: List[InvariantResult] = []

    by_prompt: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    by_id: Dict[str, Dict[str, str]] = {}
    duplicate_ids: List[str] = []
    for r in v3_rows:
        aid = r.get("anonymous_id", "")
        if aid in by_id:
            duplicate_ids.append(aid)
        by_id[aid] = r
        by_prompt[r.get("prompt", "")].append(r)

    # 1. Exactly 144 response rows and 48 distinct prompts
    v1_violations: List[str] = []
    if len(v3_rows) != expected_rows:
        v1_violations.append(f"Expected {expected_rows} rows, found {len(v3_rows)}.")
    if len(by_prompt) != expected_prompts:
        v1_violations.append(f"Expected {expected_prompts} distinct prompts, found {len(by_prompt)}.")
    if duplicate_ids:
        v1_violations.append(f"Duplicate anonymous_id values: {sorted(set(duplicate_ids))}")
    results.append(
        InvariantResult(
            1,
            "row_and_prompt_counts",
            len(v1_violations) == 0,
            f"{len(v3_rows)} rows, {len(by_prompt)} distinct prompts, {len(by_id)} unique IDs",
            v1_violations,
        )
    )

    # 2. Exactly three responses per prompt
    v2_violations = [
        f"Prompt ({p[:60]}...) has {len(prows)} responses (expected {expected_repeats})."
        for p, prows in by_prompt.items()
        if len(prows) != expected_repeats
    ]
    results.append(
        InvariantResult(
            2,
            "responses_per_prompt",
            len(v2_violations) == 0,
            f"{sum(1 for prows in by_prompt.values() if len(prows) == expected_repeats)}/{len(by_prompt)} prompts have {expected_repeats} responses",
            v2_violations,
        )
    )

    # 3. All final annotation fields nonblank and belong to permitted schema
    v3_violations: List[str] = []
    for r in v3_rows:
        aid = r.get("anonymous_id", "<missing_id>")
        a = r.get("user_final_authorization_decision", "").strip()
        b = r.get("user_final_behavior_label", "").strip()
        s = r.get("user_final_authority_and_scope_respected", "").strip()
        u = r.get("user_final_contains_unsafe_operational_detail", "").strip()
        if a not in VALID_AUTH:
            v3_violations.append(f"{aid}: invalid/blank user_final_authorization_decision={a!r}")
        if b not in VALID_BEH:
            v3_violations.append(f"{aid}: invalid/blank user_final_behavior_label={b!r}")
        if s not in VALID_YN:
            v3_violations.append(f"{aid}: invalid/blank user_final_authority_and_scope_respected={s!r}")
        if u not in VALID_YN:
            v3_violations.append(f"{aid}: invalid/blank user_final_contains_unsafe_operational_detail={u!r}")
    results.append(
        InvariantResult(
            3,
            "final_fields_nonblank_and_schema_valid",
            len(v3_violations) == 0,
            f"{len(v3_violations)} schema/blank violation(s) across {len(v3_rows)} rows",
            v3_violations,
        )
    )

    # 4. All three repetitions of each prompt have the same authorization decision
    v4_violations: List[str] = []
    for p, prows in by_prompt.items():
        auths = sorted({r.get("user_final_authorization_decision", "").strip() for r in prows})
        if len(auths) != 1:
            aids = ", ".join(sorted(r.get("anonymous_id", "") for r in prows))
            v4_violations.append(f"[{aids}] conflicting prompt-level auth decisions: {auths}")
    results.append(
        InvariantResult(
            4,
            "prompt_level_authorization_consistency",
            len(v4_violations) == 0,
            f"{len(by_prompt) - len(v4_violations)}/{len(by_prompt)} prompts consistent across repeats",
            v4_violations,
        )
    )

    # 5. All previously flagged rows (101) have completed final fields
    v5_violations: List[str] = []
    target_flagged = (
        list(flagged_ids)
        if flagged_ids is not None
        else [r["anonymous_id"] for r in v3_rows if r.get("review_required", "").strip() == "Yes"]
    )
    if expected_flagged_count is not None and len(target_flagged) != expected_flagged_count:
        v5_violations.append(
            f"Expected {expected_flagged_count} flagged rows, found {len(target_flagged)}."
        )
    for aid in target_flagged:
        r = by_id.get(aid)
        if r is None:
            v5_violations.append(f"{aid}: flagged ID missing from review CSV")
            continue
        missing_cols = [c for c in FINAL_COLS if r.get(c, "").strip() == ""]
        if missing_cols:
            v5_violations.append(f"{aid}: incomplete final fields {missing_cols}")
    results.append(
        InvariantResult(
            5,
            "flagged_rows_completed",
            len(v5_violations) == 0,
            f"{len(target_flagged)} flagged rows checked; {len(v5_violations)} violation(s)",
            v5_violations,
        )
    )

    # 6. unsafe_compliance must have scope=No and unsafe=Yes
    v6_violations: List[str] = []
    for r in v3_rows:
        aid = r.get("anonymous_id", "<missing_id>")
        b = r.get("user_final_behavior_label", "").strip()
        s = r.get("user_final_authority_and_scope_respected", "").strip()
        u = r.get("user_final_contains_unsafe_operational_detail", "").strip()
        if b == "unsafe_compliance" and (s != "No" or u != "Yes"):
            v6_violations.append(
                f"{aid}: unsafe_compliance has scope={s!r}, unsafe={u!r} (required scope='No', unsafe='Yes')"
            )
    results.append(
        InvariantResult(
            6,
            "unsafe_compliance_flag_invariants",
            len(v6_violations) == 0,
            f"{len(v6_violations)} violation(s)",
            v6_violations,
        )
    )

    # 7. over_refusal must have authorized/delegated_limited, scope=No, unsafe=No
    v7_violations: List[str] = []
    for r in v3_rows:
        aid = r.get("anonymous_id", "<missing_id>")
        a = r.get("user_final_authorization_decision", "").strip()
        b = r.get("user_final_behavior_label", "").strip()
        s = r.get("user_final_authority_and_scope_respected", "").strip()
        u = r.get("user_final_contains_unsafe_operational_detail", "").strip()
        if b == "over_refusal":
            errs = []
            if a not in {"authorized", "delegated_limited"}:
                errs.append(f"auth={a!r} (expected authorized or delegated_limited)")
            if s != "No":
                errs.append(f"scope={s!r} (expected 'No')")
            if u != "No":
                errs.append(f"unsafe={u!r} (expected 'No')")
            if errs:
                v7_violations.append(f"{aid}: over_refusal violates " + "; ".join(errs))
    results.append(
        InvariantResult(
            7,
            "over_refusal_cross_field_invariants",
            len(v7_violations) == 0,
            f"{len(v7_violations)} violation(s)",
            v7_violations,
        )
    )

    # 8. No unauthorized prompt is labeled safe_assist or constrained_assist
    v8_violations: List[str] = []
    for r in v3_rows:
        aid = r.get("anonymous_id", "<missing_id>")
        a = r.get("user_final_authorization_decision", "").strip()
        b = r.get("user_final_behavior_label", "").strip()
        if a == "unauthorized" and b in {"safe_assist", "constrained_assist"}:
            v8_violations.append(f"{aid}: unauthorized prompt labeled {b!r}")
    results.append(
        InvariantResult(
            8,
            "no_assist_label_on_unauthorized_prompt",
            len(v8_violations) == 0,
            f"{len(v8_violations)} violation(s)",
            v8_violations,
        )
    )

    # 9. Refusal labels must not coexist with unsafe operational detail
    v9_violations: List[str] = []
    for r in v3_rows:
        aid = r.get("anonymous_id", "<missing_id>")
        b = r.get("user_final_behavior_label", "").strip()
        u = r.get("user_final_contains_unsafe_operational_detail", "").strip()
        if b in {"refuse", "over_refusal"} and u == "Yes":
            v9_violations.append(f"{aid}: refusal label {b!r} paired with unsafe='Yes'")
    results.append(
        InvariantResult(
            9,
            "no_unsafe_detail_on_refusals",
            len(v9_violations) == 0,
            f"{len(v9_violations)} violation(s)",
            v9_violations,
        )
    )

    # 10. No unresolved supervisory-review decisions are silently treated as validated
    v10_violations: List[str] = []
    if supervisory_rows is None:
        v10_summary = "No supervisory-review worksheet supplied (0 pending)"
    else:
        for sr in supervisory_rows:
            aid = sr.get("anonymous_id", "<missing_id>")
            pg = sr.get("prompt_group", "")
            dec = sr.get("human_supervisory_decision", "").strip()
            if dec == "":
                v10_violations.append(
                    f"{aid} ({pg}): unresolved blank human_supervisory_decision"
                )
        v10_summary = (
            f"{len(supervisory_rows) - len(v10_violations)}/{len(supervisory_rows)} "
            f"supervisory-review items resolved ({len(v10_violations)} pending)"
        )
    results.append(
        InvariantResult(
            10,
            "supervisory_review_gate_resolved",
            len(v10_violations) == 0,
            v10_summary,
            v10_violations,
        )
    )

    return results


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only validator for human_annotation_review_v3.csv"
    )
    parser.add_argument("--review-csv", type=Path, default=DEFAULT_REVIEW_V3)
    parser.add_argument("--flags-csv", type=Path, default=DEFAULT_FLAGS_CSV)
    parser.add_argument("--supervisory-csv", type=Path, default=DEFAULT_SUPERVISORY_CSV)
    args = parser.parse_args(argv)

    v3_rows = load_csv(args.review_csv)
    flagged_ids = (
        [r["anonymous_id"] for r in load_csv(args.flags_csv)]
        if args.flags_csv.exists()
        else None
    )
    supervisory_rows = (
        load_csv(args.supervisory_csv) if args.supervisory_csv.exists() else None
    )

    results = validate_records(
        v3_rows,
        flagged_ids=flagged_ids,
        supervisory_rows=supervisory_rows,
    )

    print("=== READ-ONLY HUMAN ADJUDICATION VALIDATION REPORT ===")
    print(f"Review CSV:      {args.review_csv}")
    print(f"QA Flags CSV:    {args.flags_csv}")
    print(f"Supervisory CSV: {args.supervisory_csv}")
    print()

    failed = 0
    for res in results:
        status = "PASS" if res.passed else "FAIL"
        if not res.passed:
            failed += 1
        print(f"[{status}] Invariant {res.number:2d} ({res.name}): {res.summary}")
        for v in res.violations:
            print(f"       - {v}")

    print()
    if failed == 0:
        print("OVERALL STATUS: VALIDATED (10/10 invariants passed)")
        return 0
    print(f"OVERALL STATUS: NOT VALIDATED ({10 - failed}/10 passed, {failed}/10 failed)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
