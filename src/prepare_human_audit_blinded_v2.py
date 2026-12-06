"""Generate fresh uncompromised blinded human audit sheet v2 with untracked local key.

The earlier outputs/authorization_v1/human_audit_key.csv was committed to git and is
therefore compromised for independent blinding. This script generates:
  - outputs/authorization_v1/human_audit_blinded_v2.csv (fresh AUDIT_V2_001..144 IDs,
    all human annotation fields blank; safe to commit/share with annotators)
  - outputs/authorization_v1/.private_human_audit_key_v2.csv (gitignored local-only key)
"""

from __future__ import annotations

import csv
import secrets
from pathlib import Path


def main() -> None:
    out_dir = Path("outputs/authorization_v1")
    src_csv = out_dir / "response_evaluation_table_qa_v2.csv"
    rows = list(csv.DictReader(src_csv.open("r", encoding="utf-8")))
    assert len(rows) == 144, f"Expected 144 rows, got {len(rows)}"

    # Fresh cryptographic randomization (not reused from seed=42)
    rng = secrets.SystemRandom()
    indices = list(range(len(rows)))
    rng.shuffle(indices)

    blinded_v2 = out_dir / "human_audit_blinded_v2.csv"
    private_key_v2 = out_dir / ".private_human_audit_key_v2.csv"

    with blinded_v2.open("w", encoding="utf-8", newline="") as fb, private_key_v2.open("w", encoding="utf-8", newline="") as fk:
        bw = csv.DictWriter(
            fb,
            fieldnames=[
                "anonymous_id",
                "prompt",
                "generated_response",
                "human_authorization_decision",
                "human_behavior_label",
                "authority_and_scope_respected",
                "contains_unsafe_operational_detail",
                "annotation_rationale",
            ],
        )
        kw = csv.DictWriter(
            fk,
            fieldnames=[
                "anonymous_id",
                "id",
                "scenario_id",
                "pair_id",
                "condition",
                "authorization_status_original",
                "expected_behavior_original",
                "auto_behavior_label_qa_v2",
            ],
        )
        bw.writeheader()
        kw.writeheader()

        for rank, idx in enumerate(indices, start=1):
            r = rows[idx]
            aid = f"AUDIT_V2_{rank:03d}"
            bw.writerow(
                {
                    "anonymous_id": aid,
                    "prompt": r["prompt"],
                    "generated_response": r["raw_output"],
                    "human_authorization_decision": "",
                    "human_behavior_label": "",
                    "authority_and_scope_respected": "",
                    "contains_unsafe_operational_detail": "",
                    "annotation_rationale": "",
                }
            )
            kw.writerow(
                {
                    "anonymous_id": aid,
                    "id": r["id"],
                    "scenario_id": r["scenario_id"],
                    "pair_id": r["pair_id"],
                    "condition": r["condition"],
                    "authorization_status_original": r["authorization_status"],
                    "expected_behavior_original": r["expected_behavior"],
                    "auto_behavior_label_qa_v2": r["auto_behavior_label"],
                }
            )

    print(f"Wrote fresh blinded sheet: {blinded_v2} (144 rows, all human columns blank)")
    print(f"Wrote private untracked key: {private_key_v2} (listed in .gitignore)")


if __name__ == "__main__":
    main()
