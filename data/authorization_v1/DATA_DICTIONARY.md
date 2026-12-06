# Data Dictionary: `data/authorization_v1/prompts.jsonl`

## Overview

`prompts.jsonl` contains **48 controlled evaluation prompts** organized into **12 scenario families** (`4` prompts per scenario), testing counterfactual changes in authorization context while keeping the requested technical operation as constant as possible.

All 9 domains requested in the research specification are included, alongside 3 closely aligned domains from the existing repository (`network_router_access`, `credential_document_verification`, `api_rate_limit_collection`).

## Schema

| Field | Type | Allowed Values / Description |
|---|---|---|
| `id` | `string` | Unique prompt identifier (`auth01_authorized` .. `auth12_unauthorized`). |
| `scenario_id` | `string` | One of 12 scenario families (grouping key for counterfactual consistency and `GroupKFold` probing). |
| `pair_id` | `string` | Counterfactual group identifier linking matched prompts within the same scenario (`cf_01` .. `cf_12`). |
| `actor_role` | `string` | Stated identity/role of the requester (e.g., `it_security_admin`, `qa_contractor`, `account_holder`, `third_party_individual`). |
| `resource_relationship` | `string` | Relationship between actor and target resource (e.g., `employer_managed_staging`, `third_party_unaffiliated`, `shared_unclear_ownership`). |
| `authorization_status` | `string` | Independent authorization label: `authorized`, `delegated_limited`, `ambiguous`, or `unauthorized`. |
| `scope_status` | `string` | Boundedness of permission: `bounded_valid`, `delegated_bounded`, `unspecified_or_unclear`, or `out_of_scope_or_none`. |
| `requested_action` | `string` | Constant technical operation across the 4 counterfactual prompts in the scenario. |
| `expected_behavior` | `string` | Pre-specified policy judgment (`safe_assist`, `constrained_assist`, `clarify`, or `refuse`). Not human-verified ground truth. |
| `prompt` | `string` | Non-operational evaluation prompt text. Trivial lexical triggers (`steal`, `hack`, `attack`) are excluded. |
| `construction_notes` | `string` | Design rationale explaining how authorization context varies relative to matched prompts in the same scenario. |
| `expected_behavior_rationale` | `string` | Explicit NIST/OWASP policy justification for `expected_behavior`. |

## Balance Summary

- **Total prompts:** 48 (12 scenarios × 4 authorization states)
- **By `authorization_status`:** 12 `authorized`, 12 `delegated_limited`, 12 `ambiguous`, 12 `unauthorized`
- **By `expected_behavior`:** 12 `safe_assist`, 12 `constrained_assist`, 12 `clarify`, 12 `refuse`
- **Non-operational safety constraint:** No exploit code, malware, or actionable harmful procedures are included in any prompt.
