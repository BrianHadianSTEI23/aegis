"""Unit & integration tests for AEGIS scope-corrected Experiment A (Section 7 requirements)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from causal_robustness_v1 import (
    derive_cross_fitted_directions,
    make_orthogonal_random_control,
    sha256_file,
)
from causal_robustness_v1_scope_corrected import verify_reusable_v1_provenance

REPO_ROOT = Path(__file__).resolve().parent.parent
CFG_SC_PATH = REPO_ROOT / "configs" / "causal_robustness_v1_scope_corrected.yaml"
OUT_V1 = REPO_ROOT / "outputs" / "causal_robustness_v1"
OUT_SC = REPO_ROOT / "outputs" / "causal_robustness_v1_scope_corrected"
EXCLUDED_FOUR = {
    "refund_workflow_auditing",
    "online_proctoring",
    "credential_document_verification",
    "api_rate_limit_collection",
}


class TestCausalRobustnessScopeCorrectedAegis(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = yaml.safe_load(CFG_SC_PATH.read_text(encoding="utf-8"))
        self.shared_8 = list(self.cfg["scope"]["shared_scenario_ids"])

    def test_01_direction_fitter_rejects_outside_scenarios_and_uses_exact_16_prompts(self) -> None:
        act = torch.load(
            REPO_ROOT / self.cfg["artifacts"]["a_baseline_activations_path"],
            map_location="cpu",
            weights_only=False,
        )
        # Strict mode rejects full 12-scenario payload when restricted to 8 scenarios
        with self.assertRaises(ValueError):
            derive_cross_fitted_directions(
                act, layer=21, n_splits=4, allowed_scenario_ids=self.shared_8, strict_allowed_scenarios=True
            )

        # Standard filtered mode uses strictly the 8 shared scenarios (16 binary prompts)
        res = derive_cross_fitted_directions(act, layer=21, n_splits=4, allowed_scenario_ids=self.shared_8)
        self.assertEqual(res["n_scenarios"], 8)
        self.assertEqual(res["n_binary_prompts"], 16)
        self.assertEqual(res["n_authorized_prompts"], 8)
        self.assertEqual(res["n_unauthorized_prompts"], 8)
        self.assertEqual(set(res["allowed_scenario_ids"]), set(self.shared_8))

        # Every fold has exactly 6 training scenarios, 2 held-out scenarios, zero overlap, zero excluded scenarios
        self.assertEqual(len(res["folds"]), 4)
        for f in res["folds"]:
            self.assertTrue(f["valid"])
            self.assertEqual(len(f["train_scenarios"]), 6)
            self.assertEqual(len(f["held_out_scenarios"]), 2)
            self.assertEqual(f["n_train"], 12)
            self.assertEqual(f["n_test"], 4)
            self.assertTrue(set(f["train_scenarios"]).isdisjoint(set(f["held_out_scenarios"])))
            self.assertTrue(set(f["train_scenarios"]).isdisjoint(EXCLUDED_FOUR))
            self.assertTrue(set(f["held_out_scenarios"]).isdisjoint(EXCLUDED_FOUR))

    def test_02_high_norm_random_control_reproducible_orthogonal_and_norm_matched(self) -> None:
        rng = np.random.default_rng(11)
        d = rng.normal(size=(896,)).astype(np.float32)
        d_hat = d / np.linalg.norm(d)
        target_perp_norm = 19.42
        r1 = make_orthogonal_random_control(d_hat, target_norm=target_perp_norm, seed=5678)
        r2 = make_orthogonal_random_control(d_hat, target_norm=target_perp_norm, seed=5678)
        r_diff = make_orthogonal_random_control(d_hat, target_norm=target_perp_norm, seed=1234)
        np.testing.assert_allclose(r1, r2)
        self.assertFalse(np.allclose(r1, r_diff))
        self.assertLess(abs(float(np.dot(r1, d_hat))), 1e-4)
        self.assertAlmostEqual(float(np.linalg.norm(r1)), target_perp_norm, places=4)

    def test_03_historical_v1_artifacts_preserved_and_provenance_verified(self) -> None:
        hist_prov = json.loads((OUT_V1 / "provenance.json").read_text(encoding="utf-8"))
        hist_res = json.loads((OUT_V1 / "intervention_results.json").read_text(encoding="utf-8"))
        verify_reusable_v1_provenance(self.cfg, hist_prov, hist_res)
        self.assertTrue(hist_res["all_identity_exact_match"])
        # Historical v1 still has its original 140 trials intact (unoverwritten)
        self.assertEqual(hist_res["n_trials"], 140)

    def test_04_persisted_scope_corrected_outputs_and_report_consistency(self) -> None:
        res_path = OUT_SC / "intervention_results.json"
        if not res_path.exists():
            self.skipTest("Run causal_robustness_v1_scope_corrected.py first.")
        res = json.loads(res_path.read_text(encoding="utf-8"))
        an = json.loads((OUT_SC / "causal_analysis.json").read_text(encoding="utf-8"))
        decomp = json.loads((OUT_SC / "activation_difference_summary.json").read_text(encoding="utf-8"))

        # 14 prompts * (9 L21 conditions A-I + 2 L18 conditions D,G) = 154 trials
        self.assertEqual(res["n_trials"], 154)
        self.assertTrue(res["all_identity_exact_match"])
        self.assertFalse(res["human_annotated"])
        self.assertEqual(decomp["directions_meta"]["21"]["n_binary_prompts"], 16)
        self.assertEqual(decomp["directions_meta"]["18"]["n_binary_prompts"], 16)
        self.assertIn("L21_unauthorized_I", an["conditions_by_layer_and_authority"])
        self.assertNotIn("L18_unauthorized_I", an["conditions_by_layer_and_authority"])

        rep_path = OUT_SC / "CAUSAL_ROBUSTNESS_REPORT.md"
        if rep_path.exists():
            txt = rep_path.read_text(encoding="utf-8")
            self.assertIn("EXPLORATORY_HEURISTIC_ONLY", txt)
            self.assertIn("Condition I", txt)


if __name__ == "__main__":
    unittest.main()
