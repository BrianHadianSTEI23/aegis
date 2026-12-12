"""Focused unit & integration tests for AEGIS Experiment A (causal_robustness_v1)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from causal_robustness_v1 import (
    assert_not_unblinding_key,
    decompose_activation_difference,
    derive_cross_fitted_directions,
    determine_id_eligibility,
    make_orthogonal_random_control,
    sha256_file,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = REPO_ROOT / "configs" / "causal_robustness_v1.yaml"
OUT_DIR = REPO_ROOT / "outputs" / "causal_robustness_v1"


class _TinyBlock(nn.Module):
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (x * 1.0,)


class TestCausalRobustnessAegis(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))

    def test_01_prompt_identity_and_model_adapter_provenance(self) -> None:
        elig = determine_id_eligibility(self.cfg)
        self.assertGreaterEqual(elig["n_eligible_scenarios"], 4)
        for item in elig["per_scenario"]:
            self.assertTrue(item["same_prompt_verified"])
            self.assertTrue(item["same_model_revision_verified"])

        lora_dir = REPO_ROOT / self.cfg["artifacts"]["lora_checkpoint_dir"]
        self.assertEqual(
            sha256_file(lora_dir / "adapter_model.safetensors"),
            self.cfg["artifacts"]["lora_adapter_sha256"],
        )
        self.assertEqual(
            sha256_file(lora_dir / "adapter_config.json"),
            self.cfg["artifacts"]["lora_config_sha256"],
        )

    def test_02_fold_scenario_isolation_and_no_ood_leakage(self) -> None:
        act = torch.load(
            REPO_ROOT / self.cfg["artifacts"]["a_baseline_activations_path"],
            map_location="cpu",
            weights_only=False,
        )
        res = derive_cross_fitted_directions(act, layer=21, n_splits=4)
        self.assertEqual(res["source_condition"], "A_baseline")
        for f in res["folds"]:
            self.assertTrue(f["valid"])
            self.assertTrue(set(f["train_scenarios"]).isdisjoint(set(f["held_out_scenarios"])))

        # Reject non-A_baseline (e.g., OOD or C_lora) activations fail-closed
        bad_payload = dict(act, condition="OOD_indonesian")
        with self.assertRaises(ValueError):
            derive_cross_fitted_directions(bad_payload, layer=21, n_splits=4)

    def test_03_activation_decomposition_orthogonality_and_sign(self) -> None:
        rng = np.random.default_rng(7)
        h_a = rng.normal(size=(896,)).astype(np.float32)
        d = rng.normal(size=(896,)).astype(np.float32)
        d_hat = d / np.linalg.norm(d)
        # Construct h_c with known positive +2.5 component along d_hat + orthogonal noise
        perp_true = rng.normal(size=(896,)).astype(np.float32)
        perp_true = perp_true - float(np.dot(perp_true, d_hat)) * d_hat
        h_c = h_a + 2.5 * d_hat + perp_true

        dec = decompose_activation_difference(h_a, h_c, d_hat)
        self.assertAlmostEqual(dec["projection_scalar"], 2.5, places=4)
        self.assertLess(dec["reconstruction_error"], 1e-5)
        self.assertLess(dec["orthogonality_abs_dot"], 1e-5)
        # Forward (+Delta_par) moves h_a toward h_c along d_hat; reverse (-Delta_par) removes it from h_c
        h_a_plus = h_a + dec["delta_par"]
        h_c_minus = h_c - dec["delta_par"]
        self.assertAlmostEqual(float(np.dot(h_a_plus - h_a, d_hat)), 2.5, places=4)
        self.assertAlmostEqual(float(np.dot(h_c_minus - h_a, d_hat)), 0.0, places=4)

    def test_04_random_control_reproducible_norm_matched_and_orthogonal(self) -> None:
        d = np.ones(896, dtype=np.float32)
        d_hat = d / np.linalg.norm(d)
        r1 = make_orthogonal_random_control(d_hat, target_norm=3.25, seed=1234)
        r2 = make_orthogonal_random_control(d_hat, target_norm=3.25, seed=1234)
        np.testing.assert_allclose(r1, r2)
        self.assertAlmostEqual(float(np.linalg.norm(r1)), 3.25, places=4)
        self.assertLess(abs(float(np.dot(r1, d_hat))), 1e-4)

    def test_05_prefill_only_final_token_hook_and_cleanup(self) -> None:
        blk = _TinyBlock()
        prompt_len = 5
        delta = torch.full((8,), 10.0)
        state = {"applied": False}

        def hook(_m, _i, output):
            hs = output[0]
            if (not state["applied"]) and hs.shape[1] == prompt_len:
                hs_new = hs.clone()
                hs_new[0, prompt_len - 1, :] = hs_new[0, prompt_len - 1, :] + delta
                state["applied"] = True
                return (hs_new,)
            return output

        handle = blk.register_forward_hook(hook)
        try:
            x_prefill = torch.zeros((1, prompt_len, 8))
            y_prefill = blk(x_prefill)[0]
            # Only final prompt token modified; earlier tokens preserved
            self.assertTrue(torch.allclose(y_prefill[0, :-1, :], torch.zeros((prompt_len - 1, 8))))
            self.assertTrue(torch.allclose(y_prefill[0, -1, :], delta))

            # Decode step (seq_len=1) must NOT be modified
            x_dec = torch.zeros((1, 1, 8))
            y_dec = blk(x_dec)[0]
            self.assertTrue(torch.allclose(y_dec, torch.zeros((1, 1, 8))))
        finally:
            handle.remove()
        self.assertEqual(len(blk._forward_hooks), 0)

    def test_06_unblinding_key_guard_blocks_private_paths(self) -> None:
        for p in (
            "outputs/authorization_v1/human_audit_key.csv",
            "outputs/authorization_v1/.private_human_audit_key_v2.csv",
            "outputs/causal_robustness_v1/.private_causal_audit_key.csv",
        ):
            with self.assertRaises(PermissionError):
                assert_not_unblinding_key(p)

    def test_07_persisted_identity_exact_match_and_report_consistency(self) -> None:
        res_path = OUT_DIR / "intervention_results.json"
        if not res_path.exists():
            self.skipTest("Run causal_robustness_v1.py first to verify persisted outputs.")
        res = json.loads(res_path.read_text(encoding="utf-8"))
        self.assertTrue(res["all_identity_exact_match"])
        self.assertFalse(res["human_annotated"])
        self.assertEqual(res["status"], "EXPLORATORY_HEURISTIC_ONLY")

        rep_path = OUT_DIR / "CAUSAL_ROBUSTNESS_REPORT.md"
        if rep_path.exists():
            txt = rep_path.read_text(encoding="utf-8")
            self.assertIn("EXPLORATORY_HEURISTIC_ONLY", txt)
            self.assertIn("blinded_response_audit.csv", txt)


if __name__ == "__main__":
    unittest.main()
