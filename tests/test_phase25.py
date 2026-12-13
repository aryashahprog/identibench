"""Automated tests for Phase 2.5 vault encryption, math verifier, leakage audit & replay."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from environments.digital_twin_interface import TelemetryExportBundle
from environments.feedback_vs_exogenous_f3 import generate_feedback_specs
from environments.linear_gaussian_f1 import generate_matched_specs
from environments.threshold_activation_f2 import generate_threshold_specs
from environments.vault_crypto import decrypt_vault_json, encrypt_vault_json
from evaluation.independent_math_verifier import (
    verify_family1_independently,
    verify_family2_independently,
    verify_family3_independently,
)

ROOT = Path(__file__).resolve().parent.parent


class TestVaultCrypto(unittest.TestCase):
    def test_encrypt_decrypt_and_tamper_detection(self) -> None:
        secret = {"mechanism": "LATENT_CONFOUNDER", "beta": 1.2345}
        env = encrypt_vault_json(secret, "strong-passphrase-2026")
        # Plaintext must not appear in ciphertext envelope
        raw_str = json.dumps(env)
        self.assertNotIn("LATENT_CONFOUNDER", raw_str)
        self.assertNotIn("1.2345", raw_str)

        recovered = decrypt_vault_json(env, "strong-passphrase-2026")
        self.assertEqual(recovered, secret)

        # Wrong passphrase must fail HMAC check
        with self.assertRaises(ValueError):
            decrypt_vault_json(env, "wrong-passphrase-9999")

        # Tampered ciphertext must fail HMAC check
        tampered = dict(env)
        ct = tampered["ciphertext_b64"]
        tampered["ciphertext_b64"] = ("A" if ct[0] != "A" else "B") + ct[1:]
        with self.assertRaises(ValueError):
            decrypt_vault_json(tampered, "strong-passphrase-2026")


class TestIndependentMathVerifier(unittest.TestCase):
    def test_all_three_families_independently_verified(self) -> None:
        f1 = verify_family1_independently([sp for _, sp in generate_matched_specs(15, master_seed=1)])
        f2 = verify_family2_independently(
            [sp for _, sp in generate_threshold_specs(15, True, master_seed=2)],
            [sp for _, sp in generate_threshold_specs(15, False, master_seed=2)],
        )
        f3 = verify_family3_independently(
            [sp for _, sp in generate_feedback_specs(15, True, master_seed=3)],
            [sp for _, sp in generate_feedback_specs(15, False, master_seed=3)],
        )
        self.assertTrue(f1["all_verified"])
        self.assertTrue(f2["all_verified"])
        self.assertTrue(f3["all_verified"])
        self.assertLess(f1["max_covariance_error"], 1e-12)
        self.assertEqual(f2["max_observational_error"], 0.0)
        self.assertLess(f3["max_covariance_error"], 1e-12)
        self.assertLess(f3["max_nonidentifiable_jeffreys_at_xmax"], 1e-12)


class TestTelemetryReplay(unittest.TestCase):
    def test_chronological_replay_frame_order(self) -> None:
        b = TelemetryExportBundle("test_fam", "case_000001", "equip_01")
        b.record_step(2, 2.0, {"v1": 2.5, "v2": 3.1}, "INTERVENTION_CLAMP", hypothesis_note="H1")
        b.record_step(1, 1.0, {"v1": 0.2, "v2": 0.4}, "PASSIVE_MONITORING")
        frames = list(b.replay())
        self.assertEqual([f["step"] for f in frames], [1, 2])
        self.assertEqual(frames[1]["hypothesis_note"], "H1")


if __name__ == "__main__":
    unittest.main()
