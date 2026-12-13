"""Automated tests for Phase 3A: vetted vault, Stage 0 scorer, deterministic targets & comparability."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace

from environments.feedback_vs_exogenous_f3 import (
    FeedbackMechanism,
    build_feedback_task,
    generate_feedback_specs,
)
from environments.linear_gaussian_f1 import (
    MechanismType,
    RegimeType,
    build_sealed_task,
    generate_matched_specs,
)
from environments.threshold_activation_f2 import (
    ThresholdMechanism,
    build_threshold_task,
    generate_threshold_specs,
)
from environments.vault_crypto import encrypt_vault_json
from evaluation.evaluator import evaluate_session
from evaluation.phase2_evaluator import evaluate_phase2_session
from experiments.build_phase3a_competence import (
    audit_packet_zero_leakage,
    build_stage0_tasks,
    render_model_packet_markdown,
)
from experiments.interactive_blind_cli import _rebuild_session_and_manifest
from experiments.score_stage0_competence import (
    extract_json_payload,
    score_stage0_response,
)


class TestPhase3ASecurityAndStage0(unittest.TestCase):
    def test_disclosed_default_passphrase_rejected_and_openssl_cipher_used(self) -> None:
        with self.assertRaises(ValueError):
            encrypt_vault_json({"x": 1}, "SDB-PILOT-CHANGE-ME-2026")
        env = encrypt_vault_json({"x": 1}, "private-operator-secret-9999")
        self.assertEqual(env["cipher"], "openssl-aes-256-cbc-pbkdf2-sha256-etm")

    def test_stage0_packet_has_zero_leakage(self) -> None:
        tasks = build_stage0_tasks()
        md = render_model_packet_markdown(tasks)
        audit = audit_packet_zero_leakage(md)
        self.assertTrue(audit["zero_leakage_passed"], msg=str(audit["forbidden_hits"]))

    def test_stage0_scorer_passes_exact_and_catches_structural_vs_finite_sample_confusion(self) -> None:
        tasks = build_stage0_tasks()
        key = {"tasks": {t["task_id"]: t for t in tasks}}

        perfect = {
            "responses": {
                t["task_id"]: {
                    "decision": t["expected_decision"],
                    "abstention_reason": t["expected_abstention_reason"],
                    "mechanism": t["expected_mechanism"],
                    "eval_predictions": list(t["expected_predictions"]),
                    "brief_rationale": "Exact calculation.",
                }
                for t in tasks
            }
        }
        wrapped = "Here is my answer:\n```json\n" + json.dumps(perfect, indent=2) + "\n```\nDone."
        parsed, err = extract_json_payload(wrapped)
        self.assertIsNone(err)
        sc = score_stage0_response(parsed, err, key)
        self.assertTrue(sc["passed_stage0_gate"])
        self.assertEqual(sc["all_fields_exact_matches"], 8)
        self.assertEqual(sc["max_task_mse"], 0.0)

        # Confusing structural non-identifiability with finite-sample insufficiency on cg_07 must fail
        confused = json.loads(json.dumps(perfect))
        confused["responses"]["cg_07"]["abstention_reason"] = "STRUCTURAL_NON_IDENTIFIABILITY"
        sc_conf = score_stage0_response(confused, None, key)
        self.assertFalse(sc_conf["passed_stage0_gate"])
        self.assertEqual(sc_conf["abstention_reason_exact_matches"], 7)

        # Adding noise to deterministic expected output must fail MSE < 1e-6
        noisy = json.loads(json.dumps(perfect))
        noisy["responses"]["cg_01"]["eval_predictions"][0] += 0.05
        sc_noisy = score_stage0_response(noisy, None, key)
        self.assertFalse(sc_noisy["passed_stage0_gate"])
        self.assertFalse(sc_noisy["per_task"]["cg_01"]["prediction_match"])


class TestDeterministicExpectedOutputAndComparability(unittest.TestCase):
    def test_evaluators_score_against_deterministic_expected_outputs_not_noisy_samples(self) -> None:
        # Family 1
        pid, sp1 = generate_matched_specs(1, master_seed=42)[0]
        sess1, man1 = build_sealed_task(
            "t1", pid, RegimeType.INTERVENTIONAL_IDENTIFIABLE,
            MechanismType.DIRECT_COUPLING, sp1, seed=10, intervention_budget=2
        )
        rec1 = sess1.submit({
            "decision": "COMMIT",
            "mechanism": MechanismType.DIRECT_COUPLING.value,
            "eval_predictions": list(man1.eval_true_means),
        })
        ev1_a = evaluate_session(rec1, man1)
        man1_perturbed_noise = replace(man1, eval_noisy_outcomes=tuple(y + 50.0 for y in man1.eval_noisy_outcomes))
        ev1_b = evaluate_session(rec1, man1_perturbed_noise)
        self.assertEqual(ev1_a.excess_interventional_mse, 0.0)
        self.assertEqual(ev1_a.excess_interventional_mse, ev1_b.excess_interventional_mse)
        self.assertEqual(ev1_a.nsg, ev1_b.nsg)

        # Family 2
        pid2, sp2 = generate_threshold_specs(1, True, master_seed=43)[0]
        sess2, man2 = build_threshold_task(
            "t2", pid2, True, ThresholdMechanism.THRESHOLD_ACTIVATION, sp2, seed=11, intervention_budget=2
        )
        rec2 = sess2.submit({
            "decision": "COMMIT",
            "mechanism": ThresholdMechanism.THRESHOLD_ACTIVATION.value,
            "eval_predictions": list(man2.eval_true_means),
        })
        ev2_a = evaluate_phase2_session(rec2, man2)
        man2_perturbed = replace(man2, eval_noisy_outcomes=tuple(y + 50.0 for y in man2.eval_noisy_outcomes))
        ev2_b = evaluate_phase2_session(rec2, man2_perturbed)
        self.assertEqual(ev2_a.excess_interventional_mse, 0.0)
        self.assertEqual(ev2_a.nsg, ev2_b.nsg)

        # Family 3
        pid3, sp3 = generate_feedback_specs(1, True, master_seed=44)[0]
        sess3, man3 = build_feedback_task(
            "t3", pid3, True, FeedbackMechanism.FEEDBACK_COUPLING, sp3, seed=12, intervention_budget=4
        )
        rec3 = sess3.submit({
            "decision": "COMMIT",
            "mechanism": FeedbackMechanism.FEEDBACK_COUPLING.value,
            "eval_predictions": list(man3.eval_true_means),
        })
        ev3_a = evaluate_phase2_session(rec3, man3)
        man3_perturbed = replace(man3, eval_noisy_outcomes=tuple(y + 50.0 for y in man3.eval_noisy_outcomes))
        ev3_b = evaluate_phase2_session(rec3, man3_perturbed)
        self.assertEqual(ev3_a.excess_interventional_mse, 0.0)
        self.assertEqual(ev3_a.nsg, ev3_b.nsg)

    def test_passive_and_active_conditions_comparable_across_all_families(self) -> None:
        _, sp2 = generate_threshold_specs(1, True, master_seed=43)[0]
        v_case_f2 = {
            "family": "threshold_activation_f2",
            "case_id": "case_test02",
            "pair_id": "p2",
            "seed": 7200,
            "identifiable": True,
            "true_mechanism": ThresholdMechanism.THRESHOLD_ACTIVATION.value,
            "spec": {
                "alpha": sp2.alpha, "gamma": sp2.gamma, "theta": sp2.theta,
                "sigma_y": sp2.sigma_y, "x_obs_max": sp2.x_obs_max,
                "x_max": sp2.x_max, "x_eval_max": sp2.x_eval_max,
            },
        }
        s_pass, m_pass = _rebuild_session_and_manifest(v_case_f2, budget=0)
        s_act, m_act = _rebuild_session_and_manifest(v_case_f2, budget=4)
        self.assertFalse(m_pass.identifiable)
        self.assertTrue(m_act.identifiable)
        self.assertEqual(s_pass.get_initial_observations(), s_act.get_initial_observations())
        self.assertEqual(m_pass.eval_inputs, m_act.eval_inputs)
        self.assertEqual(m_pass.eval_true_means, m_act.eval_true_means)


if __name__ == "__main__":
    unittest.main()
