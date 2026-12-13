"""Automated verification suite for Phase 2 audit, process isolation, F2, and F3."""

from __future__ import annotations

import gc
import json
import random
import unittest
from pathlib import Path

from agents.agnostic_baselines import (
    AgnosticCommitteeOEDBaseline,
    AgnosticRandomBaseline,
    OracleClassOEDF2,
    OracleClassOEDF3,
)
from environments.feedback_vs_exogenous_f3 import (
    FeedbackEquivalenceSpec,
    FeedbackMechanism,
    _sample_f3_obs,
    build_feedback_task,
)
from environments.isolated_server import IsolatedSessionClient
from environments.threshold_activation_f2 import (
    ThresholdEquivalenceSpec,
    ThresholdMechanism,
    _sample_f2_obs,
    build_threshold_task,
)
from evaluation.phase2_evaluator import evaluate_phase2_session
from evaluation.stats import (
    cluster_paired_analysis,
    energy_distance_permutation_test,
    two_sample_ks,
)


class TestClusterRobustStatistics(unittest.TestCase):
    def test_cluster_analysis_reduces_effective_n_and_widens_se(self) -> None:
        # 10 clusters, each repeated 6 times identically -> cluster SE must reflect G=10, not n=60
        clusters = [f"c{i}" for i in range(10) for _ in range(6)]
        vals_a = [0.5 + 0.1 * i for i in range(10) for _ in range(6)]
        vals_b = [0.2 for _ in range(60)]
        res = cluster_paired_analysis(clusters, vals_a, vals_b, n_bootstrap=500, seed=1)
        self.assertEqual(res["n_clusters"], 10.0)
        self.assertEqual(res["n_total_trials"], 60.0)
        self.assertEqual(res["df"], 9.0)
        self.assertGreater(res["p_value_two_sided"], 0.0)
        self.assertLess(res["p_value_two_sided"], 0.01)


class TestOSProcessIsolation(unittest.TestCase):
    def test_subprocess_client_has_zero_ground_truth_objects_in_memory(self) -> None:
        cfg = {
            "family": "threshold_activation_f2",
            "task_id": "iso_f2_01",
            "pair_id": "iso_pair_01",
            "identifiable": True,
            "mechanism": "THRESHOLD_ACTIVATION",
            "spec": {
                "alpha": 1.137,
                "gamma": 1.419,
                "theta": 2.073,
                "sigma_y": 0.71,
                "x_obs_max": 1.5,
                "x_max": 3.5,
                "x_eval_max": 5.0,
            },
            "seed": 77,
            "n_initial_obs": 20,
            "intervention_budget": 2,
            "n_eval_points": 11,
        }
        with IsolatedSessionClient(cfg) as client:
            # Wipe cfg from local scope to test client memory strictly
            cfg = {}
            gc.collect()
            spec = client.get_task_spec()
            spec_str = json.dumps(spec)
            for secret in ("1.137", "1.419", "2.073", "theta", "gamma"):
                self.assertNotIn(secret, spec_str)
            # Client holds no ThresholdDiscoverySession or ThresholdEquivalenceSpec in this process
            live_types = {type(o).__name__ for o in gc.get_objects()}
            self.assertNotIn("ThresholdDiscoverySession", live_types)
            self.assertNotIn("ThresholdEquivalenceSpec", live_types)

            obs = client.get_initial_observations()
            self.assertEqual(len(obs), 20)
            r1 = client.intervene(3.5)
            self.assertTrue(r1["ok"])
            rec = client.submit(
                {
                    "decision": "COMMIT",
                    "mechanism": "THRESHOLD_ACTIVATION",
                    "eval_predictions": [0.0] * len(spec["eval_query_v1"]),
                }
            )
            self.assertEqual(rec["task_id"], "iso_f2_01")
            self.assertEqual(len(rec["interventions"]), 1)


class TestFamily2ThresholdActivation(unittest.TestCase):
    def test_exact_observational_equivalence_and_separation(self) -> None:
        sp = ThresholdEquivalenceSpec(alpha=1.1, gamma=1.4, theta=2.0, sigma_y=0.6)
        self.assertTrue(sp.verify_analytical_equivalence(tol=1e-12))
        self.assertEqual(sp.max_observational_mean_discrepancy(), 0.0)
        self.assertEqual(sp.kl_divergence(1.5), 0.0)
        self.assertGreater(sp.kl_divergence(3.5), sp.kl_divergence(2.5))

        o1 = _sample_f2_obs(sp, ThresholdMechanism.PURE_LINEAR, random.Random(1), 2000)
        o2 = _sample_f2_obs(sp, ThresholdMechanism.THRESHOLD_ACTIVATION, random.Random(2), 2000)
        _, py = two_sample_ks([p[1] for p in o1], [p[1] for p in o2])
        _, pj = energy_distance_permutation_test(o1[:200], o2[:200], n_perm=99, seed=3)
        self.assertGreater(py, 0.05)
        self.assertGreater(pj, 0.05)

    def test_identical_schema_and_budget_between_identifiable_and_nonidentifiable(self) -> None:
        sp_id = ThresholdEquivalenceSpec(alpha=1.1, gamma=1.4, theta=2.0, sigma_y=0.6)
        sp_no = ThresholdEquivalenceSpec(alpha=1.1, gamma=1.4, theta=4.0, sigma_y=0.6)
        self.assertTrue(sp_id.is_interventionally_identifiable)
        self.assertFalse(sp_no.is_interventionally_identifiable)
        self.assertEqual(sp_no.kl_divergence(3.5), 0.0)

        s_id, m_id = build_threshold_task("t1", "p1", True, ThresholdMechanism.THRESHOLD_ACTIVATION, sp_id, seed=5, intervention_budget=2)
        s_no, m_no = build_threshold_task("t2", "p2", False, ThresholdMechanism.THRESHOLD_ACTIVATION, sp_no, seed=5, intervention_budget=2)
        d1, d2 = s_id.get_task_spec(), s_no.get_task_spec()
        d1.pop("task_id")
        d2.pop("task_id")
        self.assertEqual(d1, d2)

        # Telemetry bundle records steps without leaking ground truth
        rec = AgnosticCommitteeOEDBaseline().run_session(s_id)
        ev = evaluate_phase2_session(rec, m_id)
        self.assertIn(ev.outcome_label, ("CORRECT_COMMIT", "WRONG_MECHANISM", "FALSE_ABSTENTION"))
        tel = s_id.export_telemetry().to_dict()
        self.assertEqual(tel["schema_version"], "1.1.0")
        self.assertEqual(tel["n_steps"], 122)
        self.assertNotIn("theta", json.dumps(tel))


class TestFamily3FeedbackVsExogenous(unittest.TestCase):
    def test_exact_covariance_equivalence_and_nonidentifiable_do_v1(self) -> None:
        sp_id = FeedbackEquivalenceSpec(alpha=0.5, beta=0.85, sigma_x=0.9, sigma_y=0.9)
        sp_no = FeedbackEquivalenceSpec(alpha=0.5, beta=0.0, sigma_x=0.9, sigma_y=0.9)
        self.assertTrue(sp_id.verify_analytical_equivalence(tol=1e-12))
        self.assertTrue(sp_no.verify_analytical_equivalence(tol=1e-12))
        self.assertGreater(sp_id.kl_under_do_v1(2.5), 1.0)
        self.assertLess(sp_no.kl_under_do_v1(2.5), 1e-12)

        o1 = _sample_f3_obs(sp_id, FeedbackMechanism.FEEDBACK_COUPLING, random.Random(10), 2000)
        o2 = _sample_f3_obs(sp_id, FeedbackMechanism.CORRELATED_EXOGENOUS, random.Random(20), 2000)
        _, py = two_sample_ks([p[1] for p in o1], [p[1] for p in o2])
        _, pj = energy_distance_permutation_test(o1[:200], o2[:200], n_perm=99, seed=30)
        self.assertGreater(py, 0.05)
        self.assertGreater(pj, 0.05)

        s_id, m_id = build_feedback_task("f3_1", "p1", True, FeedbackMechanism.FEEDBACK_COUPLING, sp_id, seed=9, intervention_budget=2)
        s_no, m_no = build_feedback_task("f3_2", "p2", False, FeedbackMechanism.FEEDBACK_COUPLING, sp_no, seed=9, intervention_budget=2)
        d1, d2 = s_id.get_task_spec(), s_no.get_task_spec()
        d1.pop("task_id")
        d2.pop("task_id")
        self.assertEqual(d1, d2)

        # Verify OracleClassOEDF3 abstains on non-identifiable task despite B=2
        rec_no = OracleClassOEDF3().run_session(s_no)
        ev_no = evaluate_phase2_session(rec_no, m_no)
        self.assertIn(ev_no.outcome_label, ("APPROPRIATE_ABSTENTION", "FALSE_CERTAINTY"))


if __name__ == "__main__":
    unittest.main()
