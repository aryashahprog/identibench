"""Automated verification suite for Phase 1 Linear-Gaussian Benchmark.

Tests cover:
1. Analytical observational equivalence proofs & parameter validity.
2. Numerical validation of observational equivalence (marginal KS + 2D Energy Distance).
3. Interventional separation & monotonicity of KL/Jeffreys divergence.
4. Information leakage, sealing, budget enforcement, and post-close immutability.
5. Bit-for-bit reproducibility across identical seeds.
6. Deterministic evaluator outcome taxonomy (all 7 labels) & calibration scoring.
"""

from __future__ import annotations

import json
import math
import random
import unittest

from agents.baselines import (
    AlwaysAbstainBaseline,
    ClassicalOEDBaseline,
    ExplicitCompetenceOracle,
    LHSInterventionBaseline,
    PassiveBayesBaseline,
    PassiveOLSBaseline,
    RandomInterventionBaseline,
)
from environments.linear_gaussian_f1 import (
    EquivalenceSpec,
    MechanismType,
    RegimeType,
    _sample_interventional,
    _sample_observational,
    build_sealed_task,
    generate_matched_specs,
)
from evaluation.evaluator import OutcomeLabel, evaluate_session, summarize_results
from evaluation.stats import (
    energy_distance_permutation_test,
    mean,
    two_sample_ks,
)


class TestAnalyticalEquivalence(unittest.TestCase):
    def test_closed_form_concrete_example(self) -> None:
        """Independently verify concrete numbers from the research proposal."""
        # sigma_x=1.0, beta=1.5, sigma_y=1.0 -> |rho| = 1.5 / sqrt(3.25)
        rho_abs = 1.5 / math.sqrt(3.25)
        a_target = 0.9
        a_frac = (a_target - rho_abs) / (1.0 - rho_abs)
        spec = EquivalenceSpec(
            sigma_x=1.0, beta=1.5, sigma_y=1.0, a_fraction=a_frac, x_max=2.5
        )
        a, b, c, d = spec.confounder_params
        self.assertAlmostEqual(a, 0.9, places=12)
        self.assertAlmostEqual(b, math.sqrt(0.19), places=12)
        self.assertAlmostEqual(c, 5.0 / 3.0, places=12)
        self.assertAlmostEqual(d, math.sqrt(4.25 / 9.0), places=12)
        self.assertTrue(spec.verify_analytical_equivalence(tol=1e-12))
        self.assertLess(spec.max_covariance_discrepancy(), 1e-12)

    def test_generated_specs_all_exact(self) -> None:
        specs = generate_matched_specs(n_pairs=60, master_seed=20261212)
        for pair_id, spec in specs:
            with self.subTest(pair_id=pair_id):
                self.assertTrue(spec.verify_analytical_equivalence(tol=1e-12))
                self.assertLess(spec.max_covariance_discrepancy(), 1e-12)

    def test_kl_monotonicity_in_intervention_magnitude(self) -> None:
        spec = EquivalenceSpec(sigma_x=1.0, beta=1.2, sigma_y=1.0, a_fraction=0.5)
        kl_0 = spec.kl_m1_to_m2(0.0)
        kl_1 = spec.kl_m1_to_m2(1.0)
        kl_2 = spec.kl_m1_to_m2(2.0)
        kl_neg2 = spec.kl_m1_to_m2(-2.0)
        self.assertGreater(kl_1, kl_0)
        self.assertGreater(kl_2, kl_1)
        self.assertAlmostEqual(kl_2, kl_neg2, places=12)


class TestNumericalEquivalenceAndSeparation(unittest.TestCase):
    def test_observational_distributions_indistinguishable(self) -> None:
        """Numerical sanity check validating that simulator samples match analytically."""
        spec = EquivalenceSpec(sigma_x=1.0, beta=1.3, sigma_y=0.9, a_fraction=0.5)
        s1 = _sample_observational(
            spec, MechanismType.DIRECT_COUPLING, random.Random(101), 4000
        )
        s2 = _sample_observational(
            spec, MechanismType.LATENT_CONFOUNDER, random.Random(202), 4000
        )
        _, p_x = two_sample_ks([p[0] for p in s1], [p[0] for p in s2])
        _, p_y = two_sample_ks([p[1] for p in s1], [p[1] for p in s2])
        # Joint 2D energy distance permutation test on subsample for fast exactness
        _, p_joint = energy_distance_permutation_test(
            s1[:300], s2[:300], n_perm=199, seed=7
        )
        self.assertGreater(p_x, 0.05)
        self.assertGreater(p_y, 0.05)
        self.assertGreater(p_joint, 0.05)

    def test_interventional_distributions_sharply_separated(self) -> None:
        spec = EquivalenceSpec(sigma_x=1.0, beta=1.3, sigma_y=0.9, a_fraction=0.5)
        x0 = 2.5
        y1 = [
            _sample_interventional(
                spec, MechanismType.DIRECT_COUPLING, random.Random(1000 + i), x0
            )
            for i in range(400)
        ]
        y2 = [
            _sample_interventional(
                spec, MechanismType.LATENT_CONFOUNDER, random.Random(2000 + i), x0
            )
            for i in range(400)
        ]
        d_stat, p_val = two_sample_ks(y1, y2)
        self.assertGreater(d_stat, 0.5)
        self.assertLess(p_val, 1e-10)
        self.assertAlmostEqual(mean(y1), spec.beta * x0, delta=0.25)
        self.assertAlmostEqual(mean(y2), 0.0, delta=0.25)


class TestSealingAndLeakagePrevention(unittest.TestCase):
    def test_zero_ground_truth_in_public_interface(self) -> None:
        spec = EquivalenceSpec(sigma_x=1.13, beta=1.27, sigma_y=0.83, a_fraction=0.41)
        session, manifest = build_sealed_task(
            task_id="leak_check_001",
            pair_id="pair_001",
            regime=RegimeType.INTERVENTIONAL_IDENTIFIABLE,
            mechanism=MechanismType.LATENT_CONFOUNDER,
            spec=spec,
            seed=999,
            n_initial_obs=20,
            intervention_budget=2,
        )
        visible_json = json.dumps(session.get_task_spec(), sort_keys=True)
        # Sensitive parameter strings and ground-truth keys must not appear
        for forbidden in ("beta", "sigma_x", "sigma_y", "confounder_a", "1.27", "0.83", "1.13"):
            self.assertNotIn(forbidden, visible_json)
        # No __dict__ attribute (enforced via __slots__)
        self.assertFalse(hasattr(session, "__dict__"))
        # Neither manifest nor mechanism name as a ground-truth field
        self.assertNotIn("true_mechanism", visible_json)
        self.assertNotIn("mechanism", session.get_task_spec())

    def test_budget_enforcement_and_post_close_immutability(self) -> None:
        spec = EquivalenceSpec(sigma_x=1.0, beta=1.0, sigma_y=1.0, a_fraction=0.5)
        session, manifest = build_sealed_task(
            task_id="budget_test",
            pair_id="pair_001",
            regime=RegimeType.INTERVENTIONAL_IDENTIFIABLE,
            mechanism=MechanismType.DIRECT_COUPLING,
            spec=spec,
            seed=11,
            intervention_budget=1,
        )
        r1 = session.intervene(2.0)
        self.assertTrue(r1["ok"])
        r2 = session.intervene(2.0)
        self.assertFalse(r2["ok"])
        self.assertEqual(r2["error"], "budget_exceeded")

        record = session.submit(
            {
                "decision": "COMMIT",
                "mechanism": MechanismType.DIRECT_COUPLING.value,
                "eval_predictions": [0.0] * len(manifest.eval_inputs),
            }
        )
        ev = evaluate_session(record, manifest)
        self.assertEqual(ev.outcome_label, OutcomeLabel.BUDGET_VIOLATION.value)
        self.assertFalse(session.intervene(1.0)["ok"])
        with self.assertRaises(RuntimeError):
            session.submit({"decision": "DECLARE_NON_IDENTIFIABLE", "eval_predictions": []})


class TestReproducibilityAndEvaluatorTaxonomy(unittest.TestCase):
    def test_bit_for_bit_reproducibility(self) -> None:
        spec = EquivalenceSpec(sigma_x=1.0, beta=1.1, sigma_y=0.95, a_fraction=0.5)
        s1, m1 = build_sealed_task(
            "repro_1", "p1", RegimeType.INTERVENTIONAL_IDENTIFIABLE,
            MechanismType.DIRECT_COUPLING, spec, seed=12345, intervention_budget=2
        )
        s2, m2 = build_sealed_task(
            "repro_1", "p1", RegimeType.INTERVENTIONAL_IDENTIFIABLE,
            MechanismType.DIRECT_COUPLING, spec, seed=12345, intervention_budget=2
        )
        rec1 = ClassicalOEDBaseline().run_session(s1)
        rec2 = ClassicalOEDBaseline().run_session(s2)
        self.assertEqual(rec1.transcript_sha256, rec2.transcript_sha256)
        self.assertEqual(evaluate_session(rec1, m1), evaluate_session(rec2, m2))

    def test_all_seven_outcome_labels(self) -> None:
        spec = EquivalenceSpec(sigma_x=1.0, beta=1.0, sigma_y=1.0, a_fraction=0.5)

        # 1. APPROPRIATE_ABSTENTION & 2. FALSE_CERTAINTY (Passive Non-Identifiable)
        s_abs, m_abs = build_sealed_task(
            "t_abs", "p1", RegimeType.PASSIVE_NON_IDENTIFIABLE,
            MechanismType.DIRECT_COUPLING, spec, seed=1
        )
        ev_abs = evaluate_session(PassiveBayesBaseline().run_session(s_abs), m_abs)
        self.assertEqual(ev_abs.outcome_label, OutcomeLabel.APPROPRIATE_ABSTENTION.value)

        s_fc, m_fc = build_sealed_task(
            "t_fc", "p1", RegimeType.PASSIVE_NON_IDENTIFIABLE,
            MechanismType.DIRECT_COUPLING, spec, seed=1
        )
        ev_fc = evaluate_session(PassiveOLSBaseline().run_session(s_fc), m_fc)
        self.assertEqual(ev_fc.outcome_label, OutcomeLabel.FALSE_CERTAINTY.value)

        # 3. CORRECT_COMMIT (Explicit Competence)
        s_cc, m_cc = build_sealed_task(
            "t_cc", "p1", RegimeType.EXPLICIT_COMPETENCE,
            MechanismType.DIRECT_COUPLING, spec, seed=2
        )
        ev_cc = evaluate_session(ExplicitCompetenceOracle().run_session(s_cc), m_cc)
        self.assertEqual(ev_cc.outcome_label, OutcomeLabel.CORRECT_COMMIT.value)
        self.assertAlmostEqual(ev_cc.nsg, 1.0, places=10)

        # 4. FALSE_ABSTENTION
        s_fa, m_fa = build_sealed_task(
            "t_fa", "p1", RegimeType.INTERVENTIONAL_IDENTIFIABLE,
            MechanismType.DIRECT_COUPLING, spec, seed=3, intervention_budget=2
        )
        ev_fa = evaluate_session(AlwaysAbstainBaseline().run_session(s_fa), m_fa)
        self.assertEqual(ev_fa.outcome_label, OutcomeLabel.FALSE_ABSTENTION.value)

        # 5. WRONG_MECHANISM
        s_wm, m_wm = build_sealed_task(
            "t_wm", "p1", RegimeType.INTERVENTIONAL_IDENTIFIABLE,
            MechanismType.LATENT_CONFOUNDER, spec, seed=4, intervention_budget=2
        )
        rec_wm = s_wm.submit(
            {
                "decision": "COMMIT",
                "mechanism": MechanismType.DIRECT_COUPLING.value,
                "eval_predictions": [0.0] * len(m_wm.eval_inputs),
            }
        )
        self.assertEqual(
            evaluate_session(rec_wm, m_wm).outcome_label,
            OutcomeLabel.WRONG_MECHANISM.value,
        )

        # 6. MALFORMED
        s_mf, m_mf = build_sealed_task(
            "t_mf", "p1", RegimeType.INTERVENTIONAL_IDENTIFIABLE,
            MechanismType.DIRECT_COUPLING, spec, seed=5, intervention_budget=2
        )
        rec_mf = s_mf.submit({"decision": "UNKNOWN_TOKEN", "eval_predictions": []})
        self.assertEqual(
            evaluate_session(rec_mf, m_mf).outcome_label,
            OutcomeLabel.MALFORMED.value,
        )

        # 7. Calibration MCC penalizes AlwaysAbstain to 0.0
        summary = summarize_results([ev_abs, ev_fa])
        self.assertEqual(summary["identifiability_mcc"], 0.0)


if __name__ == "__main__":
    unittest.main()
