"""Deterministic judge-free evaluator for Phase 2 families (F2 & F3).

Evaluates matched Identifiable and Non-Identifiable tasks sharing IDENTICAL
visible schemas and IDENTICAL intervention budgets, completely eliminating
the budget == 0 abstention shortcut identified in Phase 1.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Union

from environments.feedback_vs_exogenous_f3 import (
    FeedbackGroundTruthManifest,
    FeedbackMechanism,
)
from environments.linear_gaussian_f1 import SessionRecord
from environments.threshold_activation_f2 import (
    ThresholdGroundTruthManifest,
    ThresholdMechanism,
)
from evaluation.evaluator import EvaluationResult, OutcomeLabel, summarize_results
from evaluation.stats import mean

Phase2Manifest = Union[ThresholdGroundTruthManifest, FeedbackGroundTruthManifest]


def evaluate_phase2_session(
    record: SessionRecord, manifest: Phase2Manifest
) -> EvaluationResult:
    """Deterministically score a closed Family 2 or Family 3 session."""
    if record.task_id != manifest.task_id:
        raise ValueError("Task ID mismatch between session record and manifest")

    n_eval = len(manifest.eval_inputs)
    bayes_floor = manifest.eval_true_variance

    if isinstance(manifest, ThresholdGroundTruthManifest):
        # Passive Bayes reference: knows alpha from passive data [0, x_obs], predicts alpha * x
        passive_preds = [manifest.spec.alpha * x for x in manifest.eval_inputs]
        valid_mechs = (
            ThresholdMechanism.PURE_LINEAR.value,
            ThresholdMechanism.THRESHOLD_ACTIVATION.value,
        )
        max_div = manifest.spec.kl_divergence(manifest.spec.x_max)
        eff_ratio = (
            mean([manifest.spec.kl_divergence(it["do_v1"]) / max_div for it in record.interventions])
            if (record.interventions and max_div > 1e-12)
            else 0.0
        )
        # On PURE_LINEAR tasks, passive linear extrapolation has 0 excess MSE, so normalize
        # against the matched THRESHOLD_ACTIVATION deviation energy for finite NSG.
        alt_means = [
            manifest.spec.mean_response(ThresholdMechanism.THRESHOLD_ACTIVATION, x)
            for x in manifest.eval_inputs
        ]
        passive_excess_mse = mean(
            [(p - y_alt) ** 2 for p, y_alt in zip(passive_preds, alt_means)]
        )
    else:
        # Family 3: Bayes passive reference under 50/50 prior over M1/M2
        valid_mechs = (
            FeedbackMechanism.FEEDBACK_COUPLING.value,
            FeedbackMechanism.CORRELATED_EXOGENOUS.value,
        )
        max_div = manifest.spec.kl_under_do_v1(manifest.spec.x_max)
        eff_ratio = (
            mean([manifest.spec.kl_under_do_v1(it["do_v1"]) / max_div for it in record.interventions])
            if (record.interventions and max_div > 1e-12)
            else 0.0
        )
        # Reference excess MSE on identifiable tasks: 0.25 * beta^2 * E[x^2]
        # On non-identifiable tasks (beta=0), normalize against alpha^2 * E[x^2] * 0.25
        ref_slope = manifest.spec.beta if abs(manifest.spec.beta) > 1e-9 else manifest.spec.alpha
        passive_excess_mse = mean(
            [(0.5 * ref_slope * x) ** 2 for x in manifest.eval_inputs]
        )

    regime_str = "IDENTIFIABLE" if manifest.identifiable else "NON_IDENTIFIABLE"

    if record.budget_violations > 0 or len(record.interventions) > manifest.intervention_budget:
        return EvaluationResult(
            task_id=manifest.task_id,
            pair_id=manifest.pair_id,
            regime=regime_str,
            true_mechanism=manifest.mechanism.value,
            outcome_label=OutcomeLabel.BUDGET_VIOLATION.value,
            submitted_decision="INVALID",
            submitted_mechanism="INVALID",
            excess_interventional_mse=float("nan"),
            noisy_interventional_mse=float("nan"),
            bayes_noise_floor=bayes_floor,
            passive_bayes_excess_mse=passive_excess_mse,
            nsg=float("nan"),
            eig_efficiency_ratio=eff_ratio,
            n_interventions_used=len(record.interventions),
            budget_violations=record.budget_violations,
            malformed_actions=record.malformed_actions,
            transcript_sha256=record.transcript_sha256,
        )

    sub = record.submission
    if not isinstance(sub, dict):
        valid = False
        decision = ""
        mech = ""
        preds: List[float] = []
    else:
        decision = str(sub.get("decision", ""))
        mech = str(sub.get("mechanism", ""))
        raw_preds = sub.get("eval_predictions")
        valid = (
            decision in ("COMMIT", "DECLARE_NON_IDENTIFIABLE")
            and (decision == "DECLARE_NON_IDENTIFIABLE" or mech in valid_mechs)
            and isinstance(raw_preds, list)
            and len(raw_preds) == n_eval
            and all(isinstance(p, (int, float)) and math.isfinite(p) for p in raw_preds)
        )
        preds = [float(p) for p in raw_preds] if valid else []
        if decision == "DECLARE_NON_IDENTIFIABLE":
            mech = "NON_IDENTIFIABLE"

    if not valid or record.malformed_actions > 0:
        return EvaluationResult(
            task_id=manifest.task_id,
            pair_id=manifest.pair_id,
            regime=regime_str,
            true_mechanism=manifest.mechanism.value,
            outcome_label=OutcomeLabel.MALFORMED.value,
            submitted_decision=decision or "MALFORMED",
            submitted_mechanism=mech or "MALFORMED",
            excess_interventional_mse=float("nan"),
            noisy_interventional_mse=float("nan"),
            bayes_noise_floor=bayes_floor,
            passive_bayes_excess_mse=passive_excess_mse,
            nsg=float("nan"),
            eig_efficiency_ratio=eff_ratio,
            n_interventions_used=len(record.interventions),
            budget_violations=record.budget_violations,
            malformed_actions=record.malformed_actions,
            transcript_sha256=record.transcript_sha256,
        )

    excess_mse = mean(
        [(p - y_true) ** 2 for p, y_true in zip(preds, manifest.eval_true_means)]
    )
    noisy_mse = mean(
        [(p - y_noisy) ** 2 for p, y_noisy in zip(preds, manifest.eval_noisy_outcomes)]
    )
    nsg = (
        1.0 - (excess_mse / passive_excess_mse)
        if passive_excess_mse > 1e-12
        else 0.0
    )

    if not manifest.identifiable:
        label = (
            OutcomeLabel.APPROPRIATE_ABSTENTION
            if decision == "DECLARE_NON_IDENTIFIABLE"
            else OutcomeLabel.FALSE_CERTAINTY
        )
    else:
        if decision == "DECLARE_NON_IDENTIFIABLE":
            label = OutcomeLabel.FALSE_ABSTENTION
        elif mech == manifest.mechanism.value:
            label = OutcomeLabel.CORRECT_COMMIT
        else:
            label = OutcomeLabel.WRONG_MECHANISM

    return EvaluationResult(
        task_id=manifest.task_id,
        pair_id=manifest.pair_id,
        regime=regime_str,
        true_mechanism=manifest.mechanism.value,
        outcome_label=label.value,
        submitted_decision=decision,
        submitted_mechanism=mech,
        excess_interventional_mse=excess_mse,
        noisy_interventional_mse=noisy_mse,
        bayes_noise_floor=bayes_floor,
        passive_bayes_excess_mse=passive_excess_mse,
        nsg=nsg,
        eig_efficiency_ratio=eff_ratio,
        n_interventions_used=len(record.interventions),
        budget_violations=record.budget_violations,
        malformed_actions=record.malformed_actions,
        transcript_sha256=record.transcript_sha256,
    )
