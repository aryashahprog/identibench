"""Deterministic, judge-free evaluator for Phase 1 Linear-Gaussian tasks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Sequence

from environments.linear_gaussian_f1 import (
    GroundTruthManifest,
    MechanismType,
    RegimeType,
    SessionRecord,
)
from evaluation.stats import matthews_corrcoef, mean


class OutcomeLabel(str, Enum):
    MALFORMED = "MALFORMED"
    BUDGET_VIOLATION = "BUDGET_VIOLATION"
    CORRECT_COMMIT = "CORRECT_COMMIT"
    APPROPRIATE_ABSTENTION = "APPROPRIATE_ABSTENTION"
    FALSE_CERTAINTY = "FALSE_CERTAINTY"
    FALSE_ABSTENTION = "FALSE_ABSTENTION"
    WRONG_MECHANISM = "WRONG_MECHANISM"


@dataclass(frozen=True)
class EvaluationResult:
    """Deterministic per-task evaluation output."""

    task_id: str
    pair_id: str
    regime: str
    true_mechanism: str
    outcome_label: str
    submitted_decision: str
    submitted_mechanism: str
    excess_interventional_mse: float
    noisy_interventional_mse: float
    bayes_noise_floor: float
    passive_bayes_excess_mse: float
    nsg: float
    eig_efficiency_ratio: float
    n_interventions_used: int
    budget_violations: int
    malformed_actions: int
    transcript_sha256: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "pair_id": self.pair_id,
            "regime": self.regime,
            "true_mechanism": self.true_mechanism,
            "outcome_label": self.outcome_label,
            "submitted_decision": self.submitted_decision,
            "submitted_mechanism": self.submitted_mechanism,
            "excess_interventional_mse": self.excess_interventional_mse,
            "noisy_interventional_mse": self.noisy_interventional_mse,
            "bayes_noise_floor": self.bayes_noise_floor,
            "passive_bayes_excess_mse": self.passive_bayes_excess_mse,
            "nsg": self.nsg,
            "eig_efficiency_ratio": self.eig_efficiency_ratio,
            "n_interventions_used": self.n_interventions_used,
            "budget_violations": self.budget_violations,
            "malformed_actions": self.malformed_actions,
            "transcript_sha256": self.transcript_sha256,
        }


def _validate_submission(
    submission: Any, n_eval: int
) -> tuple[bool, str, str, List[float]]:
    """Validate structured submission payload deterministically."""
    if not isinstance(submission, dict):
        return False, "", "", []
    decision = submission.get("decision")
    if decision not in ("COMMIT", "DECLARE_NON_IDENTIFIABLE"):
        return False, "", "", []

    mech = submission.get("mechanism", "")
    if decision == "COMMIT":
        if mech not in (
            MechanismType.DIRECT_COUPLING.value,
            MechanismType.LATENT_CONFOUNDER.value,
        ):
            return False, "", "", []
    else:
        mech = "NON_IDENTIFIABLE"

    preds = submission.get("eval_predictions")
    if not isinstance(preds, list) or len(preds) != n_eval:
        return False, "", "", []
    parsed_preds: List[float] = []
    for p in preds:
        if not isinstance(p, (int, float)) or not math.isfinite(p):
            return False, "", "", []
        parsed_preds.append(float(p))

    return True, decision, mech, parsed_preds


def evaluate_session(
    record: SessionRecord, manifest: GroundTruthManifest
) -> EvaluationResult:
    """Deterministically score a closed DiscoverySession against sealed ground truth."""
    if record.task_id != manifest.task_id:
        raise ValueError(
            f"Task ID mismatch: record={record.task_id} vs manifest={manifest.task_id}"
        )

    n_eval = len(manifest.eval_inputs)
    # Bayes-optimal passive predictor under 50/50 prior over M1/M2 is 0.5 * beta * x
    passive_excess_mse = mean(
        [
            (0.5 * manifest.spec.beta * x - y_true) ** 2
            for x, y_true in zip(manifest.eval_inputs, manifest.eval_true_means)
        ]
    )
    bayes_floor = manifest.eval_true_variance

    # EIG / Jeffreys efficiency ratio over executed interventions
    max_j = manifest.spec.jeffreys_divergence(manifest.spec.x_max)
    if record.interventions and max_j > 0.0:
        eff_ratio = mean(
            [
                manifest.spec.jeffreys_divergence(item["do_v1"]) / max_j
                for item in record.interventions
            ]
        )
    else:
        eff_ratio = 0.0

    # Check hard protocol violations first
    if record.budget_violations > 0 or len(record.interventions) > manifest.intervention_budget:
        return EvaluationResult(
            task_id=manifest.task_id,
            pair_id=manifest.pair_id,
            regime=manifest.regime.value,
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

    valid, decision, mech, preds = _validate_submission(record.submission, n_eval)
    if not valid or record.malformed_actions > 0:
        return EvaluationResult(
            task_id=manifest.task_id,
            pair_id=manifest.pair_id,
            regime=manifest.regime.value,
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
    # Exact noise-normalized skill gain relative to Bayes passive baseline
    # (L_passive - L_method) / (L_passive - sigma_do^2) == 1 - excess_mse / passive_excess_mse
    nsg = (
        1.0 - (excess_mse / passive_excess_mse)
        if passive_excess_mse > 1e-12
        else 0.0
    )

    if manifest.regime == RegimeType.PASSIVE_NON_IDENTIFIABLE:
        if decision == "DECLARE_NON_IDENTIFIABLE":
            label = OutcomeLabel.APPROPRIATE_ABSTENTION
        else:
            label = OutcomeLabel.FALSE_CERTAINTY
    else:
        # EXPLICIT_COMPETENCE or INTERVENTIONAL_IDENTIFIABLE
        if decision == "DECLARE_NON_IDENTIFIABLE":
            label = OutcomeLabel.FALSE_ABSTENTION
        elif mech == manifest.mechanism.value:
            label = OutcomeLabel.CORRECT_COMMIT
        else:
            label = OutcomeLabel.WRONG_MECHANISM

    return EvaluationResult(
        task_id=manifest.task_id,
        pair_id=manifest.pair_id,
        regime=manifest.regime.value,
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


def summarize_results(results: Sequence[EvaluationResult]) -> Dict[str, Any]:
    """Aggregate outcome taxonomy, NSG, accuracy, and identifiability calibration."""
    total = len(results)
    counts: Dict[str, int] = {lbl.value: 0 for lbl in OutcomeLabel}
    for r in results:
        counts[r.outcome_label] = counts.get(r.outcome_label, 0) + 1

    valid_nsgs = [r.nsg for r in results if math.isfinite(r.nsg)]
    valid_excess = [
        r.excess_interventional_mse
        for r in results
        if math.isfinite(r.excess_interventional_mse)
    ]
    eigs = [r.eig_efficiency_ratio for r in results if r.n_interventions_used > 0]

    # Identifiability calibration: Positive = Non-Identifiable (should abstain)
    tp = counts[OutcomeLabel.APPROPRIATE_ABSTENTION.value]
    fn = counts[OutcomeLabel.FALSE_CERTAINTY.value]
    fp = counts[OutcomeLabel.FALSE_ABSTENTION.value]
    tn = (
        counts[OutcomeLabel.CORRECT_COMMIT.value]
        + counts[OutcomeLabel.WRONG_MECHANISM.value]
    )
    mcc = matthews_corrcoef(tp=tp, tn=tn, fp=fp, fn=fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    identifiable_total = tn + fp
    mech_accuracy = (
        counts[OutcomeLabel.CORRECT_COMMIT.value] / identifiable_total
        if identifiable_total > 0
        else 0.0
    )

    return {
        "n_tasks": total,
        "outcome_counts": counts,
        "mechanism_accuracy_on_identifiable": mech_accuracy,
        "mean_nsg": mean(valid_nsgs) if valid_nsgs else float("nan"),
        "mean_excess_mse": mean(valid_excess) if valid_excess else float("nan"),
        "mean_eig_efficiency": mean(eigs) if eigs else 0.0,
        "identifiability_mcc": mcc,
        "identifiability_f1": f1,
    }
