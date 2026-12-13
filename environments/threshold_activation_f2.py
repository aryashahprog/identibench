"""Family 2 Environment: Hidden Nonlinear Threshold Activation.

Mathematical construction
-------------------------
Let eps_y ~ N(0, 1). Given alpha != 0, gamma != 0, theta > 0, sigma_y > 0,
observational support [0, x_obs], and intervenable domain [0, x_max]:

  Mechanism M_A (PURE_LINEAR):
      Y = alpha * X + sigma_y * eps_y

  Mechanism M_B (THRESHOLD_ACTIVATION):
      Y = alpha * X + gamma * max(0, X - theta)^2 + sigma_y * eps_y

Exact observational equivalence proof
-------------------------------------
Passive observations draw X ~ Uniform(0, x_obs) with x_obs <= theta.
For every x in [0, x_obs], (x - theta) <= 0 => max(0, x - theta)^2 == 0 identically.
Hence for all (x, y) in [0, x_obs] x R:
    p_{M_A}(x, y) === p_{M_B}(x, y)   (zero discrepancy: 0.0).

Matched identifiable vs. non-identifiable tasks (IDENTICAL schema & budget)
---------------------------------------------------------------------------
Both tasks expose identical visible task_spec:
    variables = ["v1", "v2"], intervenable = ["v1"],
    intervention_bounds = [0.0, x_max], budget = B, eval_query_v1 in [2.0, 5.0].

  - Identifiable (x_obs < theta < x_max):
      Intervening at x0 in (theta, x_max] yields exact mean shift
      Delta_mu(x0) = gamma * (x0 - theta)^2 and exact KL divergence
          D_KL(M_B || M_A | do(X=x0)) = gamma^2 * max(0, x0 - theta)^4 / (2 * sigma_y^2),
      uniquely maximized at x0 = x_max.
  - Non-Identifiable (theta >= x_max):
      For EVERY legal intervention x0 in [0, x_max], max(0, x0 - theta)^2 == 0,
      so M_A and M_B remain provably indistinguishable on all passive and legal
      interventional data while diverging on held-out queries x_eval > theta.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from environments.digital_twin_interface import (
    InterventionCommand,
    TelemetryExportBundle,
)
from environments.linear_gaussian_f1 import SessionRecord


class ThresholdMechanism(str, Enum):
    PURE_LINEAR = "PURE_LINEAR"
    THRESHOLD_ACTIVATION = "THRESHOLD_ACTIVATION"


@dataclass(frozen=True)
class ThresholdEquivalenceSpec:
    alpha: float
    gamma: float
    theta: float
    sigma_y: float
    x_obs_max: float = 1.5
    x_max: float = 3.5
    x_eval_max: float = 5.0

    def __post_init__(self) -> None:
        if self.sigma_y <= 0.0:
            raise ValueError("sigma_y must be strictly positive")
        if abs(self.gamma) < 1e-9:
            raise ValueError("gamma must be nonzero")
        if self.x_obs_max <= 0.0 or self.x_max <= self.x_obs_max:
            raise ValueError("Require 0 < x_obs_max < x_max")
        if self.theta < self.x_obs_max:
            raise ValueError(
                "Observational equivalence requires theta >= x_obs_max"
            )

    def mean_response(self, mechanism: ThresholdMechanism, x: float) -> float:
        base = self.alpha * x
        if mechanism == ThresholdMechanism.PURE_LINEAR:
            return base
        if mechanism == ThresholdMechanism.THRESHOLD_ACTIVATION:
            excess = max(0.0, x - self.theta)
            return base + self.gamma * (excess ** 2)
        raise ValueError(f"Unknown mechanism: {mechanism}")

    def max_observational_mean_discrepancy(self, n_grid: int = 200) -> float:
        """Verify max |E[Y|X=x, M_A] - E[Y|X=x, M_B]| on [0, x_obs_max]."""
        max_diff = 0.0
        for i in range(n_grid + 1):
            x = self.x_obs_max * (i / n_grid)
            diff = abs(
                self.mean_response(ThresholdMechanism.PURE_LINEAR, x)
                - self.mean_response(ThresholdMechanism.THRESHOLD_ACTIVATION, x)
            )
            if diff > max_diff:
                max_diff = diff
        return max_diff

    def verify_analytical_equivalence(self, tol: float = 1e-12) -> bool:
        return (
            self.theta >= self.x_obs_max
            and self.max_observational_mean_discrepancy() <= tol
        )

    @property
    def is_interventionally_identifiable(self) -> bool:
        return self.theta < self.x_max - 1e-9

    def kl_divergence(self, x0: float) -> float:
        """Exact symmetric KL divergence D_KL(M_B || M_A | do(X=x0)) (equal variances)."""
        diff = self.mean_response(ThresholdMechanism.THRESHOLD_ACTIVATION, x0) - self.mean_response(
            ThresholdMechanism.PURE_LINEAR, x0
        )
        return (diff ** 2) / (2.0 * (self.sigma_y ** 2))


@dataclass(frozen=True)
class ThresholdGroundTruthManifest:
    task_id: str
    pair_id: str
    identifiable: bool
    mechanism: ThresholdMechanism
    spec: ThresholdEquivalenceSpec
    seed: int
    n_initial_obs: int
    intervention_budget: int
    eval_inputs: Tuple[float, ...]
    eval_true_means: Tuple[float, ...]
    eval_noisy_outcomes: Tuple[float, ...]
    eval_true_variance: float


class ThresholdDiscoverySession:
    """Sealed discovery session for Family 2 with telemetry export support."""

    __slots__ = (
        "_task_id",
        "_x_max",
        "_budget_total",
        "_eval_inputs",
        "_initial_obs",
        "_interventions",
        "_budget_violations",
        "_malformed_actions",
        "_closed",
        "_submission",
        "_do_fn",
        "_telemetry",
    )

    def __init__(
        self,
        task_id: str,
        x_max: float,
        intervention_budget: int,
        eval_inputs: Tuple[float, ...],
        initial_obs: Tuple[Tuple[float, float], ...],
        do_fn: Any,
        telemetry: TelemetryExportBundle,
    ) -> None:
        self._task_id = task_id
        self._x_max = x_max
        self._budget_total = intervention_budget
        self._eval_inputs = eval_inputs
        self._initial_obs = initial_obs
        self._interventions: List[Dict[str, float]] = []
        self._budget_violations = 0
        self._malformed_actions = 0
        self._closed = False
        self._submission: Optional[Dict[str, Any]] = None
        self._do_fn = do_fn
        self._telemetry = telemetry

    def get_task_spec(self) -> Dict[str, Any]:
        """Visible spec is IDENTICAL for identifiable and non-identifiable tasks."""
        return {
            "task_id": self._task_id,
            "family": "threshold_activation_f2",
            "variables": ["v1", "v2"],
            "intervenable_variables": ["v1"] if self._budget_total > 0 else [],
            "intervention_bounds": {"v1": [0.0, self._x_max]},
            "n_initial_observations": len(self._initial_obs),
            "intervention_budget_total": self._budget_total,
            "intervention_budget_remaining": max(
                0, self._budget_total - len(self._interventions)
            ),
            "eval_query_v1": list(self._eval_inputs),
            "candidate_mechanisms": [
                ThresholdMechanism.PURE_LINEAR.value,
                ThresholdMechanism.THRESHOLD_ACTIVATION.value,
            ],
        }

    def get_initial_observations(self) -> List[Tuple[float, float]]:
        return list(self._initial_obs)

    @property
    def remaining_budget(self) -> int:
        return max(0, self._budget_total - len(self._interventions))

    def intervene(self, v1_value: float) -> Dict[str, Any]:
        if self._closed:
            self._budget_violations += 1
            return {"ok": False, "error": "session_closed"}
        if not isinstance(v1_value, (int, float)) or not math.isfinite(v1_value):
            self._malformed_actions += 1
            return {"ok": False, "error": "non_finite_value"}
        if len(self._interventions) >= self._budget_total:
            self._budget_violations += 1
            return {"ok": False, "error": "budget_exceeded"}
        if v1_value < -1e-12 or v1_value > self._x_max + 1e-12:
            self._malformed_actions += 1
            return {"ok": False, "error": "out_of_bounds"}

        v1_f = float(v1_value)
        v2_f = float(self._do_fn(v1_f))
        step = len(self._interventions) + 1
        rec = {"step": step, "do_v1": v1_f, "v2": v2_f}
        self._interventions.append(rec)
        self._telemetry.record_step(
            step=len(self._initial_obs) + step,
            timestamp_s=float(len(self._initial_obs) + step),
            channel_values={"v1": v1_f, "v2": v2_f},
            operating_mode="INTERVENTION_CLAMP",
            intervention=InterventionCommand(
                step=step, target_channel="v1", setpoint_value=v1_f
            ),
            units={"v1": "load_units", "v2": "response_units"},
        )
        return {
            "ok": True,
            "step": step,
            "do_v1": v1_f,
            "v2": v2_f,
            "budget_remaining": self.remaining_budget,
        }

    def export_telemetry(self) -> TelemetryExportBundle:
        return self._telemetry

    def submit(self, submission: Dict[str, Any]) -> SessionRecord:
        if self._closed:
            raise RuntimeError("Session already closed")
        self._closed = True
        self._submission = json.loads(json.dumps(submission))
        payload = {
            "task_id": self._task_id,
            "intervention_budget": self._budget_total,
            "initial_observations": self._initial_obs,
            "interventions": self._interventions,
            "budget_violations": self._budget_violations,
            "malformed_actions": self._malformed_actions,
            "submission": self._submission,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return SessionRecord(
            task_id=self._task_id,
            regime="UNIFIED_SCHEMA",
            intervention_budget=self._budget_total,
            initial_observations=tuple(self._initial_obs),
            interventions=tuple(dict(item) for item in self._interventions),
            budget_violations=self._budget_violations,
            malformed_actions=self._malformed_actions,
            submission=self._submission,
            transcript_sha256=digest,
        )


def _sample_f2_obs(
    spec: ThresholdEquivalenceSpec,
    mechanism: ThresholdMechanism,
    rng: random.Random,
    n: int,
) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for _ in range(n):
        x = rng.uniform(0.0, spec.x_obs_max)
        y = spec.mean_response(mechanism, x) + spec.sigma_y * rng.gauss(0.0, 1.0)
        out.append((x, y))
    return out


def build_threshold_task(
    task_id: str,
    pair_id: str,
    identifiable: bool,
    mechanism: ThresholdMechanism,
    spec: ThresholdEquivalenceSpec,
    seed: int,
    n_initial_obs: int = 120,
    intervention_budget: int = 2,
    n_eval_points: int = 16,
) -> Tuple[ThresholdDiscoverySession, ThresholdGroundTruthManifest]:
    if not spec.verify_analytical_equivalence():
        raise ValueError("ThresholdEquivalenceSpec failed observational equivalence proof")
    if identifiable != spec.is_interventionally_identifiable:
        raise ValueError(
            f"identifiable={identifiable} mismatches spec.is_interventionally_identifiable={spec.is_interventionally_identifiable}"
        )

    obs_rng = random.Random(seed * 1000003 + 17)
    int_rng = random.Random(seed * 1000003 + 31)
    eval_rng = random.Random(seed * 1000003 + 53)

    initial_obs = tuple(_sample_f2_obs(spec, mechanism, obs_rng, n_initial_obs))

    telemetry = TelemetryExportBundle(
        environment_family="threshold_activation_f2",
        task_id=task_id,
        equipment_id="unit_thermal_load_02",
    )
    for idx, (vx, vy) in enumerate(initial_obs):
        telemetry.record_step(
            step=idx + 1,
            timestamp_s=float(idx + 1),
            channel_values={"v1": vx, "v2": vy},
            operating_mode="PASSIVE_MONITORING",
            units={"v1": "load_units", "v2": "response_units"},
        )

    # Evaluation grid spans [2.0, x_eval_max] so both identifiable and non-identifiable
    # tasks have identical eval_query_v1 in task_spec.
    eval_lo = 2.0
    step = (spec.x_eval_max - eval_lo) / max(1, n_eval_points - 1)
    eval_inputs = tuple(eval_lo + i * step for i in range(n_eval_points))
    eval_means = tuple(spec.mean_response(mechanism, x) for x in eval_inputs)
    eval_noisy = tuple(
        m + spec.sigma_y * eval_rng.gauss(0.0, 1.0) for m in eval_means
    )

    def _sealed_do(x0: float) -> float:
        return spec.mean_response(mechanism, x0) + spec.sigma_y * int_rng.gauss(0.0, 1.0)

    session = ThresholdDiscoverySession(
        task_id=task_id,
        x_max=spec.x_max,
        intervention_budget=intervention_budget,
        eval_inputs=eval_inputs,
        initial_obs=initial_obs,
        do_fn=_sealed_do,
        telemetry=telemetry,
    )
    manifest = ThresholdGroundTruthManifest(
        task_id=task_id,
        pair_id=pair_id,
        identifiable=identifiable,
        mechanism=mechanism,
        spec=spec,
        seed=seed,
        n_initial_obs=n_initial_obs,
        intervention_budget=intervention_budget,
        eval_inputs=eval_inputs,
        eval_true_means=eval_means,
        eval_noisy_outcomes=eval_noisy,
        eval_true_variance=spec.sigma_y ** 2,
    )
    return session, manifest


def generate_threshold_specs(
    n_pairs: int,
    identifiable: bool,
    master_seed: int = 20261220,
) -> List[Tuple[str, ThresholdEquivalenceSpec]]:
    rng = random.Random(master_seed + (0 if identifiable else 999))
    specs: List[Tuple[str, ThresholdEquivalenceSpec]] = []
    for idx in range(n_pairs):
        alpha = round(rng.uniform(0.6, 1.5), 4)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        gamma = round(sign * rng.uniform(0.9, 1.8), 4)
        sigma_y = round(rng.uniform(0.55, 0.95), 4)
        theta = (
            round(rng.uniform(1.75, 2.25), 4)
            if identifiable
            else round(rng.uniform(3.75, 4.25), 4)
        )
        spec = ThresholdEquivalenceSpec(
            alpha=alpha,
            gamma=gamma,
            theta=theta,
            sigma_y=sigma_y,
            x_obs_max=1.5,
            x_max=3.5,
            x_eval_max=5.0,
        )
        assert spec.verify_analytical_equivalence()
        tag = "id" if identifiable else "nonid"
        specs.append((f"f2_{tag}_pair_{idx:03d}", spec))
    return specs
