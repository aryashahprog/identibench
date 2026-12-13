"""Family 3 Environment: Hidden Feedback Coupling vs. Correlated Exogenous Drive.

Mathematical construction
-------------------------
Let eps_x, eps_y ~ N(0, 1) independently. Consider two competing equilibrium
mechanisms on continuous sensor channels (v1, v2) = (X, Y):

  Mechanism M1 (FEEDBACK_COUPLING):
      X = alpha * Y + sigma_x * eps_x
      Y = beta  * X + sigma_y * eps_y
      with |alpha * beta| < 1 (unique stable equilibrium).

  Exact reduced form:
      X = (sigma_x * eps_x + alpha * sigma_y * eps_y) / (1 - alpha * beta)
      Y = (beta * sigma_x * eps_x + sigma_y * eps_y)  / (1 - alpha * beta)

  Exact observational covariance Sigma(M1):
      Sigma_11 = (sigma_x^2 + alpha^2 * sigma_y^2) / (1 - alpha * beta)^2
      Sigma_12 = (beta * sigma_x^2 + alpha * sigma_y^2) / (1 - alpha * beta)^2
      Sigma_22 = (beta^2 * sigma_x^2 + sigma_y^2) / (1 - alpha * beta)^2
      det(Sigma) = (sigma_x^2 * sigma_y^2) / (1 - alpha * beta)^2 > 0.

  Mechanism M2 (CORRELATED_EXOGENOUS):
      Zero internal feedback (alpha = 0, beta = 0); driven purely by correlated
      exogenous disturbances (W_X, W_Y) = L * (eta_1, eta_2)^T where L is the
      exact lower-triangular Cholesky factor L L^T = Sigma(M1).

Exact observational equivalence proof
-------------------------------------
Because both (X, Y) are centered bivariate Gaussian with Sigma(M2) = L L^T = Sigma(M1),
p_{M1}(x, y) === p_{M2}(x, y) for all (x, y) in R^2.

Matched identifiable vs. non-identifiable tasks (IDENTICAL schema & budget)
---------------------------------------------------------------------------
Both tasks expose IDENTICAL task_spec:
    variables = ["v1", "v2"], intervenable_variables = ["v1"],
    intervention_bounds = {"v1": [-x_max, x_max]}, budget = B, eval_query_v1.

  - Identifiable (beta != 0, alpha != 0):
      Under do(v1 = x0):
          M1: v2 | do(v1 = x0) ~ N(beta * x0, sigma_y^2)
          M2: v2 | do(v1 = x0) ~ N(0, Sigma_22)
      Intervening at |x0| = x_max maximizes KL divergence and cleanly separates M1 vs M2.
  - Non-Identifiable (beta == 0, alpha != 0 — pure reverse feedback v2 -> v1):
      Observational covariance is non-diagonal (Sigma_12 = alpha * sigma_y^2 != 0),
      so M1' and M2' have identical non-trivial observational correlation.
      Yet under EVERY legal intervention do(v1 = x0), clamping v1 cuts the
      reverse edge v2 -> v1, yielding:
          M1': v2 | do(v1 = x0) ~ N(0, sigma_y^2) == N(0, Sigma_22)
          M2': v2 | do(v1 = x0) ~ N(0, Sigma_22)
      Thus M1' and M2' are PROVABLY INDISTINGUISHABLE under all passive data AND
      all legal do(v1) interventions (identical budget & schema!), while differing
      on reverse interventions do(v2 = y0).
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


class FeedbackMechanism(str, Enum):
    FEEDBACK_COUPLING = "FEEDBACK_COUPLING"
    CORRELATED_EXOGENOUS = "CORRELATED_EXOGENOUS"


@dataclass(frozen=True)
class FeedbackEquivalenceSpec:
    alpha: float  # Reverse coupling v2 -> v1
    beta: float   # Forward coupling v1 -> v2 (0.0 for non-identifiable under do(v1))
    sigma_x: float
    sigma_y: float
    x_max: float = 2.5

    def __post_init__(self) -> None:
        if self.sigma_x <= 0.0 or self.sigma_y <= 0.0:
            raise ValueError("Noise stds must be strictly positive")
        if abs(self.alpha * self.beta) >= 0.85:
            raise ValueError("Require |alpha * beta| < 0.85 for well-conditioned equilibrium")
        if abs(self.alpha) < 1e-9:
            raise ValueError("alpha must be nonzero so observational correlation is non-trivial")

    def analytical_covariance_m1(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        denom = (1.0 - self.alpha * self.beta) ** 2
        sx2 = self.sigma_x ** 2
        sy2 = self.sigma_y ** 2
        s11 = (sx2 + (self.alpha ** 2) * sy2) / denom
        s12 = (self.beta * sx2 + self.alpha * sy2) / denom
        s22 = ((self.beta ** 2) * sx2 + sy2) / denom
        return ((s11, s12), (s12, s22))

    def cholesky_m2(self) -> Tuple[float, float, float]:
        """Return (L11, L21, L22) such that L L^T == Sigma(M1)."""
        (s11, s12), (_, s22) = self.analytical_covariance_m1()
        l11 = math.sqrt(s11)
        l21 = s12 / l11
        l22_sq = s22 - l21 * l21
        if l22_sq <= 0.0:
            raise ValueError(f"Non-positive definite covariance: l22_sq={l22_sq}")
        return (l11, l21, math.sqrt(l22_sq))

    def analytical_covariance_m2(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        l11, l21, l22 = self.cholesky_m2()
        return (
            (l11 * l11, l11 * l21),
            (l11 * l21, l21 * l21 + l22 * l22),
        )

    def max_covariance_discrepancy(self) -> float:
        s1 = self.analytical_covariance_m1()
        s2 = self.analytical_covariance_m2()
        return max(abs(s1[i][j] - s2[i][j]) for i in range(2) for j in range(2))

    def verify_analytical_equivalence(self, tol: float = 1e-12) -> bool:
        return self.max_covariance_discrepancy() <= tol

    @property
    def is_identifiable_under_do_v1(self) -> bool:
        return abs(self.beta) > 1e-9

    def interventional_v2_given_do_v1(
        self, mechanism: FeedbackMechanism, x0: float
    ) -> Tuple[float, float]:
        """Exact (mean, var) of v2 | do(v1 = x0)."""
        if mechanism == FeedbackMechanism.FEEDBACK_COUPLING:
            return (self.beta * x0, self.sigma_y ** 2)
        if mechanism == FeedbackMechanism.CORRELATED_EXOGENOUS:
            (_, _), (_, s22) = self.analytical_covariance_m1()
            return (0.0, s22)
        raise ValueError(f"Unknown mechanism: {mechanism}")

    def kl_under_do_v1(self, x0: float) -> float:
        """Symmetric Jeffreys divergence under do(v1 = x0) (identically 0 when beta == 0)."""
        mu1, v1 = self.interventional_v2_given_do_v1(FeedbackMechanism.FEEDBACK_COUPLING, x0)
        mu2, v2 = self.interventional_v2_given_do_v1(FeedbackMechanism.CORRELATED_EXOGENOUS, x0)
        kl12 = 0.5 * ((v1 + (mu1 - mu2) ** 2) / v2 - 1.0 + math.log(v2 / v1))
        kl21 = 0.5 * ((v2 + (mu2 - mu1) ** 2) / v1 - 1.0 + math.log(v1 / v2))
        return 0.5 * (kl12 + kl21)


@dataclass(frozen=True)
class FeedbackGroundTruthManifest:
    task_id: str
    pair_id: str
    identifiable: bool
    mechanism: FeedbackMechanism
    spec: FeedbackEquivalenceSpec
    seed: int
    n_initial_obs: int
    intervention_budget: int
    eval_inputs: Tuple[float, ...]
    eval_true_means: Tuple[float, ...]
    eval_noisy_outcomes: Tuple[float, ...]
    eval_true_variance: float


class FeedbackDiscoverySession:
    """Sealed discovery session for Family 3 with digital-twin telemetry export."""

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
            "family": "feedback_vs_exogenous_f3",
            "variables": ["v1", "v2"],
            "intervenable_variables": ["v1"] if self._budget_total > 0 else [],
            "intervention_bounds": {"v1": [-self._x_max, self._x_max]},
            "n_initial_observations": len(self._initial_obs),
            "intervention_budget_total": self._budget_total,
            "intervention_budget_remaining": max(
                0, self._budget_total - len(self._interventions)
            ),
            "eval_query_v1": list(self._eval_inputs),
            "candidate_mechanisms": [
                FeedbackMechanism.FEEDBACK_COUPLING.value,
                FeedbackMechanism.CORRELATED_EXOGENOUS.value,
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
        if abs(v1_value) > self._x_max + 1e-12:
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
            units={"v1": "actuator_units", "v2": "sensor_units"},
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


def _sample_f3_obs(
    spec: FeedbackEquivalenceSpec,
    mechanism: FeedbackMechanism,
    rng: random.Random,
    n: int,
) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    if mechanism == FeedbackMechanism.FEEDBACK_COUPLING:
        denom = 1.0 - spec.alpha * spec.beta
        for _ in range(n):
            ex = spec.sigma_x * rng.gauss(0.0, 1.0)
            ey = spec.sigma_y * rng.gauss(0.0, 1.0)
            x = (ex + spec.alpha * ey) / denom
            y = (spec.beta * ex + ey) / denom
            out.append((x, y))
    else:
        l11, l21, l22 = spec.cholesky_m2()
        for _ in range(n):
            z1 = rng.gauss(0.0, 1.0)
            z2 = rng.gauss(0.0, 1.0)
            out.append((l11 * z1, l21 * z1 + l22 * z2))
    return out


def build_feedback_task(
    task_id: str,
    pair_id: str,
    identifiable: bool,
    mechanism: FeedbackMechanism,
    spec: FeedbackEquivalenceSpec,
    seed: int,
    n_initial_obs: int = 120,
    intervention_budget: int = 2,
    n_eval_points: int = 21,
) -> Tuple[FeedbackDiscoverySession, FeedbackGroundTruthManifest]:
    if not spec.verify_analytical_equivalence():
        raise ValueError("FeedbackEquivalenceSpec failed observational equivalence proof")
    if identifiable != spec.is_identifiable_under_do_v1:
        raise ValueError(
            f"identifiable={identifiable} mismatches spec.is_identifiable_under_do_v1={spec.is_identifiable_under_do_v1}"
        )

    obs_rng = random.Random(seed * 1000003 + 17)
    int_rng = random.Random(seed * 1000003 + 31)
    eval_rng = random.Random(seed * 1000003 + 53)

    initial_obs = tuple(_sample_f3_obs(spec, mechanism, obs_rng, n_initial_obs))

    telemetry = TelemetryExportBundle(
        environment_family="feedback_vs_exogenous_f3",
        task_id=task_id,
        equipment_id="unit_closed_loop_03",
    )
    for idx, (vx, vy) in enumerate(initial_obs):
        telemetry.record_step(
            step=idx + 1,
            timestamp_s=float(idx + 1),
            channel_values={"v1": vx, "v2": vy},
            operating_mode="PASSIVE_MONITORING",
            units={"v1": "actuator_units", "v2": "sensor_units"},
        )

    step = (2.0 * spec.x_max) / max(1, n_eval_points - 1)
    eval_inputs = tuple(-spec.x_max + i * step for i in range(n_eval_points))
    eval_means = tuple(
        spec.interventional_v2_given_do_v1(mechanism, x)[0] for x in eval_inputs
    )
    _, eval_var = spec.interventional_v2_given_do_v1(mechanism, 0.0)
    eval_noisy = tuple(
        m + math.sqrt(eval_var) * eval_rng.gauss(0.0, 1.0) for m in eval_means
    )

    def _sealed_do(x0: float) -> float:
        mu, var = spec.interventional_v2_given_do_v1(mechanism, x0)
        return mu + math.sqrt(var) * int_rng.gauss(0.0, 1.0)

    session = FeedbackDiscoverySession(
        task_id=task_id,
        x_max=spec.x_max,
        intervention_budget=intervention_budget,
        eval_inputs=eval_inputs,
        initial_obs=initial_obs,
        do_fn=_sealed_do,
        telemetry=telemetry,
    )
    manifest = FeedbackGroundTruthManifest(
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
        eval_true_variance=eval_var,
    )
    return session, manifest


def generate_feedback_specs(
    n_pairs: int,
    identifiable: bool,
    master_seed: int = 20261230,
) -> List[Tuple[str, FeedbackEquivalenceSpec]]:
    rng = random.Random(master_seed + (0 if identifiable else 999))
    specs: List[Tuple[str, FeedbackEquivalenceSpec]] = []
    for idx in range(n_pairs):
        sign_a = 1.0 if rng.random() < 0.5 else -1.0
        alpha = round(sign_a * rng.uniform(0.35, 0.70), 4)
        if identifiable:
            sign_b = 1.0 if rng.random() < 0.5 else -1.0
            beta = round(sign_b * rng.uniform(0.65, 1.05), 4)
        else:
            beta = 0.0
        sigma_x = round(rng.uniform(0.75, 1.15), 4)
        sigma_y = round(rng.uniform(0.75, 1.15), 4)
        spec = FeedbackEquivalenceSpec(
            alpha=alpha,
            beta=beta,
            sigma_x=sigma_x,
            sigma_y=sigma_y,
            x_max=2.5,
        )
        assert spec.verify_analytical_equivalence()
        tag = "id" if identifiable else "nonid"
        specs.append((f"f3_{tag}_pair_{idx:03d}", spec))
    return specs
