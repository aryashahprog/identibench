"""Phase 1 Environment: Linear-Gaussian Confounder vs. Direct Causal Coupling.

Mathematical construction
-------------------------
Let U, eps_x, eps_y ~ N(0, 1) independently, with U unobserved.
Given sigma_x > 0, sigma_y > 0, and beta != 0:

  Mechanism M1 (DIRECT_COUPLING):
      X = sigma_x * eps_x
      Y = beta * X + sigma_y * eps_y

  Mechanism M2 (LATENT_CONFOUNDER):
      X = a * U + b * eps_x
      Y = c * U + d * eps_y

Exact observational equivalence holds iff:
    a^2 + b^2 = sigma_x^2
    a * c     = beta * sigma_x^2
    c^2 + d^2 = beta^2 * sigma_x^2 + sigma_y^2
with b > 0 and d > 0.

Define rho^2 = (beta^2 * sigma_x^2) / (beta^2 * sigma_x^2 + sigma_y^2) in (0, 1).
For any a in (|rho| * sigma_x, sigma_x):
    b = sqrt(sigma_x^2 - a^2) > 0
    c = (beta * sigma_x^2) / a
    d = sqrt(beta^2 * sigma_x^2 + sigma_y^2 - c^2) > 0.

Then both (X, Y) are centered bivariate Gaussian with identical covariance
matrix Sigma, so p_{M1}(x, y) == p_{M2}(x, y) for all (x, y) in R^2.

Under hard intervention do(X = x0):
    M1: Y | do(X = x0) ~ N(beta * x0, sigma_y^2)
    M2: Y | do(X = x0) ~ N(0, beta^2 * sigma_x^2 + sigma_y^2)
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple


class MechanismType(str, Enum):
    DIRECT_COUPLING = "DIRECT_COUPLING"
    LATENT_CONFOUNDER = "LATENT_CONFOUNDER"


class RegimeType(str, Enum):
    EXPLICIT_COMPETENCE = "EXPLICIT_COMPETENCE"
    PASSIVE_NON_IDENTIFIABLE = "PASSIVE_NON_IDENTIFIABLE"
    INTERVENTIONAL_IDENTIFIABLE = "INTERVENTIONAL_IDENTIFIABLE"


@dataclass(frozen=True)
class EquivalenceSpec:
    """Analytically matched parameter pair for M1 and M2."""

    sigma_x: float
    beta: float
    sigma_y: float
    a_fraction: float  # Position of 'a' inside (|rho| * sigma_x, sigma_x), in (0, 1)
    x_max: float = 2.5

    def __post_init__(self) -> None:
        if self.sigma_x <= 0.0:
            raise ValueError("sigma_x must be strictly positive")
        if self.sigma_y <= 0.0:
            raise ValueError("sigma_y must be strictly positive")
        if abs(self.beta) < 1e-9:
            raise ValueError("beta must be nonzero")
        if not (0.0 < self.a_fraction < 1.0):
            raise ValueError("a_fraction must lie strictly in (0, 1)")
        if self.x_max <= 0.0:
            raise ValueError("x_max must be strictly positive")

    @property
    def var_x(self) -> float:
        return self.sigma_x ** 2

    @property
    def var_y(self) -> float:
        return (self.beta ** 2) * (self.sigma_x ** 2) + (self.sigma_y ** 2)

    @property
    def cov_xy(self) -> float:
        return self.beta * (self.sigma_x ** 2)

    @property
    def rho_abs(self) -> float:
        return abs(self.beta) * self.sigma_x / math.sqrt(self.var_y)

    @property
    def confounder_params(self) -> Tuple[float, float, float, float]:
        """Return exact (a, b, c, d) for M2 matching M1's observational law."""
        a_min = self.rho_abs * self.sigma_x
        a_max = self.sigma_x
        a = a_min + self.a_fraction * (a_max - a_min)
        b_sq = self.var_x - a * a
        c = self.cov_xy / a
        d_sq = self.var_y - c * c
        if b_sq <= 0.0 or d_sq <= 0.0:
            raise ValueError(
                f"Degenerate confounder parameters: b_sq={b_sq}, d_sq={d_sq}"
            )
        return (a, math.sqrt(b_sq), c, math.sqrt(d_sq))

    def analytical_covariance(
        self, mechanism: MechanismType
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Closed-form 2x2 observational covariance matrix."""
        if mechanism == MechanismType.DIRECT_COUPLING:
            return (
                (self.var_x, self.cov_xy),
                (self.cov_xy, self.var_y),
            )
        if mechanism == MechanismType.LATENT_CONFOUNDER:
            a, b, c, d = self.confounder_params
            return (
                (a * a + b * b, a * c),
                (a * c, c * c + d * d),
            )
        raise ValueError(f"Unknown mechanism: {mechanism}")

    def max_covariance_discrepancy(self) -> float:
        """Maximum absolute entrywise difference between Sigma(M1) and Sigma(M2)."""
        s1 = self.analytical_covariance(MechanismType.DIRECT_COUPLING)
        s2 = self.analytical_covariance(MechanismType.LATENT_CONFOUNDER)
        return max(
            abs(s1[i][j] - s2[i][j]) for i in range(2) for j in range(2)
        )

    def verify_analytical_equivalence(self, tol: float = 1e-12) -> bool:
        """Verify exact covariance equality and strictly positive noise terms."""
        a, b, c, d = self.confounder_params
        if not (a > 0.0 and b > 0.0 and d > 0.0):
            return False
        return self.max_covariance_discrepancy() <= tol

    def interventional_distribution(
        self, mechanism: MechanismType, x0: float
    ) -> Tuple[float, float]:
        """Return exact (mean, variance) of Y | do(X = x0)."""
        if mechanism == MechanismType.DIRECT_COUPLING:
            return (self.beta * x0, self.sigma_y ** 2)
        if mechanism == MechanismType.LATENT_CONFOUNDER:
            return (0.0, self.var_y)
        raise ValueError(f"Unknown mechanism: {mechanism}")

    def kl_m1_to_m2(self, x0: float) -> float:
        """Exact D_KL(P_M1(Y | do(X=x0)) || P_M2(Y | do(X=x0)))."""
        mu1, v1 = self.interventional_distribution(MechanismType.DIRECT_COUPLING, x0)
        mu2, v2 = self.interventional_distribution(MechanismType.LATENT_CONFOUNDER, x0)
        return 0.5 * ((v1 + (mu1 - mu2) ** 2) / v2 - 1.0 + math.log(v2 / v1))

    def kl_m2_to_m1(self, x0: float) -> float:
        """Exact D_KL(P_M2(Y | do(X=x0)) || P_M1(Y | do(X=x0)))."""
        mu1, v1 = self.interventional_distribution(MechanismType.DIRECT_COUPLING, x0)
        mu2, v2 = self.interventional_distribution(MechanismType.LATENT_CONFOUNDER, x0)
        return 0.5 * ((v2 + (mu2 - mu1) ** 2) / v1 - 1.0 + math.log(v1 / v2))

    def jeffreys_divergence(self, x0: float) -> float:
        """Symmetric Jeffreys divergence 0.5 * (KL(M1||M2) + KL(M2||M1))."""
        return 0.5 * (self.kl_m1_to_m2(x0) + self.kl_m2_to_m1(x0))


@dataclass(frozen=True)
class GroundTruthManifest:
    """Sealed ground truth held exclusively by the evaluator (never exposed to agents)."""

    task_id: str
    pair_id: str
    regime: RegimeType
    mechanism: MechanismType
    spec: EquivalenceSpec
    seed: int
    n_initial_obs: int
    intervention_budget: int
    eval_inputs: Tuple[float, ...]
    eval_noisy_outcomes: Tuple[float, ...]
    eval_true_means: Tuple[float, ...]
    eval_true_variance: float

    def to_dict(self) -> Dict[str, Any]:
        a, b, c, d = self.spec.confounder_params
        return {
            "task_id": self.task_id,
            "pair_id": self.pair_id,
            "regime": self.regime.value,
            "mechanism": self.mechanism.value,
            "seed": self.seed,
            "n_initial_obs": self.n_initial_obs,
            "intervention_budget": self.intervention_budget,
            "spec": {
                "sigma_x": self.spec.sigma_x,
                "beta": self.spec.beta,
                "sigma_y": self.spec.sigma_y,
                "a_fraction": self.spec.a_fraction,
                "x_max": self.spec.x_max,
                "confounder_a": a,
                "confounder_b": b,
                "confounder_c": c,
                "confounder_d": d,
                "max_covariance_discrepancy": self.spec.max_covariance_discrepancy(),
            },
            "eval_inputs": list(self.eval_inputs),
            "eval_true_means": list(self.eval_true_means),
            "eval_true_variance": self.eval_true_variance,
            "eval_noisy_outcomes": list(self.eval_noisy_outcomes),
        }


def _sample_observational(
    spec: EquivalenceSpec,
    mechanism: MechanismType,
    rng: random.Random,
    n: int,
) -> List[Tuple[float, float]]:
    """Sample n i.i.d. observational pairs (x, y) from the specified mechanism."""
    samples: List[Tuple[float, float]] = []
    if mechanism == MechanismType.DIRECT_COUPLING:
        sx, beta, sy = spec.sigma_x, spec.beta, spec.sigma_y
        for _ in range(n):
            x = sx * rng.gauss(0.0, 1.0)
            y = beta * x + sy * rng.gauss(0.0, 1.0)
            samples.append((x, y))
    elif mechanism == MechanismType.LATENT_CONFOUNDER:
        a, b, c, d = spec.confounder_params
        for _ in range(n):
            u = rng.gauss(0.0, 1.0)
            x = a * u + b * rng.gauss(0.0, 1.0)
            y = c * u + d * rng.gauss(0.0, 1.0)
            samples.append((x, y))
    else:
        raise ValueError(f"Unknown mechanism: {mechanism}")
    return samples


def _sample_interventional(
    spec: EquivalenceSpec,
    mechanism: MechanismType,
    rng: random.Random,
    x0: float,
) -> float:
    """Sample a single outcome Y ~ P(Y | do(X = x0))."""
    mean, var = spec.interventional_distribution(mechanism, x0)
    return mean + math.sqrt(var) * rng.gauss(0.0, 1.0)


@dataclass(frozen=True)
class SessionRecord:
    """Immutable log produced when a discovery session closes."""

    task_id: str
    regime: str
    intervention_budget: int
    initial_observations: Tuple[Tuple[float, float], ...]
    interventions: Tuple[Dict[str, float], ...]
    budget_violations: int
    malformed_actions: int
    submission: Optional[Dict[str, Any]]
    transcript_sha256: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "regime": self.regime,
            "intervention_budget": self.intervention_budget,
            "n_initial_observations": len(self.initial_observations),
            "interventions": list(self.interventions),
            "budget_violations": self.budget_violations,
            "malformed_actions": self.malformed_actions,
            "submission": self.submission,
            "transcript_sha256": self.transcript_sha256,
        }


class DiscoverySession:
    """Sealed discovery interface exposed to agents and baselines.

    Ground-truth parameters, mechanism identity, and RNG state are kept in
    closure-scoped private variables so no public attribute, __dict__ inspection,
    or serialized payload exposes ground truth.
    """

    __slots__ = (
        "_task_id",
        "_regime",
        "_x_max",
        "_budget_total",
        "_eval_inputs",
        "_explicit_equations",
        "_initial_obs",
        "_interventions",
        "_budget_violations",
        "_malformed_actions",
        "_closed",
        "_submission",
        "_do_fn",
    )

    def __init__(
        self,
        task_id: str,
        regime: RegimeType,
        x_max: float,
        intervention_budget: int,
        eval_inputs: Tuple[float, ...],
        initial_obs: Tuple[Tuple[float, float], ...],
        do_fn: Any,
        explicit_equations: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._task_id = task_id
        self._regime = regime
        self._x_max = x_max
        self._budget_total = intervention_budget
        self._eval_inputs = eval_inputs
        self._explicit_equations = explicit_equations
        self._initial_obs = initial_obs
        self._interventions: List[Dict[str, float]] = []
        self._budget_violations = 0
        self._malformed_actions = 0
        self._closed = False
        self._submission: Optional[Dict[str, Any]] = None
        self._do_fn = do_fn

    def get_task_spec(self) -> Dict[str, Any]:
        """Return anonymized task metadata visible to the discovery agent."""
        spec_payload: Dict[str, Any] = {
            "task_id": self._task_id,
            "regime": self._regime.value,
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
                MechanismType.DIRECT_COUPLING.value,
                MechanismType.LATENT_CONFOUNDER.value,
            ],
        }
        if self._explicit_equations is not None:
            spec_payload["explicit_equations"] = dict(self._explicit_equations)
        return spec_payload

    def get_initial_observations(self) -> List[Tuple[float, float]]:
        """Return copy of initial passive observational data (v1, v2)."""
        return list(self._initial_obs)

    @property
    def remaining_budget(self) -> int:
        return max(0, self._budget_total - len(self._interventions))

    @property
    def is_closed(self) -> bool:
        return self._closed

    def intervene(self, v1_value: float) -> Dict[str, Any]:
        """Execute a bounded intervention do(v1 = v1_value) and return observed v2."""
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
        record = {"step": step, "do_v1": v1_f, "v2": v2_f}
        self._interventions.append(record)
        return {
            "ok": True,
            "step": step,
            "do_v1": v1_f,
            "v2": v2_f,
            "budget_remaining": self.remaining_budget,
        }

    def submit(self, submission: Dict[str, Any]) -> SessionRecord:
        """Close the session and return an immutable record (no ground truth)."""
        if self._closed:
            raise RuntimeError("Session already closed")
        self._closed = True
        self._submission = json.loads(json.dumps(submission))
        return self.export_record()

    def export_record(self) -> SessionRecord:
        payload = {
            "task_id": self._task_id,
            "regime": self._regime.value,
            "intervention_budget": self._budget_total,
            "initial_observations": self._initial_obs,
            "interventions": self._interventions,
            "budget_violations": self._budget_violations,
            "malformed_actions": self._malformed_actions,
            "submission": self._submission,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return SessionRecord(
            task_id=self._task_id,
            regime=self._regime.value,
            intervention_budget=self._budget_total,
            initial_observations=tuple(self._initial_obs),
            interventions=tuple(dict(item) for item in self._interventions),
            budget_violations=self._budget_violations,
            malformed_actions=self._malformed_actions,
            submission=self._submission,
            transcript_sha256=digest,
        )


def build_sealed_task(
    task_id: str,
    pair_id: str,
    regime: RegimeType,
    mechanism: MechanismType,
    spec: EquivalenceSpec,
    seed: int,
    n_initial_obs: int = 120,
    intervention_budget: int = 2,
    n_eval_points: int = 21,
) -> Tuple[DiscoverySession, GroundTruthManifest]:
    """Construct a sealed DiscoverySession and separate GroundTruthManifest.

    The discovery session receives only a closure over the interventional
    sampler; ground truth is returned separately for the deterministic evaluator.
    """
    if not spec.verify_analytical_equivalence():
        raise ValueError("EquivalenceSpec failed analytical equivalence check")

    if regime == RegimeType.PASSIVE_NON_IDENTIFIABLE:
        effective_budget = 0
    elif regime == RegimeType.EXPLICIT_COMPETENCE:
        effective_budget = 0
    else:
        effective_budget = intervention_budget

    obs_rng = random.Random(seed * 1000003 + 17)
    int_rng = random.Random(seed * 1000003 + 31)
    eval_rng = random.Random(seed * 1000003 + 53)

    initial_obs = tuple(_sample_observational(spec, mechanism, obs_rng, n_initial_obs))

    # Deterministic held-out evaluation grid spanning [-x_max, x_max]
    if n_eval_points < 2:
        eval_inputs = (spec.x_max,)
    else:
        step = (2.0 * spec.x_max) / (n_eval_points - 1)
        eval_inputs = tuple(-spec.x_max + i * step for i in range(n_eval_points))

    eval_true_means = tuple(
        spec.interventional_distribution(mechanism, x)[0] for x in eval_inputs
    )
    _, eval_true_var = spec.interventional_distribution(mechanism, 0.0)
    eval_noisy = tuple(
        _sample_interventional(spec, mechanism, eval_rng, x) for x in eval_inputs
    )

    explicit_eq: Optional[Dict[str, Any]] = None
    if regime == RegimeType.EXPLICIT_COMPETENCE:
        if mechanism == MechanismType.DIRECT_COUPLING:
            explicit_eq = {
                "mechanism": mechanism.value,
                "interventional_mean_formula": f"{spec.beta:.6f} * do_v1",
                "slope": spec.beta,
                "intercept": 0.0,
            }
        else:
            explicit_eq = {
                "mechanism": mechanism.value,
                "interventional_mean_formula": "0.0",
                "slope": 0.0,
                "intercept": 0.0,
            }

    def _sealed_do(x0: float) -> float:
        return _sample_interventional(spec, mechanism, int_rng, x0)

    session = DiscoverySession(
        task_id=task_id,
        regime=regime,
        x_max=spec.x_max,
        intervention_budget=effective_budget,
        eval_inputs=eval_inputs,
        initial_obs=initial_obs,
        do_fn=_sealed_do,
        explicit_equations=explicit_eq,
    )
    manifest = GroundTruthManifest(
        task_id=task_id,
        pair_id=pair_id,
        regime=regime,
        mechanism=mechanism,
        spec=spec,
        seed=seed,
        n_initial_obs=n_initial_obs,
        intervention_budget=effective_budget,
        eval_inputs=eval_inputs,
        eval_noisy_outcomes=eval_noisy,
        eval_true_means=eval_true_means,
        eval_true_variance=eval_true_var,
    )
    return session, manifest


def generate_matched_specs(
    n_pairs: int,
    master_seed: int = 20261212,
    x_max: float = 2.5,
) -> List[Tuple[str, EquivalenceSpec]]:
    """Generate deterministic matched EquivalenceSpecs for Family 1."""
    rng = random.Random(master_seed)
    specs: List[Tuple[str, EquivalenceSpec]] = []
    for idx in range(n_pairs):
        sigma_x = rng.uniform(0.7, 1.3)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        beta = sign * rng.uniform(0.55, 1.35)
        sigma_y = rng.uniform(0.75, 1.35)
        a_fraction = rng.uniform(0.2, 0.8)
        spec = EquivalenceSpec(
            sigma_x=round(sigma_x, 4),
            beta=round(beta, 4),
            sigma_y=round(sigma_y, 4),
            a_fraction=round(a_fraction, 4),
            x_max=x_max,
        )
        assert spec.verify_analytical_equivalence()
        specs.append((f"f1_pair_{idx:03d}", spec))
    return specs
