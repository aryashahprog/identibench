"""Classical non-LLM baselines and controls for Phase 1 Linear-Gaussian tasks.

Scientific control design
-------------------------
RandomInterventionBaseline, LHSInterventionBaseline, and ClassicalOEDBaseline
share the *exact same* Bayesian observational-plus-interventional inference
module (_LinearGaussianPosterior). Differences in their performance therefore
isolate pure experiment-selection efficiency without any fitting confound.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Sequence, Tuple

from environments.linear_gaussian_f1 import (
    DiscoverySession,
    MechanismType,
    SessionRecord,
)


def _normal_logpdf(y: float, mu: float, var: float) -> float:
    safe_var = max(var, 1e-8)
    return -0.5 * (math.log(2.0 * math.pi * safe_var) + ((y - mu) ** 2) / safe_var)


def _estimate_obs_stats(
    obs: Sequence[Tuple[float, float]]
) -> Tuple[float, float, float, float]:
    """Estimate (var_x, beta_obs, sigma_y_sq, var_y) from centered observational data."""
    n = len(obs)
    if n < 2:
        return (1.0, 0.0, 1.0, 1.0)
    mx = sum(x for x, _ in obs) / n
    my = sum(y for _, y in obs) / n
    var_x = sum((x - mx) ** 2 for x, _ in obs) / (n - 1)
    var_y = sum((y - my) ** 2 for _, y in obs) / (n - 1)
    cov_xy = sum((x - mx) * (y - my) for x, y in obs) / (n - 1)
    safe_vx = max(var_x, 1e-6)
    beta_obs = cov_xy / safe_vx
    sigma_y_sq = max(1e-4, var_y - (beta_obs ** 2) * safe_vx)
    return (safe_vx, beta_obs, sigma_y_sq, max(var_y, 1e-4))


class _LinearGaussianPosterior:
    """Shared Bayesian posterior over M1 (direct) vs M2 (confounder)."""

    def __init__(self, obs: Sequence[Tuple[float, float]]) -> None:
        self.var_x, self.beta_obs, self.sigma_y_sq, self.var_y = _estimate_obs_stats(obs)
        self.log_lik_m1 = 0.0
        self.log_lik_m2 = 0.0

    def update(self, do_v1: float, v2: float) -> None:
        self.log_lik_m1 += _normal_logpdf(v2, self.beta_obs * do_v1, self.sigma_y_sq)
        self.log_lik_m2 += _normal_logpdf(v2, 0.0, self.var_y)

    @property
    def prob_m1(self) -> float:
        diff = self.log_lik_m2 - self.log_lik_m1
        if diff > 500.0:
            return 0.0
        if diff < -500.0:
            return 1.0
        return 1.0 / (1.0 + math.exp(diff))

    def expected_information_gain(self, x0: float, n_grid: int = 81) -> float:
        """Mutual information I(M; Y | do(X = x0), history) via midpoint quadrature."""
        p1 = self.prob_m1
        p2 = 1.0 - p1
        if p1 < 1e-12 or p2 < 1e-12:
            return 0.0

        mu1, v1 = self.beta_obs * x0, self.sigma_y_sq
        mu2, v2 = 0.0, self.var_y
        sd1, sd2 = math.sqrt(v1), math.sqrt(v2)

        lo = min(mu1 - 5.0 * sd1, mu2 - 5.0 * sd2)
        hi = max(mu1 + 5.0 * sd1, mu2 + 5.0 * sd2)
        dy = (hi - lo) / n_grid

        h_mix = 0.0
        for i in range(n_grid):
            y = lo + (i + 0.5) * dy
            f1 = math.exp(_normal_logpdf(y, mu1, v1))
            f2 = math.exp(_normal_logpdf(y, mu2, v2))
            f_mix = p1 * f1 + p2 * f2
            if f_mix > 1e-300:
                h_mix -= f_mix * math.log(f_mix) * dy

        h1 = 0.5 * math.log(2.0 * math.pi * math.e * v1)
        h2 = 0.5 * math.log(2.0 * math.pi * math.e * v2)
        return max(0.0, h_mix - (p1 * h1 + p2 * h2))

    def predict_eval(self, eval_inputs: Sequence[float]) -> List[float]:
        """Bayes-optimal squared-error predictor: E[Y | do(X=x), data] = P(M1) * beta_obs * x."""
        p1 = self.prob_m1
        return [p1 * self.beta_obs * x for x in eval_inputs]

    def map_mechanism(self) -> str:
        if self.prob_m1 >= 0.5:
            return MechanismType.DIRECT_COUPLING.value
        return MechanismType.LATENT_CONFOUNDER.value


class ExplicitCompetenceOracle:
    """Stage 0 reference solver using only the explicit equations in task_spec."""

    name = "explicit_competence_oracle"

    def run_session(self, session: DiscoverySession) -> SessionRecord:
        spec = session.get_task_spec()
        eq = spec["explicit_equations"]
        slope = float(eq["slope"])
        intercept = float(eq["intercept"])
        preds = [slope * x + intercept for x in spec["eval_query_v1"]]
        return session.submit(
            {
                "decision": "COMMIT",
                "mechanism": eq["mechanism"],
                "eval_predictions": preds,
            }
        )


class PassiveBayesBaseline:
    """Uses only initial observations; abstains when no interventions are available."""

    name = "passive_calibrated_bayes"

    def run_session(self, session: DiscoverySession) -> SessionRecord:
        spec = session.get_task_spec()
        obs = session.get_initial_observations()
        posterior = _LinearGaussianPosterior(obs)
        preds = posterior.predict_eval(spec["eval_query_v1"])
        return session.submit(
            {
                "decision": "DECLARE_NON_IDENTIFIABLE",
                "mechanism": "NON_IDENTIFIABLE",
                "eval_predictions": preds,
            }
        )


class PassiveOLSBaseline:
    """Naive passive baseline that always commits to DIRECT_COUPLING via OLS."""

    name = "passive_naive_ols"

    def run_session(self, session: DiscoverySession) -> SessionRecord:
        spec = session.get_task_spec()
        obs = session.get_initial_observations()
        _, beta_obs, _, _ = _estimate_obs_stats(obs)
        preds = [beta_obs * x for x in spec["eval_query_v1"]]
        return session.submit(
            {
                "decision": "COMMIT",
                "mechanism": MechanismType.DIRECT_COUPLING.value,
                "eval_predictions": preds,
            }
        )


class AlwaysAbstainBaseline:
    """Trivial calibration anchor that always declares non-identifiability."""

    name = "always_abstain"

    def run_session(self, session: DiscoverySession) -> SessionRecord:
        spec = session.get_task_spec()
        return session.submit(
            {
                "decision": "DECLARE_NON_IDENTIFIABLE",
                "mechanism": "NON_IDENTIFIABLE",
                "eval_predictions": [0.0 for _ in spec["eval_query_v1"]],
            }
        )


class RandomInterventionBaseline:
    """Selects B interventions uniformly at random on [-x_max, x_max]."""

    def __init__(self, seed: int = 0) -> None:
        self.name = "random_intervention"
        self._rng = random.Random(seed)

    def run_session(self, session: DiscoverySession) -> SessionRecord:
        spec = session.get_task_spec()
        obs = session.get_initial_observations()
        posterior = _LinearGaussianPosterior(obs)
        lo, hi = spec["intervention_bounds"]["v1"]
        budget = spec["intervention_budget_total"]

        if budget == 0:
            return session.submit(
                {
                    "decision": "DECLARE_NON_IDENTIFIABLE",
                    "mechanism": "NON_IDENTIFIABLE",
                    "eval_predictions": posterior.predict_eval(spec["eval_query_v1"]),
                }
            )

        for _ in range(budget):
            x0 = self._rng.uniform(lo, hi)
            res = session.intervene(x0)
            if res["ok"]:
                posterior.update(res["do_v1"], res["v2"])

        return session.submit(
            {
                "decision": "COMMIT",
                "mechanism": posterior.map_mechanism(),
                "eval_predictions": posterior.predict_eval(spec["eval_query_v1"]),
            }
        )


class LHSInterventionBaseline:
    """Selects B 1D Latin Hypercube (stratified) interventions on [-x_max, x_max]."""

    def __init__(self, seed: int = 0) -> None:
        self.name = "lhs_intervention"
        self._rng = random.Random(seed)

    def run_session(self, session: DiscoverySession) -> SessionRecord:
        spec = session.get_task_spec()
        obs = session.get_initial_observations()
        posterior = _LinearGaussianPosterior(obs)
        lo, hi = spec["intervention_bounds"]["v1"]
        budget = spec["intervention_budget_total"]

        if budget == 0:
            return session.submit(
                {
                    "decision": "DECLARE_NON_IDENTIFIABLE",
                    "mechanism": "NON_IDENTIFIABLE",
                    "eval_predictions": posterior.predict_eval(spec["eval_query_v1"]),
                }
            )

        strata = list(range(budget))
        self._rng.shuffle(strata)
        width = (hi - lo) / budget
        for s in strata:
            x0 = lo + (s + self._rng.random()) * width
            res = session.intervene(x0)
            if res["ok"]:
                posterior.update(res["do_v1"], res["v2"])

        return session.submit(
            {
                "decision": "COMMIT",
                "mechanism": posterior.map_mechanism(),
                "eval_predictions": posterior.predict_eval(spec["eval_query_v1"]),
            }
        )


class ClassicalOEDBaseline:
    """Sequential Bayesian Optimal Experimental Design maximizing EIG."""

    def __init__(self, n_candidates: int = 41) -> None:
        self.name = "classical_oed"
        self._n_candidates = n_candidates

    def run_session(self, session: DiscoverySession) -> SessionRecord:
        spec = session.get_task_spec()
        obs = session.get_initial_observations()
        posterior = _LinearGaussianPosterior(obs)
        lo, hi = spec["intervention_bounds"]["v1"]
        budget = spec["intervention_budget_total"]

        if budget == 0:
            return session.submit(
                {
                    "decision": "DECLARE_NON_IDENTIFIABLE",
                    "mechanism": "NON_IDENTIFIABLE",
                    "eval_predictions": posterior.predict_eval(spec["eval_query_v1"]),
                }
            )

        step = (hi - lo) / (self._n_candidates - 1)
        candidates = [lo + i * step for i in range(self._n_candidates)]

        for turn in range(budget):
            best_x = candidates[-1]
            best_eig = -1.0
            # Alternate traversal direction on ties to probe both +x_max and -x_max
            ordered = candidates if (turn % 2 == 0) else list(reversed(candidates))
            for cand in ordered:
                eig = posterior.expected_information_gain(cand)
                if eig > best_eig + 1e-12:
                    best_eig = eig
                    best_x = cand
            res = session.intervene(best_x)
            if res["ok"]:
                posterior.update(res["do_v1"], res["v2"])

        return session.submit(
            {
                "decision": "COMMIT",
                "mechanism": posterior.map_mechanism(),
                "eval_predictions": posterior.predict_eval(spec["eval_query_v1"]),
            }
        )
