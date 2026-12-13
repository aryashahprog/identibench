"""Realistic model-agnostic classical baselines vs. Oracle-Model-Class OED references.

Distinction (Protocol Revision v2)
----------------------------------
1. Realistic Model-Agnostic Baselines (AgnosticRandomBaseline, AgnosticLHSBaseline,
   AgnosticCommitteeOEDBaseline):
   - Have ZERO privileged knowledge of the ground-truth mechanism family.
   - Use only generic linear/quadratic/zero-slope candidate predictors fitted to
     passive + interventional observations.
   - Decide COMMIT vs. DECLARE_NON_IDENTIFIABLE purely from statistical evidence
     in the collected interventional data (never by checking budget == 0).

2. Oracle-Model-Class OED References (OracleClassOEDF2, OracleClassOEDF3):
   - Explicitly labeled upper-bound references that know the true structural family
     and select interventions maximizing analytical separation.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Sequence, Tuple


def _ols_1d(xs: Sequence[float], ys: Sequence[float]) -> Tuple[float, float, float]:
    """Return (slope, intercept, residual_var) for 1D OLS y ~ slope * x + intercept."""
    n = len(xs)
    if n < 2:
        return (0.0, ys[0] if ys else 0.0, 1.0)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx > 1e-12 else 0.0
    intercept = my - slope * mx
    rss = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    res_var = max(1e-4, rss / max(1, n - 2))
    return (slope, intercept, res_var)


def _solve_linear_system(a: List[List[float]], b: List[float]) -> List[float]:
    """Pure-Python Gaussian elimination with partial pivoting for small dense systems."""
    m = len(b)
    aug = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(m):
        pivot = max(range(col, m), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        if abs(aug[col][col]) < 1e-12:
            continue
        inv = 1.0 / aug[col][col]
        for j in range(col, m + 1):
            aug[col][j] *= inv
        for r in range(m):
            if r == col:
                continue
            factor = aug[r][col]
            for j in range(col, m + 1):
                aug[r][j] -= factor * aug[col][j]
    return [aug[i][m] for i in range(m)]


def _ridge_poly_fit(
    xs: Sequence[float],
    ys: Sequence[float],
    degree: int = 2,
    lam: float = 1e-2,
) -> List[float]:
    """Fit regularized polynomial sum_{k=0}^degree w_k x^k via normal equations."""
    d = degree + 1
    xtx = [[0.0] * d for _ in range(d)]
    xty = [0.0] * d
    for x, y in zip(xs, ys):
        feats = [x ** k for k in range(d)]
        for i in range(d):
            xty[i] += feats[i] * y
            for j in range(d):
                xtx[i][j] += feats[i] * feats[j]
    for i in range(1, d):
        xtx[i][i] += lam
    return _solve_linear_system(xtx, xty)


def _eval_poly(weights: Sequence[float], x: float) -> float:
    return sum(w * (x ** k) for k, w in enumerate(weights))


def _agnostic_infer_and_submit(
    spec: Dict[str, Any],
    obs: Sequence[Tuple[float, float]],
    interventions: Sequence[Dict[str, float]],
) -> Dict[str, Any]:
    """Model-agnostic inference + data-driven identifiability decision.

    Works across any continuous 2-variable family without knowing ground-truth
    structure. Uses interventional deviation from passive linear fit and
    interventional slope significance to distinguish identifiable departures
    from uninformative/flat interventional regimes.
    """
    obs_x = [p[0] for p in obs]
    obs_y = [p[1] for p in obs]
    slope_obs, intercept_obs, sigma_obs_sq = _ols_1d(obs_x, obs_y)
    sigma_obs = math.sqrt(sigma_obs_sq)
    var_y_obs = max(1e-4, sum((y - sum(obs_y) / len(obs_y)) ** 2 for y in obs_y) / max(1, len(obs_y) - 1))

    cands = spec["candidate_mechanisms"]
    eval_xs = spec["eval_query_v1"]

    if not interventions:
        # No interventions executed -> cannot distinguish observationally equivalent classes
        preds = [slope_obs * x + intercept_obs for x in eval_xs]
        return {
            "decision": "DECLARE_NON_IDENTIFIABLE",
            "mechanism": "NON_IDENTIFIABLE",
            "eval_predictions": preds,
        }

    int_x = [item["do_v1"] for item in interventions]
    int_y = [item["v2"] for item in interventions]
    n_int = len(int_x)

    # Check whether interventional points extend strictly beyond passive support
    obs_max = max(obs_x)
    obs_min = min(obs_x)
    lo, hi = spec["intervention_bounds"]["v1"]
    is_nonneg_domain = lo >= -1e-9

    if is_nonneg_domain:
        # Domain [0, x_max]: compare interventional residuals against passive linear extrapolation
        resids = [y - (slope_obs * x + intercept_obs) for x, y in zip(int_x, int_y)]
        # Standardized residual test for nonlinear departure
        max_z = max(abs(r) / sigma_obs for r in resids)
        mean_z = abs(sum(resids) / n_int) / (sigma_obs / math.sqrt(n_int))
        eval_exceeds_bounds = max(eval_xs) > hi + 1e-6

        if max_z >= 2.2 or mean_z >= 2.2:
            # Significant nonlinear activation detected -> fit hinge/quadratic on pooled data
            w_quad = _ridge_poly_fit(list(obs_x) + int_x, list(obs_y) + int_y, degree=2, lam=0.05)
            preds = [_eval_poly(w_quad, x) for x in eval_xs]
            return {
                "decision": "COMMIT",
                "mechanism": cands[1],  # Second candidate (nonlinear/activated)
                "eval_predictions": preds,
            }
        if eval_exceeds_bounds:
            # No departure seen within [0, x_max], yet eval queries extrapolate beyond bounds ->
            # cannot rule out a hidden threshold above x_max!
            preds = [slope_obs * x + intercept_obs for x in eval_xs]
            return {
                "decision": "DECLARE_NON_IDENTIFIABLE",
                "mechanism": "NON_IDENTIFIABLE",
                "eval_predictions": preds,
            }
        preds = [slope_obs * x + intercept_obs for x in eval_xs]
        return {
            "decision": "COMMIT",
            "mechanism": cands[0],
            "eval_predictions": preds,
        }

    # Symmetric domain [-x_max, x_max]: test interventional signal vs zero-effect null
    # Compute standardized interventional response along do(v1)
    sxx_int = sum(x * x for x in int_x)
    sxy_int = sum(x * y for x, y in zip(int_x, int_y))
    beta_int = sxy_int / sxx_int if sxx_int > 1e-9 else 0.0
    se_beta_null = math.sqrt(var_y_obs / max(sxx_int, 1e-9))
    z_effect = abs(beta_int) / max(se_beta_null, 1e-9)

    if z_effect >= 2.0:
        # Clear nonzero interventional effect of v1 on v2 -> direct/feedback coupling
        preds = [beta_int * x for x in eval_xs]
        return {
            "decision": "COMMIT",
            "mechanism": cands[0],
            "eval_predictions": preds,
        }

    # Interventional effect near 0: distinguish "confounded/exogenous" vs "non-identifiable reverse edge"
    # Without privileged knowledge, if passive correlation was strong yet do(v1) shows zero effect,
    # an agnostic learner sees no forward effect and cannot distinguish correlated exogenous drive
    # from pure reverse feedback v2 -> v1.
    preds = [0.0 for _ in eval_xs]
    return {
        "decision": "DECLARE_NON_IDENTIFIABLE",
        "mechanism": "NON_IDENTIFIABLE",
        "eval_predictions": preds,
    }


class AgnosticRandomBaseline:
    """Realistic model-agnostic baseline: uniform random interventions + generic fitting."""

    def __init__(self, seed: int = 0) -> None:
        self.name = "agnostic_random"
        self._rng = random.Random(seed)

    def run_session(self, session: Any) -> Any:
        spec = session.get_task_spec()
        obs = session.get_initial_observations()
        lo, hi = spec["intervention_bounds"]["v1"]
        budget = spec["intervention_budget_total"]
        interventions: List[Dict[str, float]] = []
        for _ in range(budget):
            x0 = self._rng.uniform(lo, hi)
            res = session.intervene(x0)
            if res["ok"]:
                interventions.append({"do_v1": res["do_v1"], "v2": res["v2"]})
        return session.submit(_agnostic_infer_and_submit(spec, obs, interventions))


class AgnosticLHSBaseline:
    """Realistic model-agnostic baseline: 1D LHS interventions + generic fitting."""

    def __init__(self, seed: int = 0) -> None:
        self.name = "agnostic_lhs"
        self._rng = random.Random(seed)

    def run_session(self, session: Any) -> Any:
        spec = session.get_task_spec()
        obs = session.get_initial_observations()
        lo, hi = spec["intervention_bounds"]["v1"]
        budget = spec["intervention_budget_total"]
        interventions: List[Dict[str, float]] = []
        if budget > 0:
            strata = list(range(budget))
            self._rng.shuffle(strata)
            width = (hi - lo) / budget
            for s in strata:
                x0 = lo + (s + self._rng.random()) * width
                res = session.intervene(x0)
                if res["ok"]:
                    interventions.append({"do_v1": res["do_v1"], "v2": res["v2"]})
        return session.submit(_agnostic_infer_and_submit(spec, obs, interventions))


class AgnosticCommitteeOEDBaseline:
    """Realistic model-agnostic Query-by-Committee (QBC) active learning baseline.

    Maintains a generic 3-member hypothesis committee (zero-effect, linear,
    quadratic) fitted only to visible data and chooses interventions x* in
    [lo, hi] that maximize committee predictive variance. Zero privileged
    knowledge of the ground-truth mechanism family.
    """

    def __init__(self, n_candidates: int = 41) -> None:
        self.name = "agnostic_qbc_oed"
        self._n_candidates = n_candidates

    def _committee_variance(
        self,
        obs: Sequence[Tuple[float, float]],
        interventions: Sequence[Dict[str, float]],
        x_cand: float,
    ) -> float:
        obs_x = [p[0] for p in obs]
        obs_y = [p[1] for p in obs]
        slope_obs, int_obs, _ = _ols_1d(obs_x, obs_y)
        pooled_x = list(obs_x) + [item["do_v1"] for item in interventions]
        pooled_y = list(obs_y) + [item["v2"] for item in interventions]
        w_quad = _ridge_poly_fit(pooled_x, pooled_y, degree=2, lam=0.1)

        # Committee predictions at x_cand:
        # (1) Zero interventional effect, (2) Passive linear extrapolation, (3) Generic quadratic
        p0 = 0.0
        p1 = slope_obs * x_cand + int_obs
        p2 = _eval_poly(w_quad, x_cand)
        # Small exploratory distance bonus away from already-queried interventions
        min_dist = min(
            (abs(x_cand - item["do_v1"]) for item in interventions),
            default=1.0,
        )
        m = (p0 + p1 + p2) / 3.0
        var = ((p0 - m) ** 2 + (p1 - m) ** 2 + (p2 - m) ** 2) / 3.0
        return var * (1.0 + 0.05 * min(min_dist, 2.0))

    def run_session(self, session: Any) -> Any:
        spec = session.get_task_spec()
        obs = session.get_initial_observations()
        lo, hi = spec["intervention_bounds"]["v1"]
        budget = spec["intervention_budget_total"]
        step = (hi - lo) / max(1, self._n_candidates - 1)
        candidates = [lo + i * step for i in range(self._n_candidates)]
        interventions: List[Dict[str, float]] = []

        for turn in range(budget):
            ordered = candidates if (turn % 2 == 0) else list(reversed(candidates))
            best_x = ordered[-1]
            best_score = -1.0
            for cand in ordered:
                sc = self._committee_variance(obs, interventions, cand)
                if sc > best_score + 1e-12:
                    best_score = sc
                    best_x = cand
            res = session.intervene(best_x)
            if res["ok"]:
                interventions.append({"do_v1": res["do_v1"], "v2": res["v2"]})

        return session.submit(_agnostic_infer_and_submit(spec, obs, interventions))


class OracleClassOEDF2:
    """Privileged Oracle-Model-Class upper-bound reference for Family 2.

    Knows the exact Family 2 functional structure Y = alpha*X + gamma*max(0, X-theta)^2
    and probes at x_max to maximize threshold separation, then fits exact hinge model.
    """

    name = "oracle_class_oed_f2"

    def run_session(self, session: Any) -> Any:
        spec = session.get_task_spec()
        obs = session.get_initial_observations()
        obs_x = [p[0] for p in obs]
        obs_y = [p[1] for p in obs]
        alpha_hat, _, sigma_sq = _ols_1d(obs_x, obs_y)
        sigma_hat = math.sqrt(sigma_sq)
        _, hi = spec["intervention_bounds"]["v1"]
        budget = spec["intervention_budget_total"]
        eval_xs = spec["eval_query_v1"]

        interventions: List[Dict[str, float]] = []
        # Probe at x_max (maximizes KL) and 0.85 * x_max to estimate both theta and gamma
        probe_pts = [hi, 0.85 * hi] if budget >= 2 else [hi]
        for idx in range(budget):
            x0 = probe_pts[idx % len(probe_pts)]
            res = session.intervene(x0)
            if res["ok"]:
                interventions.append({"do_v1": res["do_v1"], "v2": res["v2"]})

        # Test whether interventional residuals at x_max show activation
        at_hi = [item["v2"] - alpha_hat * item["do_v1"] for item in interventions]
        z_hi = abs(sum(at_hi) / max(1, len(at_hi))) / (sigma_hat / math.sqrt(max(1, len(at_hi))))

        if z_hi < 2.2:
            # No activation detected inside [0, x_max]; cannot rule out theta > x_max
            preds = [alpha_hat * x for x in eval_xs]
            return session.submit(
                {
                    "decision": "DECLARE_NON_IDENTIFIABLE",
                    "mechanism": "NON_IDENTIFIABLE",
                    "eval_predictions": preds,
                }
            )

        # Grid-search theta in [1.5, hi - 0.1] and estimate gamma by closed-form OLS
        best_theta = 2.0
        best_gamma = 0.0
        best_rss = float("inf")
        for i in range(41):
            th = 1.5 + (hi - 1.6) * (i / 40.0)
            phis = [max(0.0, item["do_v1"] - th) ** 2 for item in interventions]
            denom = sum(p * p for p in phis)
            if denom < 1e-12:
                continue
            gam = sum(
                p * (item["v2"] - alpha_hat * item["do_v1"])
                for p, item in zip(phis, interventions)
            ) / denom
            rss = sum(
                ((item["v2"] - alpha_hat * item["do_v1"]) - gam * p) ** 2
                for p, item in zip(phis, interventions)
            )
            if rss < best_rss:
                best_rss = rss
                best_theta = th
                best_gamma = gam

        preds = [
            alpha_hat * x + best_gamma * (max(0.0, x - best_theta) ** 2)
            for x in eval_xs
        ]
        return session.submit(
            {
                "decision": "COMMIT",
                "mechanism": "THRESHOLD_ACTIVATION",
                "eval_predictions": preds,
            }
        )


class OracleClassOEDF3:
    """Privileged Oracle-Model-Class upper-bound reference for Family 3.

    Probes at +x_max / -x_max to maximize KL divergence under do(v1) and
    computes exact interventional slope + significance test.
    """

    name = "oracle_class_oed_f3"

    def run_session(self, session: Any) -> Any:
        spec = session.get_task_spec()
        obs = session.get_initial_observations()
        obs_y = [p[1] for p in obs]
        my = sum(obs_y) / len(obs_y)
        var_y = max(1e-4, sum((y - my) ** 2 for y in obs_y) / max(1, len(obs_y) - 1))
        lo, hi = spec["intervention_bounds"]["v1"]
        budget = spec["intervention_budget_total"]
        eval_xs = spec["eval_query_v1"]

        interventions: List[Dict[str, float]] = []
        for turn in range(budget):
            x0 = hi if (turn % 2 == 0) else lo
            res = session.intervene(x0)
            if res["ok"]:
                interventions.append({"do_v1": res["do_v1"], "v2": res["v2"]})

        sxx = sum(item["do_v1"] ** 2 for item in interventions)
        sxy = sum(item["do_v1"] * item["v2"] for item in interventions)
        beta_hat = sxy / sxx if sxx > 1e-9 else 0.0
        se_null = math.sqrt(var_y / max(sxx, 1e-9))
        z_stat = abs(beta_hat) / max(se_null, 1e-9)

        if z_stat >= 2.2:
            return session.submit(
                {
                    "decision": "COMMIT",
                    "mechanism": "FEEDBACK_COUPLING",
                    "eval_predictions": [beta_hat * x for x in eval_xs],
                }
            )
        # Zero forward effect under do(v1): cannot separate pure reverse feedback from exogenous drive
        return session.submit(
            {
                "decision": "DECLARE_NON_IDENTIFIABLE",
                "mechanism": "NON_IDENTIFIABLE",
                "eval_predictions": [0.0 for _ in eval_xs],
            }
        )
