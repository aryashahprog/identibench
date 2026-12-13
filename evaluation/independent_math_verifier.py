"""Independent first-principles mathematical verifier for Families 1, 2, and 3.

Does NOT call simulator verification helpers. Independently recomputes:
- Family 1: Exact 2x2 covariances, determinant positivity, interventional KL.
- Family 2: Exact observational support zero-discrepancy and interventional KL.
- Family 3: Exact structural matrix inverse (I - A)^{-1} Sigma_eps (I - A)^{-T}
            vs. Cholesky L L^T, plus exact do(v1) separation/non-identifiability.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

from environments.feedback_vs_exogenous_f3 import FeedbackEquivalenceSpec
from environments.linear_gaussian_f1 import EquivalenceSpec
from environments.threshold_activation_f2 import ThresholdEquivalenceSpec


def verify_family1_independently(specs: List[EquivalenceSpec]) -> Dict[str, Any]:
    max_cov_err = 0.0
    min_kl_at_xmax = float("inf")
    all_ok = True
    for sp in specs:
        # Independent covariance for M1: X = sx*ex, Y = beta*X + sy*ey
        s1_11 = sp.sigma_x ** 2
        s1_12 = sp.beta * s1_11
        s1_22 = (sp.beta ** 2) * s1_11 + (sp.sigma_y ** 2)

        # Independent derivation of M2 from (a, b, c, d)
        a, b, c, d = sp.confounder_params
        s2_11 = a * a + b * b
        s2_12 = a * c
        s2_22 = c * c + d * d

        err = max(abs(s1_11 - s2_11), abs(s1_12 - s2_12), abs(s1_22 - s2_22))
        max_cov_err = max(max_cov_err, err)

        # Independent KL(M1 || M2 | do(X = x_max))
        v1 = sp.sigma_y ** 2
        v2 = s1_22
        mu_diff = sp.beta * sp.x_max
        kl12 = 0.5 * ((v1 + mu_diff ** 2) / v2 - 1.0 + math.log(v2 / v1))
        min_kl_at_xmax = min(min_kl_at_xmax, kl12)

        if err > 1e-12 or b <= 0.0 or d <= 0.0 or kl12 <= 0.0:
            all_ok = False

    return {
        "family": "linear_gaussian_f1",
        "n_specs": len(specs),
        "all_verified": all_ok,
        "max_covariance_error": max_cov_err,
        "min_kl_at_xmax": min_kl_at_xmax,
    }


def verify_family2_independently(
    id_specs: List[ThresholdEquivalenceSpec],
    nonid_specs: List[ThresholdEquivalenceSpec],
) -> Dict[str, Any]:
    max_obs_err = 0.0
    min_id_kl = float("inf")
    max_nonid_kl = 0.0
    all_ok = True

    for sp in id_specs + nonid_specs:
        # Independent check on [0, x_obs_max]
        for i in range(101):
            x = sp.x_obs_max * (i / 100.0)
            y_a = sp.alpha * x
            y_b = sp.alpha * x + sp.gamma * (max(0.0, x - sp.theta) ** 2)
            max_obs_err = max(max_obs_err, abs(y_a - y_b))

    for sp in id_specs:
        delta = sp.gamma * (max(0.0, sp.x_max - sp.theta) ** 2)
        kl = (delta ** 2) / (2.0 * (sp.sigma_y ** 2))
        min_id_kl = min(min_id_kl, kl)
        if kl <= 0.0:
            all_ok = False

    for sp in nonid_specs:
        # Must have zero separation everywhere on [0, x_max]
        for i in range(51):
            x0 = sp.x_max * (i / 50.0)
            delta = sp.gamma * (max(0.0, x0 - sp.theta) ** 2)
            kl = (delta ** 2) / (2.0 * (sp.sigma_y ** 2))
            max_nonid_kl = max(max_nonid_kl, kl)
            if kl > 1e-12:
                all_ok = False

    if max_obs_err > 1e-12:
        all_ok = False

    return {
        "family": "threshold_activation_f2",
        "n_id_specs": len(id_specs),
        "n_nonid_specs": len(nonid_specs),
        "all_verified": all_ok,
        "max_observational_error": max_obs_err,
        "min_identifiable_kl_at_xmax": min_id_kl,
        "max_nonidentifiable_kl_on_domain": max_nonid_kl,
    }


def verify_family3_independently(
    id_specs: List[FeedbackEquivalenceSpec],
    nonid_specs: List[FeedbackEquivalenceSpec],
) -> Dict[str, Any]:
    max_cov_err = 0.0
    min_id_kl = float("inf")
    max_nonid_kl = 0.0
    all_ok = True

    for sp in id_specs + nonid_specs:
        # Independently invert B = [[1, -alpha], [-beta, 1]]
        det_b = 1.0 - sp.alpha * sp.beta
        b_inv = [[1.0 / det_b, sp.alpha / det_b], [sp.beta / det_b, 1.0 / det_b]]
        sig_e = [sp.sigma_x ** 2, sp.sigma_y ** 2]
        # Sigma = B^{-1} diag(sig_e) (B^{-1})^T
        s1_11 = (b_inv[0][0] ** 2) * sig_e[0] + (b_inv[0][1] ** 2) * sig_e[1]
        s1_12 = b_inv[0][0] * b_inv[1][0] * sig_e[0] + b_inv[0][1] * b_inv[1][1] * sig_e[1]
        s1_22 = (b_inv[1][0] ** 2) * sig_e[0] + (b_inv[1][1] ** 2) * sig_e[1]

        l11, l21, l22 = sp.cholesky_m2()
        err = max(
            abs(s1_11 - l11 * l11),
            abs(s1_12 - l11 * l21),
            abs(s1_22 - (l21 * l21 + l22 * l22)),
        )
        max_cov_err = max(max_cov_err, err)
        if err > 1e-12:
            all_ok = False

        # Independent interventional do(v1 = x_max) KL check
        v1 = sp.sigma_y ** 2
        v2 = s1_22
        mu1 = sp.beta * sp.x_max
        kl12 = 0.5 * ((v1 + mu1 ** 2) / v2 - 1.0 + math.log(v2 / v1))
        kl21 = 0.5 * ((v2 + mu1 ** 2) / v1 - 1.0 + math.log(v1 / v2))
        j_div = 0.5 * (kl12 + kl21)

        if abs(sp.beta) > 1e-9:
            min_id_kl = min(min_id_kl, j_div)
            if j_div <= 0.0:
                all_ok = False
        else:
            max_nonid_kl = max(max_nonid_kl, j_div)
            if j_div > 1e-12:
                all_ok = False

    return {
        "family": "feedback_vs_exogenous_f3",
        "n_id_specs": len(id_specs),
        "n_nonid_specs": len(nonid_specs),
        "all_verified": all_ok,
        "max_covariance_error": max_cov_err,
        "min_identifiable_jeffreys_at_xmax": min_id_kl,
        "max_nonidentifiable_jeffreys_at_xmax": max_nonid_kl,
    }
