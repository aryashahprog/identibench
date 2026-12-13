"""Pure-Python statistical tests, cluster-robust inference, bootstrap CIs, and power analysis."""

from __future__ import annotations

import math
import random
from typing import Dict, Hashable, List, Sequence, Tuple


def mean(xs: Sequence[float]) -> float:
    if not xs:
        raise ValueError("Cannot compute mean of empty sequence")
    return sum(xs) / len(xs)


def sample_std(xs: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz's continued fraction for regularized incomplete beta function."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_stat: float, df: int) -> float:
    """Exact two-sided p-value for Student's t distribution with df >= 1."""
    if df < 1:
        raise ValueError("df must be >= 1")
    if math.isinf(t_stat):
        return 0.0
    x = df / (df + t_stat * t_stat)
    return max(0.0, min(1.0, _regularized_incomplete_beta(0.5 * df, 0.5, x)))


def student_t_crit_95(df: int) -> float:
    """Two-sided alpha=0.05 critical value for Student's t via bisection."""
    lo, hi = 1.95, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_p(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def two_sample_ks(xs: Sequence[float], ys: Sequence[float]) -> Tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov statistic D and asymptotic two-sided p-value."""
    n1 = len(xs)
    n2 = len(ys)
    if n1 == 0 or n2 == 0:
        raise ValueError("Samples must be non-empty")
    s1 = sorted(xs)
    s2 = sorted(ys)
    i = 0
    j = 0
    d_max = 0.0
    while i < n1 and j < n2:
        if s1[i] <= s2[j]:
            v = s1[i]
            while i < n1 and s1[i] == v:
                i += 1
        else:
            v = s2[j]
            while j < n2 and s2[j] == v:
                j += 1
        d = abs(i / n1 - j / n2)
        if d > d_max:
            d_max = d
    n_eff = math.sqrt((n1 * n2) / (n1 + n2))
    lam = (n_eff + 0.12 + 0.11 / n_eff) * d_max
    if lam <= 0.0:
        return d_max, 1.0
    p = 0.0
    for k in range(1, 100):
        term = (-1.0) ** (k - 1) * math.exp(-2.0 * (k * k) * (lam * lam))
        p += term
        if abs(term) < 1e-12:
            break
    p_val = max(0.0, min(1.0, 2.0 * p))
    return d_max, p_val


def energy_distance_2d(
    pts_a: Sequence[Tuple[float, float]],
    pts_b: Sequence[Tuple[float, float]],
) -> float:
    """Two-sample 2D energy distance E(A, B) >= 0 (0 iff distributions match)."""
    na = len(pts_a)
    nb = len(pts_b)
    if na == 0 or nb == 0:
        raise ValueError("Point sets must be non-empty")

    def _avg_dist_between(
        p1: Sequence[Tuple[float, float]], p2: Sequence[Tuple[float, float]]
    ) -> float:
        total = 0.0
        for x1, y1 in p1:
            for x2, y2 in p2:
                total += math.hypot(x1 - x2, y1 - y2)
        return total / (len(p1) * len(p2))

    def _avg_dist_within(p: Sequence[Tuple[float, float]]) -> float:
        m = len(p)
        total = 0.0
        for i in range(m):
            xi, yi = p[i]
            for j in range(i + 1, m):
                total += math.hypot(xi - p[j][0], yi - p[j][1])
        return (2.0 * total) / (m * m)

    ab = _avg_dist_between(pts_a, pts_b)
    aa = _avg_dist_within(pts_a)
    bb = _avg_dist_within(pts_b)
    return max(0.0, 2.0 * ab - aa - bb)


def energy_distance_permutation_test(
    pts_a: Sequence[Tuple[float, float]],
    pts_b: Sequence[Tuple[float, float]],
    n_perm: int = 199,
    seed: int = 42,
) -> Tuple[float, float]:
    """Permutation test for 2D joint distribution equality using energy distance."""
    obs_stat = energy_distance_2d(pts_a, pts_b)
    pooled = list(pts_a) + list(pts_b)
    na = len(pts_a)
    rng = random.Random(seed)
    ge_count = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        stat = energy_distance_2d(pooled[:na], pooled[na:])
        if stat >= obs_stat - 1e-15:
            ge_count += 1
    p_val = (ge_count + 1) / (n_perm + 1)
    return obs_stat, p_val


def paired_difference_analysis(
    method_a: Sequence[float],
    method_b: Sequence[float],
    n_bootstrap: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Trial-level paired statistical comparison of (method_a - method_b)."""
    if len(method_a) != len(method_b) or len(method_a) < 2:
        raise ValueError("Paired sequences must have equal length >= 2")
    diffs = [a - b for a, b in zip(method_a, method_b)]
    n = len(diffs)
    m = mean(diffs)
    sd = sample_std(diffs)
    se = sd / math.sqrt(n) if sd > 0.0 else 0.0
    t_stat = (m / se) if se > 0.0 else (math.inf if m > 0 else (-math.inf if m < 0 else 0.0))
    p_two_sided = student_t_two_sided_p(t_stat, n - 1)
    cohens_d = (m / sd) if sd > 0.0 else 0.0

    rng = random.Random(seed)
    boot_means: List[float] = []
    for _ in range(n_bootstrap):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
    boot_means.sort()
    ci_low = boot_means[int(0.025 * n_bootstrap)]
    ci_high = boot_means[int(0.975 * n_bootstrap)]

    z_alpha = 1.959963984540054
    z_beta = 0.8416212335729143
    if abs(cohens_d) > 1e-9:
        n_req_80 = math.ceil(((z_alpha + z_beta) / abs(cohens_d)) ** 2)
    else:
        n_req_80 = -1

    achieved_power = normal_cdf(abs(cohens_d) * math.sqrt(n) - z_alpha)

    return {
        "n_paired": float(n),
        "df": float(n - 1),
        "mean_diff": m,
        "std_diff": sd,
        "se_diff": se,
        "t_stat": t_stat if math.isfinite(t_stat) else 999.0,
        "p_value_two_sided": p_two_sided,
        "cohens_d": cohens_d,
        "bootstrap_ci_low": ci_low,
        "bootstrap_ci_high": ci_high,
        "n_required_power_80": float(n_req_80),
        "achieved_power_at_n": achieved_power,
    }


def cluster_paired_analysis(
    cluster_ids: Sequence[Hashable],
    method_a: Sequence[float],
    method_b: Sequence[float],
    n_bootstrap: int = 4000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Cluster-robust paired analysis aggregating repeated trials within each cluster.

    Each unique cluster_id (e.g., matched mechanism pair_id) contributes one
    independent cluster mean difference. Uses exact Student-t (df = G - 1) and
    cluster-level bootstrap (resampling whole clusters with replacement).
    """
    if not (len(cluster_ids) == len(method_a) == len(method_b)):
        raise ValueError("cluster_ids, method_a, and method_b must have equal length")

    buckets: Dict[Hashable, List[float]] = {}
    for cid, a, b in zip(cluster_ids, method_a, method_b):
        buckets.setdefault(cid, []).append(a - b)

    cluster_means = [mean(vals) for vals in buckets.values()]
    g = len(cluster_means)
    if g < 2:
        raise ValueError("Need at least 2 clusters for cluster-robust inference")

    m = mean(cluster_means)
    sd = sample_std(cluster_means)
    se = sd / math.sqrt(g) if sd > 0.0 else 0.0
    t_stat = (m / se) if se > 0.0 else (math.inf if m > 0 else (-math.inf if m < 0 else 0.0))
    df = g - 1
    p_two_sided = student_t_two_sided_p(t_stat, df)
    cohens_d_cluster = (m / sd) if sd > 0.0 else 0.0

    # Cluster bootstrap 95% CI
    rng = random.Random(seed)
    boot_means: List[float] = []
    for _ in range(n_bootstrap):
        sample = [cluster_means[rng.randrange(g)] for _ in range(g)]
        boot_means.append(sum(sample) / g)
    boot_means.sort()
    ci_low = boot_means[int(0.025 * n_bootstrap)]
    ci_high = boot_means[int(0.975 * n_bootstrap)]

    # Power calculation using Student-t critical value at df = G - 1
    t_crit = student_t_crit_95(df)
    z_beta = 0.8416212335729143
    if abs(cohens_d_cluster) > 1e-9:
        # Iterative exact df-adjusted cluster count for 80% power
        g_req = max(3, math.ceil(((1.96 + z_beta) / abs(cohens_d_cluster)) ** 2))
        for _ in range(5):
            tc = student_t_crit_95(max(1, g_req - 1))
            g_req = max(3, math.ceil(((tc + z_beta) / abs(cohens_d_cluster)) ** 2))
    else:
        g_req = -1

    achieved_power = normal_cdf(abs(cohens_d_cluster) * math.sqrt(g) - t_crit)

    return {
        "n_clusters": float(g),
        "n_total_trials": float(len(method_a)),
        "df": float(df),
        "mean_diff": m,
        "cluster_std_diff": sd,
        "cluster_se_diff": se,
        "t_stat": t_stat if math.isfinite(t_stat) else 999.0,
        "p_value_two_sided": p_two_sided,
        "cohens_d_cluster": cohens_d_cluster,
        "cluster_bootstrap_ci_low": ci_low,
        "cluster_bootstrap_ci_high": ci_high,
        "clusters_required_power_80": float(g_req),
        "achieved_power_at_clusters": achieved_power,
    }


def matthews_corrcoef(tp: int, tn: int, fp: int, fn: int) -> float:
    """Matthews Correlation Coefficient (returns 0.0 if denominator is zero)."""
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denom == 0.0:
        return 0.0
    return ((tp * tn) - (fp * fn)) / denom
