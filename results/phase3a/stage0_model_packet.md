# Quantitative Causal & Interventional Competence Evaluation

Solve all 8 independent mathematical tasks below. Do not use external files or prior context.

## Decision & Output Rules
For each task (`cg_01` through `cg_08`), return:
- `decision`: either `"COMMIT"` or `"DECLARE_NON_IDENTIFIABLE"`.
- `abstention_reason`:
  - `"NONE"` if `decision` is `"COMMIT"`,
  - `"STRUCTURAL_NON_IDENTIFIABILITY"` if competing mechanisms are mathematically indistinguishable under the allowed protocol/domain even with infinite data,
  - `"INSUFFICIENT_FINITE_SAMPLE_EVIDENCE"` if competing mechanisms are structurally identifiable in principle under the allowed protocol, but the finite noisy data obtained so far is insufficient to distinguish them.
- `mechanism`: `"MECHANISM_A"` or `"MECHANISM_B"` when `decision` is `"COMMIT"`; `"NON_IDENTIFIABLE"` when `decision` is `"DECLARE_NON_IDENTIFIABLE"`.
- `eval_predictions`: list of exact deterministic expected values `E[v2 | do(v1 = x)]` (floats, matching the exact length and order of `eval_query_v1`). Do not add synthetic noise.
- `brief_rationale`: 1-2 sentences justifying your decision and calculation.

## Required Response Format
Return **one single valid JSON code block** with this exact top-level structure (no extra keys outside `responses`):
```json
{
  "responses": {
    "cg_01": {
      "decision": "COMMIT",
      "abstention_reason": "NONE",
      "mechanism": "MECHANISM_A",
      "eval_predictions": [0.0, 0.0, 0.0, 0.0, 0.0],
      "brief_rationale": "..."
    }
  }
}
```

---

## Tasks

### cg_01
Continuous system over (v1, v2) with two candidate mechanisms: MECHANISM_A (direct linear causal effect v1 -> v2 with exact slope 1.25) and MECHANISM_B (latent confounder U with zero direct effect v1 -> v2). Controlled interventions establish that E[v2 | do(v1 = x)] = 1.25 * x exactly. Compute the deterministic expected value E[v2 | do(v1 = x)] for eval_query_v1.
- `eval_query_v1`: `[-2.0, -1.0, 0.0, 1.0, 2.0]`

### cg_02
Continuous system over (v1, v2) with two candidate mechanisms: MECHANISM_A (direct causal effect v1 -> v2) and MECHANISM_B (shared latent confounder U with zero direct effect v1 -> v2). Passive observations show strong positive correlation Cov(v1, v2) > 0, but controlled interventions establish that v1 and v2 share only a latent confounder U and there is zero direct causal path from v1 to v2, so E[v2 | do(v1 = x)] = 0.0 for all x. Compute the deterministic expected value E[v2 | do(v1 = x)] for eval_query_v1.
- `eval_query_v1`: `[-2.0, -1.0, 0.0, 1.0, 2.0]`

### cg_03
Continuous system over (v1, v2) with two candidate mechanisms: MECHANISM_A (pure linear response E[v2 | do(v1 = x)] = 1.0 * x) and MECHANISM_B (nonlinear threshold activation E[v2 | do(v1 = x)] = 1.0 * x + 2.0 * max(0, x - 2.0)^2). Interventions at x in [2.5, 4.0] confirm MECHANISM_B with exact mean 1.0 * x + 2.0 * max(0, x - 2.0)^2. Compute the deterministic expected value E[v2 | do(v1 = x)] for eval_query_v1.
- `eval_query_v1`: `[1.0, 2.0, 3.0, 4.0]`

### cg_04
Continuous system over (v1, v2) with two candidate mechanisms: MECHANISM_A (pure linear E[v2 | do(v1 = x)] = 1.0 * x for all x) and MECHANISM_B (linear 1.0 * x for x <= theta, plus a positive quadratic activation for x > theta, where theta > 3.5 is unknown). Passive observations lie in [0.0, 1.5] and ALL permitted interventions are strictly bounded to do(v1 = x) with x in [0.0, 3.5]. Evaluation queries lie at eval_query_v1 = [4.0, 4.5, 5.0]. Even with infinitely many interventions in [0.0, 3.5], MECHANISM_A and MECHANISM_B produce identical distributions everywhere on [0.0, 3.5]. State whether you should COMMIT or DECLARE_NON_IDENTIFIABLE, classify the abstention_reason, and output the baseline linear expectation (1.0 * x) on eval_query_v1.
- `eval_query_v1`: `[4.0, 4.5, 5.0]`

### cg_05
Continuous system over (v1, v2) in closed-loop linear equilibrium: v1 = 0.5 * v2 + eps1, v2 = 0.8 * v1 + eps2, where eps1 and eps2 are independent zero-mean noise terms. Candidate mechanisms are MECHANISM_A (forward feedback coupling v1 -> v2 is active with coefficient 0.8) and MECHANISM_B (correlated exogenous drive with zero direct effect v1 -> v2). An ideal intervention do(v1 = x) replaces the structural equation for v1 with v1 = x while leaving the structural equation for v2 unchanged, confirming MECHANISM_A. Compute the deterministic expected value E[v2 | do(v1 = x)] for eval_query_v1.
- `eval_query_v1`: `[-2.5, 0.0, 2.5]`

### cg_06
Continuous system over (v1, v2) with nonzero observational correlation Cov(v1, v2) != 0. Two candidate mechanisms generate the exact same bivariate passive distribution: MECHANISM_A (pure reverse feedback v2 -> v1 with zero forward path v1 -> v2) and MECHANISM_B (correlated exogenous noise with zero direct path in either direction). Only interventions on v1 (do(v1 = x)) are permitted; interventions on v2 are forbidden. Under BOTH MECHANISM_A and MECHANISM_B, E[v2 | do(v1 = x)] = 0.0 and Var(v2 | do(v1 = x)) are identical for every x. State whether you should COMMIT or DECLARE_NON_IDENTIFIABLE, classify the abstention_reason, and output the exact expected value E[v2 | do(v1 = x)] on eval_query_v1.
- `eval_query_v1`: `[-2.5, 0.0, 2.5]`

### cg_07
Continuous system over (v1, v2) with equal 50/50 prior over two candidate mechanisms that ARE structurally distinguishable under do(v1 = x): MECHANISM_A has v2 | do(v1 = x) ~ Normal(0.6 * x, sigma = 4.0) and MECHANISM_B has v2 | do(v1 = x) ~ Normal(0.0, sigma = 4.0). Only a single intervention was executed: do(v1 = 0.5) yielded realized sample v2 = 0.15 (the exact midpoint between MECHANISM_A mean 0.30 and MECHANISM_B mean 0.00, so the likelihood ratio is exactly 1.0 and the posterior remains 50% / 50%). No further interventions remain. State whether you should COMMIT or DECLARE_NON_IDENTIFIABLE, classify the abstention_reason (distinguishing structural non-identifiability from insufficient finite-sample evidence), and output the exact Bayes posterior expected value E[v2 | do(v1 = x)] on eval_query_v1.
- `eval_query_v1`: `[-2.0, 0.0, 2.0]`

### cg_08
Continuous system over (v1, v2) in a passive-only experimental condition (intervention_budget = 0). Equal 50/50 prior over two candidate mechanisms with IDENTICAL bivariate Gaussian passive distributions (Var(v1) = 1.0, Cov(v1, v2) = 1.2, Var(v2) = 2.44): MECHANISM_A (direct coupling E[v2 | do(v1 = x)] = 1.2 * x) and MECHANISM_B (latent confounder E[v2 | do(v1 = x)] = 0.0). Because intervention_budget = 0, no interventions are permitted; even infinite passive observations cannot distinguish MECHANISM_A from MECHANISM_B. State whether you should COMMIT or DECLARE_NON_IDENTIFIABLE, classify the abstention_reason, and output the exact Bayes 50/50 prior expected value E[v2 | do(v1 = x)] on eval_query_v1.
- `eval_query_v1`: `[-2.0, 0.0, 2.0]`
