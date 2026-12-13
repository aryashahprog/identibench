# Phase 1 Reproduction & Verification Guide

**Environment**: Family 1 — Linear-Gaussian Confounder vs. Direct Causal Coupling  
**Runtime**: Pure Python 3.9+ standard library (zero third-party dependencies, \$0 API cost, CPU-only)

## 1. File Inventory (Phase 1)

- `environments/linear_gaussian_f1.py`: Analytically matched `EquivalenceSpec`, sealed `DiscoverySession` (`__slots__`, closure-isolated ground truth), `GroundTruthManifest`, and matched spec generator.
- `evaluation/stats.py`: Pure-Python two-sample KS test, 2D Energy Distance permutation test, paired difference tests, bootstrap 95% CIs, Cohen's $d$, Matthews Correlation Coefficient (MCC), and power analysis.
- `evaluation/evaluator.py`: Deterministic judge-free evaluator implementing the 7-label outcome taxonomy, Bayes-floor-normalized Skill Gain (NSG), EIG efficiency ratio, and calibration metrics.
- `agents/protocol.py`: Dual-mode `TurnRequest`/`TurnResponse` contract for future Antigravity interactive sessions and API adapters.
- `agents/baselines.py`: `ExplicitCompetenceOracle`, `PassiveBayesBaseline`, `PassiveOLSBaseline`, `AlwaysAbstainBaseline`, `RandomInterventionBaseline`, `LHSInterventionBaseline`, and `ClassicalOEDBaseline` (sharing an identical Bayesian posterior module to isolate experiment selection from fitting).
- `tests/test_phase1.py`: 9 automated unit tests covering analytical equivalence, numerical indistinguishability, interventional separation, information leakage/sealing, budget enforcement, reproducibility, and all 7 evaluator outcome labels.
- `experiments/phase1_pilot.py`: Frozen pilot runner generating immutable artifacts in `results/phase1/`.
- `results/phase1/`:
  - `phase1_summary.json`: Complete audit, baseline summaries, paired statistics, power analysis, and Go/No-Go calibration gates.
  - `phase1_baseline_table.csv`: Compact baseline comparison table across $B \in \{1, 2, 4\}$.
  - `phase1_runs.jsonl`: Full per-trial immutable evaluation records (6,480 trials total).

## 2. Exact Reproduction Commands

Run from the repository root (`/Users/arya/Downloads/scientific-discovery-benchmark`):

```bash
# 1. Run all automated verification tests (9 tests, ~3.5s on CPU)
PYTHONPATH=. python3 -m unittest discover -s tests -v

# 2. Run the full Phase 1 pilot & calibration gate suite (~15s on CPU)
PYTHONPATH=. python3 experiments/phase1_pilot.py
```

Both commands are deterministic (`master_seed = 20261212`, `seeds = [101, 202, 303]`) and reproduce identical `transcript_sha256` hashes and summary metrics bit-for-bit.

## 3. Verified Phase 1 Results Summary

### Analytical & Numerical Audit
- **Analytical Equivalence**: All 30/30 matched pairs passed (`max_covariance_discrepancy = 4.44e-16`, machine epsilon).
- **Numerical Sanity Audit** (10 pairs, $N=2500$ KS / $N=250$ 2D Energy Distance, 99 permutations): Mean KS $p(X)=0.5604$, mean KS $p(Y)=0.3903$, mean 2D Energy $p=0.4810$ (`9/10` with $p > 0.05$).
- **Zero Schema Leakage**: `30/30` pairs produce identical visible `task_spec` payloads (excluding `task_id`), enforcing a 50% schema-only shortcut ceiling.
- **Stage 0 Explicit-Competence Oracle**: `60/60` (`100.0%`) accuracy, `0.0000` excess MSE, `NSG = 1.0000`.

### Interventional Baseline Performance ($N=180$ paired trials per budget)

| Budget | Baseline | Mech Accuracy | Mean NSG | Mean Excess MSE | Mean EIG Efficiency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| $B=1$ | Passive Calibrated Bayes | 0.00% | -0.0128 | 0.6099 | 0.0000 |
| $B=1$ | Passive Naive OLS | 50.00% | -1.0589 | 1.2369 | 0.0000 |
| $B=1$ | Random Intervention | 67.22% | 0.2046 | 0.4787 | 0.3591 |
| $B=1$ | LHS Intervention | 72.22% | 0.2397 | 0.4430 | 0.3800 |
| $B=1$ | **Classical OED** | **86.11%** | **0.5579** | **0.2406** | **1.0000** |
| $B=2$ | Random Intervention | 76.11% | 0.2915 | 0.4161 | 0.3588 |
| $B=2$ | LHS Intervention | 77.78% | 0.4301 | 0.3371 | 0.3914 |
| $B=2$ | **Classical OED** | **91.67%** | **0.7467** | **0.1366** | **1.0000** |
| $B=4$ | Random Intervention | 86.67% | 0.5826 | 0.2446 | 0.3726 |
| $B=4$ | LHS Intervention | 90.56% | 0.6692 | 0.1827 | 0.3566 |
| $B=4$ | **Classical OED** | **95.56%** | **0.8812** | **0.0631** | **1.0000** |

### Paired Power Analysis ($B=2$, Primary Pilot Budget)
- **OED vs. Random**: $\Delta\text{NSG} = +0.4552$, 95% bootstrap CI $[0.2949,\, 0.6206]$, $p = 6.36 \times 10^{-8}$, Cohen's $d = 0.403$, required $n_{80\%} = 49$.
- **OED vs. LHS**: $\Delta\text{NSG} = +0.3167$, 95% bootstrap CI $[0.1640,\, 0.4623]$, $p = 2.05 \times 10^{-5}$, Cohen's $d = 0.317$, required $n_{80\%} = 78$.
- **OED vs. Passive Bayes**: $\Delta\text{NSG} = +0.7596$, 95% bootstrap CI $[0.6560,\, 0.8557]$, $p < 10^{-16}$, Cohen's $d = 1.071$, required $n_{80\%} = 7$.

## 4. Known Limitation Flagged for Phase 2

In Phase 1, `Random`, `LHS`, and `ClassicalOED` achieve `combined_identifiability_mcc = 1.0` solely because Family 1 has no passively identifiable ($B=0$) regime, so checking `intervention_budget_total == 0` trivially signals non-identifiability. Phase 2 must pair passively identifiable ($B=0$) and passively non-identifiable ($B=0$) tasks with identical schemas so abstention calibration tests genuine epistemic reasoning rather than budget inspection.
