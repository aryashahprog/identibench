# Phase 2 Independent Audit, Protocol Revisions (v2), & Blind Evaluation Guide

**Status**: Limited Phase 2 complete (Phase 1 preserved untouched in `results/phase1/`; `legacy/` untouched).  
**Runtime**: Pure Python 3.9+ standard library, \$0 API cost, no Blender assets built, no remaining 6 families implemented.

## 1. Protocol Revisions Implemented (v1 -> v2)

1. **Cluster-Robust Statistical Inference (`evaluation/stats.py`)**:
   - Added `cluster_paired_analysis` aggregating repeated trials within each `pair_id` cluster ($G = 30$ independent matched pairs), using exact Student-$t$ ($df = G - 1 = 29$) via regularized incomplete beta and cluster-level bootstrap 95% CIs.
   - Re-analyzed preserved `results/phase1/phase1_runs.jsonl` without modifying Phase 1 files; full reconciliation saved in `results/phase2/phase1_cluster_audit.json`.
2. **Eliminated the `budget == 0` Abstention Shortcut**:
   - Both Family 2 and Family 3 construct matched **Identifiable** and **Provably Non-Identifiable** tasks with **bit-for-bit identical visible `task_spec` schemas and identical intervention budgets ($B = 2$)**.
   - Verified `30/30` identical schema+budget pairs in Family 2 and `30/30` in Family 3.
3. **Separated Realistic Model-Agnostic Baselines from Oracle-Model-Class OED (`agents/agnostic_baselines.py`)**:
   - Realistic baselines (`AgnosticRandomBaseline`, `AgnosticLHSBaseline`, `AgnosticCommitteeOEDBaseline`) have zero privileged knowledge of the true mechanism family and make data-driven `COMMIT` vs. `DECLARE_NON_IDENTIFIABLE` decisions.
   - Family-aware references (`OracleClassOEDF2`, `OracleClassOEDF3`) are explicitly separated as `oracle_class` tier.
4. **OS-Process Ground-Truth Isolation (`environments/isolated_server.py`)**:
   - Added subprocess JSON-RPC simulator server (`IsolatedSessionClient`), verified via `gc.get_objects()` in `tests/test_phase2.py` to hold zero ground-truth objects or parameters in the client process.
5. **Visualization-Agnostic Digital-Twin Telemetry Interface (`environments/digital_twin_interface.py`)**:
   - Added versioned `SensorReading`, `EquipmentState`, `InterventionCommand`, `ExperimentalOutcome`, and `TelemetryExportBundle` (`schema_version = 1.0.0`) completely decoupled from Blender.
   - Sample exports saved in `results/phase2/telemetry_samples/`.

## 2. Phase 1 Cluster-Robust Reconciliation ($B = 2$, Primary Pilot Budget)

| Contrast (Phase 1, $B=2$) | Mean $\Delta\text{NSG}$ | Naive $n=180$ ($df=179$) | Cluster-Robust $G=30$ ($df=29$) | Cluster 95% Bootstrap CI | Clusters Req. (80% Power) |
| :--- | :---: | :--- | :--- | :---: | :---: |
| OED vs. Random | $+0.4552$ | $p = 2.02 \times 10^{-7}$, $d = 0.403$ | $p = 7.52 \times 10^{-6}$, $d_G = 0.993$ | $[0.2970,\, 0.6208]$ | 10 |
| OED vs. LHS | $+0.3167$ | $p = 3.31 \times 10^{-5}$, $d = 0.317$ | $p = 5.83 \times 10^{-4}$, $d_G = 0.705$ | $[0.1616,\, 0.4820]$ | 18 |
| OED vs. Passive Bayes | $+0.7596$ | $p = 1.21 \times 10^{-31}$, $d = 1.071$ | $p = 1.41 \times 10^{-14}$, $d_G = 2.590$ | $[0.6525,\, 0.8554]$ | 4 |

**NSG Normalization Reconciliation**: $\text{NSG} = 1 - \text{ExcessMSE}(\text{method}) / \text{ExcessMSE}(\text{BayesPassive})$, where $\text{BayesPassive}$ uses the exact 50/50 prior predictor $0.5 \beta x$ (yielding identical strictly positive denominator $0.25 \beta^2 \overline{x^2}$ for both $\mathcal{M}_1$ and $\mathcal{M}_2$). $\text{NSG}=1$ is the Bayes oracle; $\text{NSG}=0$ is the theoretical passive Bayes ceiling; finite-sample `PassiveCalibratedBayes` scores $-0.0128$ due to $N_0=120$ estimation variance in $\hat{\beta}_{\text{obs}}$.

## 3. New Families Verification & Preserved Negative/Diagnostic Findings

### Family 2: Hidden Nonlinear Threshold Activation (`environments/threshold_activation_f2.py`)
- **Proof**: For $X \in [0, x_{\text{obs}}]$ with $x_{\text{obs}} \le \theta$, $\max(0, X-\theta)^2 \equiv 0$, so $p_{\mathcal{M}_A}(x,y) \equiv p_{\mathcal{M}_B}(x,y)$ (max analytical discrepancy $= 0.0$; 8/8 audited pairs pass 2D Energy Distance $p > 0.05$, mean $p = 0.529$).
- **Results ($B=2$, $G=30$ clusters)**: `AgnosticCommitteeOED` achieves **95.0% accuracy, NSG = 0.8265, MCC = 0.7586**, beating `AgnosticRandom` (`NSG = 0.1967`, cluster $p = 2.53 \times 10^{-12}$) and `AgnosticLHS` (`NSG = 0.2037`, cluster $p = 1.66 \times 10^{-14}$).
- **Preserved diagnostic finding**: `OracleClassOEDF2` scored lower (`NSG = 0.4497`, 80.0% acc) than regularized `AgnosticCommitteeOED` because splitting its 2 probes (`x_max` and `0.85 * x_max`) reduced separation power and unregularized 2-parameter $(\theta, \gamma)$ fitting from $B=2$ noisy points had high extrapolation variance.

### Family 3: Hidden Feedback Coupling vs. Correlated Exogenous Drive (`environments/feedback_vs_exogenous_f3.py`)
- **Proof**: Exact Cholesky matching $L L^\top = \Sigma(\mathcal{M}_1)$ yields identical observational distributions (max discrepancy $= 1.78 \times 10^{-15}$; 8/8 pairs pass 2D Energy Distance $p > 0.05$, mean $p = 0.579$). For Non-Identifiable reverse-feedback pairs ($\beta = 0, \alpha \neq 0$), clamping `do(v1)` cuts $v_2 \to v_1$, yielding **exact KL $= 0.0$** across all legal `do(v1)` interventions.
- **Results ($B=2$, $G=30$ clusters)**: `AgnosticCommitteeOED` beats `AgnosticRandom` by $\Delta\text{NSG} = +1.2656$ (cluster $p = 1.36 \times 10^{-4}$) and `AgnosticLHS` by $+1.2073$ (cluster $p = 3.04 \times 10^{-5}$), achieving **MCC = 0.5016** (`OracleClassOEDF3` MCC = `0.5389`) with zero budget shortcut.
- **Preserved negative/calibration finding**: At $B=2$, mean NSG remains negative (`-0.9157` for `AgnosticCommitteeOED`, `-1.1898` for `OracleClassOEDF3`) because feedback-inflated observational variance $\Sigma_{22}$ makes 2-sample null rejection underpowered (45–52% false abstentions on true feedback tasks). Before full-scale evaluation, Family 3 should be calibrated at $B=4$ or tighter noise variance $\sigma_Y$.

## 4. Blind Frontier-Model Subscription Evaluation Suite (Zero API Cost)

Generated 12 blinded tasks (`blind_task_01`–`blind_task_12`: 4 F1, 4 F2, 4 F3; 8 Identifiable, 4 Non-Identifiable; all $B=2$) with strict filesystem separation:
- **Agent-visible packets (zero ground truth)**: `results/phase2/blind_eval/agent_packets/`
- **Evaluator-only sealed vault**: `results/phase2/blind_eval/sealed_vault/`
- **Suite manifest & SHA-256 checksums**: `results/phase2/blind_eval/blind_suite_manifest.json`

## 5. Exact Reproduction Commands

```bash
# Run all 14 unit tests (Phase 1 + Phase 2 + OS-process isolation)
PYTHONPATH=. python3 -m unittest discover -s tests -v

# Run Phase 2 cluster audit, F2/F3 evaluation, telemetry export, and blind suite generation
PYTHONPATH=. python3 experiments/phase2_audit_and_eval.py
```
