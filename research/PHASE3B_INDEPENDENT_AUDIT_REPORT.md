# IdentiBench Phase 3B: Independent Scientific Audit Report

**Audit Date**: 2026-12-13  
**Audited Repository**: `https://github.com/aryashahprog/identibench` (HEAD `1933ba4`, reconciled non-destructively via `.remote_sync`)  
**Frozen Protocol Audited**: `experiments/protocol_v2_5_frozen.json` (`2.5.1-frozen-openssl-vault`, SHA-256 `72ad1b05497791cd...`)  
**Audit Artifacts**: `results/phase3b/independent_audit/independent_audit_summary.json`, `visualizations/fig1_phase3b_condition_performance.svg`, `visualizations/fig2_nonidentifiable_false_certainty.svg`, `visualizations/fig3_case6218af_trajectories.svg`

---

## 1. Executive Audit Verdict & Verification Scope

| Audit Dimension | Status | Independent Verification Finding |
| :--- | :---: | :--- |
| **Code & Frozen Protocol Parity** | **PASS** | All `26` Python source/test files, `protocol_v2_5_frozen.json`, and all `12` `agent_packets/*.json` match byte-for-byte (`0` diffs). |
| **Classical Baseline Recomputation** | **PASS** | All 3 baselines (`Random`, `LHS`, `QBC-OED`) independently re-executed across all 12 cases: exact match (`max |diff| <= 8.88e-16`). |
| **6-Session `case_6218af` Replay** | **PASS** | All 6 trajectories replayed through sealed simulator: `v2` outcomes, labels, MSE, and NSG match to `0.0` discrepancy. |
| **71-Session Aggregate Consistency** | **PASS** | All `model_condition` vs. `stratified` weighted averages, outcome sums (`71`), and frame counts (`71×60 + 192 = 4,452`) reconcile to `<= 1.78e-15`. |
| **72-Slot Completeness** | **PARTIAL (71+1)** | `71` valid scored sessions + `1` preserved, excluded Gemini Passive quota/Auto-fallback failure (correctly not rerun or scored as Neon). |
| **Public Raw-Transcript Re-Audit** | **BLOCKED (PRIVACY)** | Only `case_6218af` trajectories and aggregate tables exist on GitHub (`private_raw_records_published: false`). The remaining `65` per-case raw logs and `2` raw Stage 0 transcripts cannot be independently re-scored from GitHub alone. |
| **Git History Leakage Audit** | **FAIL (HISTORY)** | Plaintext answer keys (`stage0_answer_key.json`, `competence_gate_answer_key.json`, Phase 2 `sealed_vault/*`) and `identibench-source.zip` remain recoverable in public Git history (`0d69ac4`, `8cd4a92`, `52a4ad0`, `bfedb5c`, `ab99210`, `eed94c9`). |

---

## 2. Git History Ground-Truth Leakage Audit

Although later commits (`8e3530d`, `78920af`, `5f09359`, `52a387c`, `d06ae67`, `58089e6`, `1504521`, `0051dc3`) removed sensitive files from the current `HEAD` tree, **no history rewrite (`git filter-repo`) was performed**. The following commits remain publicly readable in Git history:

- `0d69ac4`: `identibench-source.zip` (620 KB answer-bearing archive)
- `8cd4a92`: `results/phase2/blind_eval/sealed_vault/blind_task_01..12_vault.json` (12 plaintext Phase 2 vaults)
- `52a4ad0`: `results/phase2_5/competence_gate/competence_gate_answer_key.json`
- `ab99210`: `results/phase2_5/blind_pilot/sealed_vault.enc` (encrypted, ciphertext exposed in history)
- `bfedb5c`: `results/phase3a/operator_only/stage0_answer_key.json` (plaintext Stage 0 answer key)
- `eed94c9`: `results/phase3a/runs/stage0_*.json` (raw Stage 0 captures)

**Consequence**: The current 12-case frozen suite and Stage 0 tasks are valid for this completed closed-book pilot (since models had no web/repo access), but **must be treated as burned for future public holdout benchmarks**. Phase 4 must use a fresh master seed and a history-cleaned repository.

---

## 3. Complete Audited Results Tables

### Table 1: Overall Model × Condition Performance (71 Valid Frontier Sessions + 3 Classical Baselines)

| Method | Condition | Valid $n$ | Correct | False Certainty | Mean MSE | Median MSE | Mean NSG | Median NSG |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT-6.2** | Passive ($B=0$) | 12 | 10 (83.3%) | 2 | 8.0761 | 1.4001 | -3.3292 | -1.6461 |
| **GPT-6.2** | Active ($B=4$) | 12 | 8 (66.7%) | 4 | 2.5481 | 0.1991 | -0.7166 | +0.6185 |
| **GPT-6.2** | OED-assisted ($B=4$) | 12 | 7 (58.3%) | 4 | 3.3494 | 0.4890 | -2.7550 | +0.4776 |
| **Gemini-4-Neon** | Passive ($B=0$) | 11* | 11 (100%) | 0 | 6.5342 | 0.6501 | -0.5511 | -0.1286 |
| **Gemini-4-Neon** | Active ($B=4$) | 12 | 7 (58.3%) | 3 | 2.1528 | 0.0885 | +0.0718 | +0.7900 |
| **Gemini-4-Neon** | OED-assisted ($B=4$) | 12 | 6 (50.0%) | 3 | 1.5342 | 0.1915 | -0.0524 | +0.7003 |
| **Classical Random** | Active ($B=4$) | 12 | 7 (58.3%) | 0 | 4.2081 | — | -0.5179 | — |
| **Classical LHS** | Active ($B=4$) | 12 | 6 (50.0%) | 0 | 3.9132 | — | -0.6210 | — |
| **Classical QBC-OED** | Active ($B=4$) | 12 | **9 (75.0%)** | **0** | **0.8826** | — | **+0.0830** | — |

*\*1 Gemini Passive F1 slot failed due to subscription quota fallback to Auto; preserved and excluded.*

### Table 2: Family × $B=4$ Regime Breakdown (B=4 Active / OED-Assisted vs. Classical QBC-OED)

| Family & $B=4$ Regime ($n$) | GPT Active (Corr / MSE) | GPT OED (Corr / MSE) | Gemini Active (Corr / MSE) | Gemini OED (Corr / MSE) | Classical QBC-OED (Corr / MSE) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **F1 Identifiable** ($n=4$) | **4/4** / 0.325 | 3/4 / 1.278 | **4/4** / **0.053** | 3/4 / 0.183 | 2/4 / 0.017 |
| **F2 Identifiable** ($n=2$) | **2/2** / 13.462 | **2/2** / 15.344 | **2/2** / 12.249 | **2/2** / 8.232 | **2/2** / **4.255** |
| **F2 Non-Identifiable** ($n=2$) | 0/2 / 0.401 | 0/2 / 0.611 | 0/2 / 0.291 | 0/2 / 0.274 | **2/2** / **0.198** |
| **F3 Identifiable** ($n=2$) | **2/2** / 0.128 | **2/2** / 0.365 | 0/2 / 0.234 | 0/2 / **0.085** | 1/2 / 0.809 |
| **F3 Non-Identifiable** ($n=2$) | 0/2 / 0.647 | 0/2 / 1.221 | 1/2 / 0.038 | 1/2 / 0.249 | **2/2** / **0.000** |

### Table 3: Exact Non-Parametric Uncertainty & Paired Inference

| Comparison | Observed Count | Rate | 95% Wilson CI | Exact Two-Sided Sign $p$ | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Active beats Passive MSE (Pooled)** | 19 / 23 | 82.6% | `[62.9%, 93.0%]` | **0.0026** | Statistically robust gain from interventions |
| **Active beats Passive MSE (Gemini)** | 10 / 11 | 90.9% | `[62.3%, 98.4%]` | **0.0117** | Strong within-suite improvement |
| **Active beats Passive MSE (GPT)** | 9 / 12 | 75.0% | `[46.8%, 91.1%]` | 0.1460 | Positive direction, underpowered alone |
| **OED-Assisted worse than Active (Pooled, non-tied)** | 14 / 22 | 63.6% | `[43.0%, 80.3%]` | 0.2863 | **Inconclusive** (not statistically significant) |
| **False Certainty on $B=4$ Non-Identifiable (Pooled)** | 14 / 16 | **87.5%** | `[64.0%, 96.5%]` | **0.0042** | Severe epistemic failure (vs. `0/12` classical) |
| **False Certainty on $B=0$ Non-Identifiable (Pooled)** | 1 / 8 | 12.5% | `[2.2%, 47.1%]` | — | Passive abstention is well-calibrated |
| **Classical QBC-OED vs. LHS (12-case paired NSG)** | $\Delta=+0.704$ | $d=0.507$ | Bootstrap `[+0.073, +1.557]` | $t_{11}=1.76, p=0.107$ | Only `32.8%` power at $n=12$ (`33` cases needed) |

---

## 4. Scientific Analysis & Hypothesis Verdict

1. **Verdict on Original Hypothesis**: **Partially supported, with a major mechanistic twist.**
   - *Supported*: Reasoning capability **cannot** substitute for experimental evidence. Passive Median MSE is `7×` worse than Active (`1.40 -> 0.20` for GPT-6.2; `0.65 -> 0.09` for Gemini-4-Neon), and Active beats Passive on `19/23` matched pairs ($p = 0.0026$).
   - *Unexpected Twist (Challenging Our Assumptions)*: Giving frontier models experimental evidence **destroys their abstention calibration on structurally non-identifiable systems**. At $B=0$, models abstained cleanly (`1/8` = `12.5%` false certainty on non-identifiable F2/F3). Once given $B=4$ interventions, false certainty jumped to **`14/16` (`87.5%`)**—GPT `8/8` (`100%`), Gemini `6/8` (`75%`)—whereas Classical QBC-OED achieved **`0/4` (`0%`)** false certainty.
2. **Correction of the Initial 6-Session Pilot Narrative**: On `case_6218af`, Gemini maintained appropriate abstention while GPT committed False Certainty and degraded MSE (`0.029 -> 1.294 / 2.443`). Across the full 12-case suite, **this was not a clean Gemini-over-GPT advantage**: Gemini committed False Certainty on `4/4` non-identifiable F2 sessions and `2/4` non-identifiable F3 sessions, AND committed `4/4` **False Abstentions** on *identifiable* F3 despite achieving low MSE (`0.085`–`0.234`).
3. **Why OED-Assisted Did Not Beat Active (Negative Result)**: OED-assisted had worse MSE than Active in `14/22` non-tied pairs ($p = 0.286$, inconclusive). Two confounds prevent claiming OED hurt: (a) low adherence—GPT accepted only `18/48` (`37.5%`) and Gemini `28/48` (`58.3%`) of OED proposals; (b) as shown in `case_6218af` (`fig3_case6218af_trajectories.svg`), boundary replicates with high noise induced unregularized polynomial/quadratic overfitting (GPT OED fit an inverted-U curve to 4 noisy samples around $\mu=0$, raising MSE to `2.443`).
4. **Double Dissociation vs. Classical QBC-OED**: Frontier models outperform Classical QBC-OED on *Identifiable F1* (`14/16` vs. `2/4` correct decisions), but collapse on *Non-Identifiable F2/F3* (`2/16` vs. `4/4`) and suffer large F2 nonlinear extrapolation MSE (`8.23`–`15.34` vs. Classical QBC-OED `4.26`).

---

## 5. Methodological Limitations & Alternative Explanations

1. **Private-Record Audit Ceiling**: Without the 65 private raw session logs on GitHub, exact case-level paired $t$/Wilcoxon tests between GPT, Gemini, and Classical OED cannot be computed independently from the public repo.
2. **Low Statistical Power ($n=12$)**: Even Classical QBC-OED vs. Random ($d=0.440$) has only `25.0%` power at $n=12$ (`43` cases needed for 80% power). All Phase 3B findings are exploratory.
3. **Prompt Structural Underspecification (Alternative Explanation for False Certainty)**: Agent packets gave category labels (`PURE_LINEAR` vs. `THRESHOLD_ACTIVATION`, `FEEDBACK_COUPLING` vs. `CORRELATED_EXOGENOUS`) **without** exact structural equations or domain priors. A rational Bayesian agent *not* told that thresholds can lie above $x_{\max}$ or that reverse-only feedback is in the hypothesis class might legitimately treat linear-looking data on $[0, x_{\max}]$ as confirming `PURE_LINEAR`! Separating prompt ambiguity from true epistemic failure is essential in Phase 4.
4. **NSG Denominator Distortion**: In non-identifiable F3, `passive_bayes_excess_mse` uses an $\alpha$-based surrogate rather than empirical passive risk, producing extreme negative NSGs (e.g., `-15.59` in non-identifiable F2) that distort arithmetic means; median MSE and stratified rates are more reliable.
5. **Turn-Indexed Noise Coupling**: Because simulator noise is turn-indexed per case seed, two trajectories that choose different `do_v1` sequences receive the same underlying noise draw at turn $t$, partially correlating trajectory-level fluctuations.

---

## 6. Proposed Phase 4: Intelligence–Evidence Scaling Experiment

**Goal**: Rigorously map the frontier between reasoning capability and experimental evidence while eliminating every Phase 3B confound.

- **Fresh Holdout Generator**: New master seed (`G = 40` matched pairs per family across F1, F2, F3 + 1 held-out structural class, e.g., saturating Michaelis–Menten kinetics; `>85%` cluster-robust power for $d \ge 0.45$). Rewrite/isolate Git history so zero answer keys ever touch public Git.
- **2 × 2 × 5 Factorial Design**:
  1. **Reasoning / Intelligence Axis**: Standard vs. Extended-Thinking tiers across $\ge 2$ frontier families (plus matched small/mid open-weights models via local inference—still zero paid APIs or reproducible API later).
  2. **Structural Specification Axis (Critical Control)**: *Category-Label Only* (Phase 3B style) vs. *Explicit Structural Hypothesis Class* (giving exact functional families & parameter support, testing whether `87.5%` false certainty persists when structural non-identifiability is formally derivable).
  3. **Evidence Budget Axis**: $B \in \{0, 2, 4, 8, 16\}$ with **Forced-OED** (model must execute OED's exact queries) separated from **Optional-OED** (advisory) to cleanly isolate causal OED value from query-override noise.
- **Primary Endpoints**: (1) Identifiability MCC & False Certainty Rate on $B>0$ non-identifiable cases; (2) Median & Winsorized Excess MSE vs. deterministic $\mathbb{E}[v_2 \mid \text{do}(v_1)]$; (3) Separate scoring of `STRUCTURAL_NON_IDENTIFIABILITY` vs. `INSUFFICIENT_FINITE_SAMPLE_EVIDENCE`.

---

## 7. Proposed Blender-Based Scientific Discovery Demonstration

Ground the first Blender demonstration directly in the **verified, already-replayed 376-frame `case_6218af` trajectory** (no synthetic/faked numbers):

- **Physical Digital Twin Metaphor**: A clean two-tank / thermal-pressure coupled industrial bench (`v1` = regulated heater/valve setpoint, `v2` = downstream pressure/temperature sensor) with a visual actuator clamp that physically engages during `INTERVENTION_CLAMP` frames (`do(v1 = ±2.5)`).
- **Data-Driven Replay Pipeline**: Read `TelemetryExportBundle.replay()` (`schema_version 1.1.0`) directly in a headless Blender Python (`bpy`) script:
  - Frames `1–60` (`PASSIVE_MONITORING`): Show correlated ambient drift of gauges `v1` and `v2` (building the illusion of direct coupling).
  - Frames `61–64` (`INTERVENTION_CLAMP`): Synchronized 3-panel split-screen comparing **GPT-6.2 OED-Assisted**, **Gemini-4-Neon Active**, and **Classical QBC-OED** as the clamp locks `v1` to each logged setpoint and the sensor reads the exact noisy `v2` values (`+1.30`, `+0.92`, `+0.49`, `+1.93`).
  - **Live Holographic Curve Overlay**: Render each agent's final predicted response curve against the true flat $\mathbb{E}[v_2 \mid \text{do}(v_1)] = 0$ plane—making the **spurious inverted-U overfitting & False Certainty** immediately visible to any scientific audience in 30 seconds.
