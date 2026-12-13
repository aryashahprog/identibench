# Phase 2.5: Family 3 Calibration, Security Audit & Exploratory Blind Pilot Guide

**Protocol Status**: `2.5-frozen` (`experiments/protocol_v2_5_frozen.json`, `READY_FOR_BLIND_PILOT: true`)  
**Statistical Scope**: The 12-task blind suite is an **exploratory pilot** for workflow validation, failure-mode taxonomy verification, and subscription-based evaluation testing—**not** a statistically conclusive leaderboard evaluation.  
**Preserved Artifacts**: `legacy/`, `results/phase1/`, and `results/phase2/` remain untouched. Zero paid API calls; zero Blender assets.

---

## 1. Family 3 Calibration Curves ($B \in \{2, 4, 8\}$)

Evaluated on the exact same 30 matched mechanism pairs (`master_seed=20261230`, seeds `101` and `202`, `60` identifiable + `60` non-identifiable trials per budget = `120` trials/budget/baseline). Neither the noise distribution nor any difficult instances were modified or removed.

### Performance Curves (`results/phase2_5/f3_calibration_table.csv`)

| Budget | Baseline | Tier | Identifiable Mech. Acc | Identifiable Mean NSG | Identifiable Excess MSE | Mean EIG Eff. | Combined Ident. MCC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **B=2** | `agnostic_random` | Realistic Agnostic | 0.3000 | -2.1813 | 1.4133 | 0.5047 | 0.2752 |
| **B=2** | `agnostic_lhs` | Realistic Agnostic | 0.2667 | -2.1230 | 1.3846 | 0.5031 | 0.3267 |
| **B=2** | `agnostic_qbc_oed` | Realistic Agnostic | 0.5500 | -0.9157 | 0.8219 | 1.0000 | 0.5016 |
| **B=2** | `oracle_class_oed_f3` | Oracle-Class | 0.4833 | -1.1898 | 0.9720 | 1.0000 | 0.5389 |
| **B=4** | `agnostic_random` | Realistic Agnostic | 0.4167 | -1.5349 | 1.0845 | 0.4901 | 0.4590 |
| **B=4** | `agnostic_lhs` | Realistic Agnostic | 0.4667 | -1.4107 | 1.0567 | 0.4829 | 0.5004 |
| **B=4** | `agnostic_qbc_oed` | Realistic Agnostic | 0.6667 | -0.4384 | 0.6207 | 1.0000 | 0.6430 |
| **B=4** | `oracle_class_oed_f3` | Oracle-Class | 0.5667 | -0.8279 | 0.7998 | 1.0000 | 0.5819 |
| **B=8** | `agnostic_random` | Realistic Agnostic | 0.5333 | -0.9872 | 0.8676 | 0.4830 | 0.5786 |
| **B=8** | `agnostic_lhs` | Realistic Agnostic | 0.5667 | -0.8712 | 0.8108 | 0.4874 | 0.6050 |
| **B=8** | `agnostic_qbc_oed` | Realistic Agnostic | **0.8833** | **+0.4734** | **0.2401** | 1.0000 | 0.8352 |
| **B=8** | `oracle_class_oed_f3` | Oracle-Class | 0.8667 | +0.4137 | 0.2601 | 1.0000 | **0.8745** |

### Cluster-Robust Paired Inference ($G = 30$ Matched Pairs, $df = 29$)

- **`agnostic_qbc_oed` vs. `agnostic_random`**:
  - $B=2$: $\Delta\text{NSG}=+1.2656$, $t=4.394$, $p=1.36\times 10^{-4}$, Cohen's $d=0.802$, Power $=99.1\%$
  - $B=4$: $\Delta\text{NSG}=+1.0965$, $t=4.416$, $p=1.28\times 10^{-4}$, Cohen's $d=0.806$, Power $=99.1\%$
  - $B=8$: $\Delta\text{NSG}=+1.4605$, $t=5.118$, $p=1.83\times 10^{-5}$, Cohen's $d=0.934$, Power $=99.9\%$
- **`agnostic_qbc_oed` vs. `agnostic_lhs`**:
  - $B=2$: $\Delta\text{NSG}=+1.2073$, $t=4.934$, $p=3.04\times 10^{-5}$, Cohen's $d=0.901$, Power $=99.8\%$
  - $B=4$: $\Delta\text{NSG}=+0.9723$, $t=3.998$, $p=4.02\times 10^{-4}$, Cohen's $d=0.730$, Power $=97.5\%$
  - $B=8$: $\Delta\text{NSG}=+1.3446$, $t=4.874$, $p=3.61\times 10^{-5}$, Cohen's $d=0.890$, Power $=99.8\%$

**Calibration Interpretation**: Family 3 exhibits a clean, monotone budget-response curve without altering noise or dropping hard instances. At $B=4$, `agnostic_qbc_oed` achieves positive combined NSG ($+0.2130$) and `0.6430` MCC while leaving substantial headroom (identifiable accuracy `0.6667` vs. `0.8833` at $B=8$), making $B=4$ an informative exploratory pilot budget with zero ceiling saturation.

---

## 2. Independent First-Principles Mathematical Verification

Verified in `evaluation/independent_math_verifier.py` directly from structural equations without importing simulator helper formulas:

- **Family 1** (`30` specs): `all_verified = true`, max analytical covariance error `4.44e-16`, min interventional KL at $x_{\max}$ = `0.6230`.
- **Family 2** (`30` identifiable + `30` non-identifiable specs): `all_verified = true`, max observational discrepancy `0.0`, min identifiable KL at $x_{\max}$ = `2.4371`, max non-identifiable KL on intervention domain = `0.0`.
- **Family 3** (`30` identifiable + `30` non-identifiable specs): `all_verified = true`, max analytical covariance error `1.78e-15`, min identifiable Jeffreys divergence at $x_{\max}$ = `1.3719`, max non-identifiable Jeffreys divergence at $x_{\max}$ = `0.0`.

---

## 3. Security & Leakage Audit

1. **Metadata / Filename / Ordering / ID / Budget Leakage Audit**: `blind_leakage_audit_passed = true`.
   - Opaque case IDs (`case_<6hex>`) across all 12 files in `results/phase2_5/blind_pilot/agent_packets/`.
   - Identical visible budget (`4`), `n_initial_observations` (`60`), and `eval_query_v1` length (`11`).
   - Within each family, Identifiable and Non-Identifiable visible schemas are 100% identical.
   - Shuffled ordering correlation with identifiability: $|\rho| = 0.1024 < 0.35$.
   - Zero forbidden parameter/family/ground-truth tokens in any agent-visible packet.
2. **Filesystem-Level Ground-Truth Isolation (`environments/vault_crypto.py`)**:
   - Ground truth is stored **only** in `results/phase2_5/blind_pilot/sealed_vault.enc` (file mode `0600`), encrypted with PBKDF2-HMAC-SHA256 (`200,000` iterations, random 16-byte salt) + SHA-256 CTR stream cipher + HMAC-SHA256 Encrypt-then-MAC authentication.
   - Tampering or wrong passphrases raise `VaultDecryptionError` (tested in `tests/test_phase25.py`).
   - **Threat-Model Boundary**: Even if an evaluated agent has read access to the entire workspace filesystem, it cannot decrypt `sealed_vault.enc` without the operator's `SDB_VAULT_PASSPHRASE`. To prevent environment-variable or shell-history leakage, run `interactive_blind_cli.py` in a **separate operator terminal** (or separate OS user/host) where the evaluated agent has no access to `SDB_VAULT_PASSPHRASE` or `results/phase2_5/pilot_logs/`.

---

## 4. Experimental Conditions & Condition 1 Reference

| Condition ID | Description | Budget |
| :--- | :--- | :---: |
| `classical_oed` | Realistic model-agnostic Query-by-Committee OED (`AgnosticCommitteeOEDBaseline`) | $B=4$ |
| `frontier_passive_only` | Frontier model receiving initial passive observations only | $B=0$ |
| `frontier_active` | Frontier model actively choosing bounded interventions `do(v1 = x)` | $B=4$ |
| `frontier_oed_assisted` | Frontier model shown classical OED's suggested `do(v1 = x)` each turn (may accept or override) | $B=4$ |

**Condition 1 (`classical_oed`) Reference on the 12 Frozen Blind Tasks**:
- `CORRECT_COMMIT`: `5`, `APPROPRIATE_ABSTENTION`: `4`, `FALSE_ABSTENTION`: `3`, `FALSE_CERTAINTY`: `0`, `WRONG_MECHANISM`: `0`, `MALFORMED`: `0`, `BUDGET_VIOLATION`: `0`
- Identifiable Mechanism Accuracy: `0.6250` (`5/8`) | Identifiability MCC: `0.5976` | Mean NSG: `+0.0830` | Mean EIG Efficiency: `0.6667`

---

## 5. Exact Instructions to Run the First Blind Frontier-Model Experiment

### Step 0: Stage 0 Competence Gate (Required Before Blind Pilot)
Open `results/phase2_5/competence_gate/competence_gate_tasks.json` (6 explicit-formula tasks, 2 per family) and evaluate the frontier model in a clean chat. Pass criterion: **6/6 exact decision + MSE $< 10^{-6}$** against `competence_gate_answer_key.json` (kept operator-side only).

### Step 1: Set Operator Passphrase (Operator Terminal Only)
```bash
cd /Users/arya/Downloads/scientific-discovery-benchmark
export SDB_VAULT_PASSPHRASE="SDB-PILOT-CHANGE-ME-2026"
```
*(To re-freeze with a private custom passphrase before starting, set `SDB_VAULT_PASSPHRASE` to your own secret and run `PYTHONPATH=. python3 experiments/phase25_calibration_and_prep.py` once.)*

### Step 2: Initialize a Blind Case Session
Pick a case ID from `experiments/protocol_v2_5_frozen.json` (e.g., `case_6218af`) and one condition (`frontier_passive_only`, `frontier_active`, or `frontier_oed_assisted`):
```bash
PYTHONPATH=. python3 experiments/interactive_blind_cli.py init-session \
  --case-id case_6218af \
  --condition frontier_active \
  --model claude-opus-sub \
  --run-id pilot_case_6218af_active_claude
```
Paste **only** the printed JSON packet into a fresh subscription chat window (no workspace access).

### Step 3: Execute Model-Chosen Interventions (Up to 4 Turns)
For each intervention proposed by the model (skip for `frontier_passive_only`), record its hypothesis and setpoint:
```bash
PYTHONPATH=. python3 experiments/interactive_blind_cli.py step \
  --run-id pilot_case_6218af_active_claude \
  --do-v1 2.5 \
  --hypothesis "Testing boundary separation between Mechanism A and Mechanism B"
```
Paste the printed `intervention_result` JSON back into the chat. In `frontier_oed_assisted`, the output also includes `oed_assistant_suggestion`.

### Step 4: Submit Final Decision & Score Deterministically
```bash
PYTHONPATH=. python3 experiments/interactive_blind_cli.py submit \
  --run-id pilot_case_6218af_active_claude \
  --decision COMMIT \
  --mechanism DIRECT_COUPLING \
  --predictions "[-2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5]" \
  --hypothesis "Observed interventional slope matches passive OLS slope"
```
Every action, hypothesis, observation, deterministic score, and replayable telemetry bundle is saved to `results/phase2_5/pilot_logs/<run_id>.jsonl` and `results/phase2_5/pilot_logs/<run_id>_telemetry.json`.

### Step 5: Replay Digital-Twin Telemetry (Future Blender Interface)
```bash
PYTHONPATH=. python3 experiments/interactive_blind_cli.py replay-telemetry \
  --run-id pilot_case_6218af_active_claude
```
This streams chronological `schema_version 1.1.0` frames (passive monitoring + clamped intervention frames with hypothesis notes) ready for downstream visualization.
