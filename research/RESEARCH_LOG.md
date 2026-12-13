# Research log

## 2026-12-12 — Project reset and direction

- Recovered visible context from Quadrillion's “Tacit knowledge benchmark” workspace.
- Preserved the two legacy research tracks conceptually; original source files still need export.
- Proposed new direction: autonomous scientific discovery in unfamiliar systems.
- Initial preference: numerical Python simulation first; Blender/MuJoCo only if they add experimental value.
- No new experiments have been run.

## 2026-12-12 — Phase 1 Complete (Family 1: Linear-Gaussian Confounder vs. Direct Coupling)

- Implemented pure-Python Phase 1 environment (`environments/linear_gaussian_f1.py`), deterministic evaluator (`evaluation/evaluator.py`, `evaluation/stats.py`), dual-mode protocol (`agents/protocol.py`), and classical baselines (`agents/baselines.py`).
- All 9 automated tests in `tests/test_phase1.py` passed (`0` failures, `0` skipped).
- Ran `experiments/phase1_pilot.py` across 30 matched pairs (60 tasks/regime), budgets $B \in \{1, 2, 4\}$, and 3 seeds (6,480 logged runs in `results/phase1/phase1_runs.jsonl`).
- All 7/7 Go/No-Go calibration gates passed (`ALL_GATES_PASSED = true`); max analytical covariance discrepancy = `4.44e-16`.
- Empirical power analysis at $B=2$ showed OED vs. LHS Cohen's $d = 0.317$ (requiring $n \ge 78$ paired trials for 80% power, updating the earlier $d=0.5$ estimate).
- Flagged Phase 2 requirement: pair passively identifiable ($B=0$) and passively non-identifiable ($B=0$) regimes so abstention cannot be trivially inferred from `budget == 0`.
- Zero paid API calls, zero LLM evaluations, and `legacy/` untouched (read-only).

## 2026-12-12 — Limited Phase 2 Complete (Cluster Audit, OS Isolation, F2 & F3, Blind Subscription Suite)

- Independently audited preserved `results/phase1/phase1_runs.jsonl` using cluster-robust inference ($G=30$ matched pairs, exact Student-$t$ $df=29$, cluster bootstrap): all Phase 1 OED gains remain statistically significant ($B=2$ OED vs. Random $p=7.52\times 10^{-6}$, OED vs. LHS $p=5.83\times 10^{-4}$).
- Eliminated the `budget == 0` abstention shortcut via identical-schema, identical-budget ($B=2$) Identifiable vs. Non-Identifiable pairs in Family 2 and Family 3 (`30/30` identical pairs each).
- Separated realistic model-agnostic baselines (`AgnosticRandom`, `AgnosticLHS`, `AgnosticCommitteeOED`) from privileged `OracleClassOED` references.
- Added OS-process-isolated simulator server (`environments/isolated_server.py`) verified via `gc.get_objects()` and visualization-agnostic digital-twin telemetry export (`environments/digital_twin_interface.py`).
- Preserved diagnostic findings: (a) unregularized `OracleClassOEDF2` underperformed regularized `AgnosticCommitteeOED` at $B=2$ due to 2-point extrapolation variance; (b) Family 3 at $B=2$ remains underpowered (negative NSG due to feedback-inflated $\Sigma_{22}$ causing false abstentions) and should be calibrated at $B=4$ before scaling.
- Prepared 12-task blind subscription-based evaluation suite in `results/phase2/blind_eval/` (`agent_packets/` strictly separated from `sealed_vault/`).
- All 14/14 unit tests and 9/9 Phase 2 calibration gates passed. Zero paid APIs, no Blender assets, `results/phase1/` and `legacy/` untouched.

## 2026-12-12 — Phase 2.5 Complete (F3 Calibration, Encrypted Vault, Independent Math Audit, Frozen Blind Pilot)

- Calibrated Family 3 across $B \in \{2, 4, 8\}$ on the exact same 30 matched pairs (`results/phase2_5/f3_calibration_table.csv`, `f3_calibration_curves.json`) without modifying noise or removing difficult instances: `agnostic_qbc_oed` identifiable accuracy rose monotonically (`0.5500` -> `0.6667` -> `0.8833`), NSG (`-0.9157` -> `-0.4384` -> `+0.4734`), and combined MCC (`0.5016` -> `0.6430` -> `0.8352`), beating Random/LHS with cluster-robust $p < 5\times 10^{-4}$ at all three budgets.
- Independently verified analytical observational equivalence and interventional separation from first principles for all 3 families (`evaluation/independent_math_verifier.py`): F1 max cov error `4.44e-16`, F2 max obs error `0.0`, F3 max cov error `1.78e-15`.
- Upgraded filesystem ground-truth isolation with PBKDF2-HMAC-SHA256 + SHA-256 CTR + HMAC-SHA256 encrypted vault (`environments/vault_crypto.py`, `results/phase2_5/blind_pilot/sealed_vault.enc`, mode `0600`).
- Froze `experiments/protocol_v2_5_frozen.json` (`READY_FOR_BLIND_PILOT: true`) with 6 Stage 0 competence-gate tasks, 12 shuffled opaque-ID (`case_<6hex>`) blind exploratory pilot tasks, Condition 1 Classical OED reference (`5/8` identifiable acc, `0.5976` MCC, `0` false certainties), interactive zero-API CLI (`experiments/interactive_blind_cli.py`), and replayable digital-twin telemetry (`schema_version 1.1.0`).
- All 17/17 automated tests passed (`tests/test_phase1.py`, `tests/test_phase2.py`, `tests/test_phase25.py`). `legacy/`, `results/phase1/`, and `results/phase2/` untouched.

## 2026-12-13 — Phase 3A Ready (Vetted OpenSSL Vault Rotation, Stage 0 Zero-Leakage Packet & Operator Scorer)

- Replaced custom SHA-256-CTR with vetted LibreSSL/OpenSSL `AES-256-CBC + PBKDF2-HMAC-SHA256 (200k iter) + Encrypt-then-MAC HMAC-SHA256` (`environments/vault_crypto.py`). Explicitly rejects the previously disclosed placeholder passphrase and re-encrypted `results/phase2_5/blind_pilot/sealed_vault.enc` + re-froze `experiments/protocol_v2_5_frozen.json` (`2.5.1-frozen-openssl-vault`) via `experiments/rotate_vault_secret.py`.
- Built self-contained, zero-leakage Stage 0 competence packet (`results/phase3a/stage0_model_packet.md`, `8` deterministic tasks `cg_01`–`cg_08`, SHA-256 `2a248e1946e1150b...`) with operator-only answer key (`results/phase3a/operator_only/stage0_answer_key.json`, mode `0600`) and single-command clipboard/stdin/file scorer (`experiments/score_stage0_competence.py`).
- Verified all evaluators (`evaluator.py`, `phase2_evaluator.py`, `score_stage0_competence.py`) measure prediction accuracy strictly against deterministic analytical expected outputs (never noisy realized samples).
- Fixed passive-only (`B=0`) vs. active (`B=4`) / OED-assisted comparability in `experiments/interactive_blind_cli.py` and added explicit `abstention_reason` distinguishing `STRUCTURAL_NON_IDENTIFIABILITY` from `INSUFFICIENT_FINITE_SAMPLE_EVIDENCE`.
- All 22/22 automated tests passed (`tests/test_phase3a.py` added). Zero paid API calls; full blind pilot held pending Stage 0 competence review.



