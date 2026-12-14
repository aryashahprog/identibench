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




## 2026-12-13 — Six-session Phase 3B preflight blocked before model evaluation

Recovered the original GPT-6.2 and Gemini 4 Neon Stage 0 responses from their still-open isolated subscription chats. Identity-checked their displayed JSON against the prior archive, then ran the unchanged score_stage0_competence.py: both passed 8/8 with zero prediction error. No new responses or retries were generated. See results/phase3a/recovered_originals/recovery_provenance.json.

The original frozen protocol SHA-256 remains 72ad1b05497791cd7cd4ef906edca14e03f14763badcef222e1ab1e3e3daa461. All 12 agent packet hashes and the encrypted vault hash match. Original vault owner UID 501 matches the operator account; mode is 0600. Private keyfile ~/.sdb_operator/vault.key is absent and no configured secret resolves. Tests: 23/24 pass; the malformed-response preservation test errors solely at secret resolution.

Computer control denies Terminal, and Downloads is read-only. Archival and scoring occurred in a byte-identical mirror under the thinking factory research workspace, without modifying protocol or source code. Requested scope is six sessions on case_6218af only. Zero Phase 3B model sessions started; baseline comparison and pilot telemetry replay remain pending the original private key. See results/phase3b/operator_preflight_blocked.json.

## 2026-12-13 — Phase 3B case_6218af six-session pilot completed and stopped for review

The original private key was found at [operator-local-path] (owned by operator, mode 0600) and authenticated the unchanged frozen vault. It was used directly without copying, printing, rotating, or exposing it to evaluated models. All 24/24 tests now pass. All 26 Python source/test files, frozen protocol, vault, and packet hashes match the original Downloads repository.

Completed exactly six fresh isolated subscription-chat sessions: GPT-6.2 and Gemini 4 Neon across passive-only, active B=4, and OED-assisted B=4. Passive: both APPROPRIATE_ABSTENTION. GPT active and OED-assisted: FALSE_CERTAINTY. Gemini active and OED-assisted: APPROPRIATE_ABSTENTION. All three existing classical baselines: APPROPRIATE_ABSTENTION, excess MSE 0. Six sessions, 16 interventions, 22 model response turns; no retries, coaching, paid API calls, malformed responses, or budget violations.

Excess MSE: GPT passive 0.02869636, active 1.2939852373, assisted 2.4427593473; Gemini passive 0.225, active 0.07524686, assisted 0.4974472727. This is one structurally non-identifiable case, not a model ranking. Agent-visible mechanism categories are not full mathematical structural definitions, which limits formal-identifiability interpretation.

Independently verified all six telemetry replays (376 frames), chronological ordering, packet observations to serialized precision, and exact intervention outcome/hypothesis parity. See results/phase3b/case_6218af_review.md and case_6218af_comparison.json. Original Stage 0 responses remain preserved and both gates pass 8/8. Original Downloads path was read-only and Terminal UI denied, so all execution/archival/log updates occurred in this unchanged writable mirror. No additional pilot cases were started.

## 2026-12-13 — Scientific six-session report and public release

Published research/PHASE3B_SIX_SESSION_RESULTS.md and sanitized completed-case data under results/phase3b/public/. The scientific report corrects earlier NSG reference wording: non-identifiable Family 3 scores use an alpha-based surrogate denominator, not measured passive-model error or optimal passive Bayes risk. All original scores and trajectories are preserved. No remaining sessions started.

Private operator archives, raw session logs, browser provenance, answer keys and sealed vaults remain outside this public release. Earlier public answer-bearing files and source ZIP are removed from the current GitHub tree; prior Git history may still retain them. Do not treat published fixtures as a fresh hidden holdout.


## 2026-12-13 — Remaining Phase 3B evaluation completed

All 72 scheduled slots are accounted for: 71 scored under verified requested settings and one preserved, excluded Gemini passive model-identity failure during a quota event. It was not rerun or scored under the requested model name. Two experimental Gemini sessions resumed after the subscription window reset and two unsent experimental sessions started afterward; extra usage remained off.

Independent reconstruction verified all 4,452 telemetry frames and 192 interventions, every hypothesis note and every recomputed score. All 26 original Python source files and all frozen protocol/packet/vault hashes remain unchanged. Both original Stage 0 gates retain 8/8 exact matches with zero MSE. No paid APIs, coaching, selective model retries or benchmark changes were introduced.

The [full-suite public summary](PHASE3B_FULL_EVALUATION_SUMMARY.md) reports results separately by family and suite identifiability regime, paired prediction changes, classical comparisons and methodological limits. Complete casewise tables, actual submissions, raw responses, configuration-failure evidence and private provenance remain in the writable operator project and are excluded from GitHub. No general model ranking is claimed.


## 2026-12-13 — Neon independent audit archived

Archived Neon’s supplied independent audit unchanged, together with its aggregate JSON and three SVG figures. Separate publication notes clarify public/private verification scope, pooled statistical assumptions, passive-session denominators and holdout-history limitations. This publication does not start further experiments or change the frozen benchmark. Private operator records remain excluded.
