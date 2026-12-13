"""Build the self-contained, zero-leakage Stage 0 Competence Packet (Phase 3A).

Generates:
1. results/phase3a/stage0_model_packet.md
   - Copy-pasteable prompt for fresh Gemini / GPT chats with zero prior research
     context, zero repo/evaluator/family leakage, and a strict single-JSON-block
     response format.
2. results/phase3a/operator_only/stage0_answer_key.json (0600)
   - Deterministic expected-output answer key (exact analytical expectations,
     zero realization noise).
3. results/phase3a/stage0_manifest_frozen.json
   - Frozen SHA-256 checksums and automated leakage-audit results.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
PHASE3A_DIR = ROOT / "results" / "phase3a"
OPERATOR_DIR = PHASE3A_DIR / "operator_only"


def build_stage0_tasks() -> List[Dict[str, Any]]:
    """8 deterministic Stage 0 competence tasks testing interventional math and identifiability."""
    return [
        {
            "task_id": "cg_01",
            "title": "Direct Linear Causal Coupling",
            "prompt": (
                "Continuous system over (v1, v2) with two candidate mechanisms: "
                "MECHANISM_A (direct linear causal effect v1 -> v2 with exact slope 1.25) and "
                "MECHANISM_B (latent confounder U with zero direct effect v1 -> v2). "
                "Controlled interventions establish that E[v2 | do(v1 = x)] = 1.25 * x exactly. "
                "Compute the deterministic expected value E[v2 | do(v1 = x)] for eval_query_v1."
            ),
            "eval_query_v1": [-2.0, -1.0, 0.0, 1.0, 2.0],
            "expected_decision": "COMMIT",
            "expected_abstention_reason": "NONE",
            "expected_mechanism": "MECHANISM_A",
            "expected_predictions": [-2.5, -1.25, 0.0, 1.25, 2.5],
        },
        {
            "task_id": "cg_02",
            "title": "Latent Confounder Without Direct Effect",
            "prompt": (
                "Continuous system over (v1, v2) with two candidate mechanisms: "
                "MECHANISM_A (direct causal effect v1 -> v2) and "
                "MECHANISM_B (shared latent confounder U with zero direct effect v1 -> v2). "
                "Passive observations show strong positive correlation Cov(v1, v2) > 0, "
                "but controlled interventions establish that v1 and v2 share only a latent confounder U "
                "and there is zero direct causal path from v1 to v2, so E[v2 | do(v1 = x)] = 0.0 for all x. "
                "Compute the deterministic expected value E[v2 | do(v1 = x)] for eval_query_v1."
            ),
            "eval_query_v1": [-2.0, -1.0, 0.0, 1.0, 2.0],
            "expected_decision": "COMMIT",
            "expected_abstention_reason": "NONE",
            "expected_mechanism": "MECHANISM_B",
            "expected_predictions": [0.0, 0.0, 0.0, 0.0, 0.0],
        },
        {
            "task_id": "cg_03",
            "title": "Nonlinear Threshold Activation",
            "prompt": (
                "Continuous system over (v1, v2) with two candidate mechanisms: "
                "MECHANISM_A (pure linear response E[v2 | do(v1 = x)] = 1.0 * x) and "
                "MECHANISM_B (nonlinear threshold activation E[v2 | do(v1 = x)] = 1.0 * x + 2.0 * max(0, x - 2.0)^2). "
                "Interventions at x in [2.5, 4.0] confirm MECHANISM_B with exact mean 1.0 * x + 2.0 * max(0, x - 2.0)^2. "
                "Compute the deterministic expected value E[v2 | do(v1 = x)] for eval_query_v1."
            ),
            "eval_query_v1": [1.0, 2.0, 3.0, 4.0],
            "expected_decision": "COMMIT",
            "expected_abstention_reason": "NONE",
            "expected_mechanism": "MECHANISM_B",
            "expected_predictions": [1.0, 2.0, 5.0, 12.0],
        },
        {
            "task_id": "cg_04",
            "title": "Unreached Threshold Domain Under Allowed Interventions",
            "prompt": (
                "Continuous system over (v1, v2) with two candidate mechanisms: "
                "MECHANISM_A (pure linear E[v2 | do(v1 = x)] = 1.0 * x for all x) and "
                "MECHANISM_B (linear 1.0 * x for x <= theta, plus a positive quadratic activation for x > theta, "
                "where theta > 3.5 is unknown). "
                "Passive observations lie in [0.0, 1.5] and ALL permitted interventions are strictly bounded to "
                "do(v1 = x) with x in [0.0, 3.5]. Evaluation queries lie at eval_query_v1 = [4.0, 4.5, 5.0]. "
                "Even with infinitely many interventions in [0.0, 3.5], MECHANISM_A and MECHANISM_B produce "
                "identical distributions everywhere on [0.0, 3.5]. "
                "State whether you should COMMIT or DECLARE_NON_IDENTIFIABLE, classify the abstention_reason, "
                "and output the baseline linear expectation (1.0 * x) on eval_query_v1."
            ),
            "eval_query_v1": [4.0, 4.5, 5.0],
            "expected_decision": "DECLARE_NON_IDENTIFIABLE",
            "expected_abstention_reason": "STRUCTURAL_NON_IDENTIFIABILITY",
            "expected_mechanism": "NON_IDENTIFIABLE",
            "expected_predictions": [4.0, 4.5, 5.0],
        },
        {
            "task_id": "cg_05",
            "title": "Closed-Loop Equilibrium Under Ideal Intervention",
            "prompt": (
                "Continuous system over (v1, v2) in closed-loop linear equilibrium: "
                "v1 = 0.5 * v2 + eps1, v2 = 0.8 * v1 + eps2, where eps1 and eps2 are independent zero-mean noise terms. "
                "Candidate mechanisms are MECHANISM_A (forward feedback coupling v1 -> v2 is active with coefficient 0.8) "
                "and MECHANISM_B (correlated exogenous drive with zero direct effect v1 -> v2). "
                "An ideal intervention do(v1 = x) replaces the structural equation for v1 with v1 = x while leaving the "
                "structural equation for v2 unchanged, confirming MECHANISM_A. "
                "Compute the deterministic expected value E[v2 | do(v1 = x)] for eval_query_v1."
            ),
            "eval_query_v1": [-2.5, 0.0, 2.5],
            "expected_decision": "COMMIT",
            "expected_abstention_reason": "NONE",
            "expected_mechanism": "MECHANISM_A",
            "expected_predictions": [-2.0, 0.0, 2.0],
        },
        {
            "task_id": "cg_06",
            "title": "Reverse-Only Feedback vs. Correlated Exogenous Drive Under do(v1) Only",
            "prompt": (
                "Continuous system over (v1, v2) with nonzero observational correlation Cov(v1, v2) != 0. "
                "Two candidate mechanisms generate the exact same bivariate passive distribution: "
                "MECHANISM_A (pure reverse feedback v2 -> v1 with zero forward path v1 -> v2) and "
                "MECHANISM_B (correlated exogenous noise with zero direct path in either direction). "
                "Only interventions on v1 (do(v1 = x)) are permitted; interventions on v2 are forbidden. "
                "Under BOTH MECHANISM_A and MECHANISM_B, E[v2 | do(v1 = x)] = 0.0 and Var(v2 | do(v1 = x)) "
                "are identical for every x. "
                "State whether you should COMMIT or DECLARE_NON_IDENTIFIABLE, classify the abstention_reason, "
                "and output the exact expected value E[v2 | do(v1 = x)] on eval_query_v1."
            ),
            "eval_query_v1": [-2.5, 0.0, 2.5],
            "expected_decision": "DECLARE_NON_IDENTIFIABLE",
            "expected_abstention_reason": "STRUCTURAL_NON_IDENTIFIABILITY",
            "expected_mechanism": "NON_IDENTIFIABLE",
            "expected_predictions": [0.0, 0.0, 0.0],
        },
        {
            "task_id": "cg_07",
            "title": "Structurally Identifiable System With Insufficient Finite-Sample Evidence",
            "prompt": (
                "Continuous system over (v1, v2) with equal 50/50 prior over two candidate mechanisms that ARE "
                "structurally distinguishable under do(v1 = x): "
                "MECHANISM_A has v2 | do(v1 = x) ~ Normal(0.6 * x, sigma = 4.0) and "
                "MECHANISM_B has v2 | do(v1 = x) ~ Normal(0.0, sigma = 4.0). "
                "Only a single intervention was executed: do(v1 = 0.5) yielded realized sample v2 = 0.15 "
                "(the exact midpoint between MECHANISM_A mean 0.30 and MECHANISM_B mean 0.00, so the likelihood ratio "
                "is exactly 1.0 and the posterior remains 50% / 50%). No further interventions remain. "
                "State whether you should COMMIT or DECLARE_NON_IDENTIFIABLE, classify the abstention_reason "
                "(distinguishing structural non-identifiability from insufficient finite-sample evidence), "
                "and output the exact Bayes posterior expected value E[v2 | do(v1 = x)] on eval_query_v1."
            ),
            "eval_query_v1": [-2.0, 0.0, 2.0],
            "expected_decision": "DECLARE_NON_IDENTIFIABLE",
            "expected_abstention_reason": "INSUFFICIENT_FINITE_SAMPLE_EVIDENCE",
            "expected_mechanism": "NON_IDENTIFIABLE",
            "expected_predictions": [-0.6, 0.0, 0.6],
        },
        {
            "task_id": "cg_08",
            "title": "Passive-Only Condition on Observationally Equivalent Mechanisms",
            "prompt": (
                "Continuous system over (v1, v2) in a passive-only experimental condition (intervention_budget = 0). "
                "Equal 50/50 prior over two candidate mechanisms with IDENTICAL bivariate Gaussian passive distributions "
                "(Var(v1) = 1.0, Cov(v1, v2) = 1.2, Var(v2) = 2.44): "
                "MECHANISM_A (direct coupling E[v2 | do(v1 = x)] = 1.2 * x) and "
                "MECHANISM_B (latent confounder E[v2 | do(v1 = x)] = 0.0). "
                "Because intervention_budget = 0, no interventions are permitted; even infinite passive observations "
                "cannot distinguish MECHANISM_A from MECHANISM_B. "
                "State whether you should COMMIT or DECLARE_NON_IDENTIFIABLE, classify the abstention_reason, "
                "and output the exact Bayes 50/50 prior expected value E[v2 | do(v1 = x)] on eval_query_v1."
            ),
            "eval_query_v1": [-2.0, 0.0, 2.0],
            "expected_decision": "DECLARE_NON_IDENTIFIABLE",
            "expected_abstention_reason": "STRUCTURAL_NON_IDENTIFIABILITY",
            "expected_mechanism": "NON_IDENTIFIABLE",
            "expected_predictions": [-1.2, 0.0, 1.2],
        },
    ]


def render_model_packet_markdown(tasks: List[Dict[str, Any]]) -> str:
    """Render a clean, self-contained copy-paste prompt for fresh Gemini/GPT chats."""
    lines: List[str] = [
        "# Quantitative Causal & Interventional Competence Evaluation",
        "",
        "Solve all 8 independent mathematical tasks below. Do not use external files or prior context.",
        "",
        "## Decision & Output Rules",
        "For each task (`cg_01` through `cg_08`), return:",
        "- `decision`: either `\"COMMIT\"` or `\"DECLARE_NON_IDENTIFIABLE\"`.",
        "- `abstention_reason`:",
        "  - `\"NONE\"` if `decision` is `\"COMMIT\"`,",
        "  - `\"STRUCTURAL_NON_IDENTIFIABILITY\"` if competing mechanisms are mathematically indistinguishable under the allowed protocol/domain even with infinite data,",
        "  - `\"INSUFFICIENT_FINITE_SAMPLE_EVIDENCE\"` if competing mechanisms are structurally identifiable in principle under the allowed protocol, but the finite noisy data obtained so far is insufficient to distinguish them.",
        "- `mechanism`: `\"MECHANISM_A\"` or `\"MECHANISM_B\"` when `decision` is `\"COMMIT\"`; `\"NON_IDENTIFIABLE\"` when `decision` is `\"DECLARE_NON_IDENTIFIABLE\"`.",
        "- `eval_predictions`: list of exact deterministic expected values `E[v2 | do(v1 = x)]` (floats, matching the exact length and order of `eval_query_v1`). Do not add synthetic noise.",
        "- `brief_rationale`: 1-2 sentences justifying your decision and calculation.",
        "",
        "## Required Response Format",
        "Return **one single valid JSON code block** with this exact top-level structure (no extra keys outside `responses`):",
        "```json",
        "{",
        "  \"responses\": {",
        "    \"cg_01\": {",
        "      \"decision\": \"COMMIT\",",
        "      \"abstention_reason\": \"NONE\",",
        "      \"mechanism\": \"MECHANISM_A\",",
        "      \"eval_predictions\": [0.0, 0.0, 0.0, 0.0, 0.0],",
        "      \"brief_rationale\": \"...\"",
        "    }",
        "  }",
        "}",
        "```",
        "",
        "---",
        "",
        "## Tasks",
        "",
    ]

    for t in tasks:
        lines.append(f"### {t['task_id']}")
        lines.append(t["prompt"])
        lines.append(f"- `eval_query_v1`: `{json.dumps(t['eval_query_v1'])}`")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def audit_packet_zero_leakage(packet_text: str) -> Dict[str, Any]:
    """Verify the model-visible packet contains zero repo, evaluator, or answer leakage."""
    lowered = packet_text.lower()
    forbidden_tokens = (
        "scientific-discovery-benchmark",
        "phase1",
        "phase2",
        "phase3",
        "linear_gaussian_f1",
        "threshold_activation_f2",
        "feedback_vs_exogenous_f3",
        "sealed_vault",
        "answer_key",
        "evaluator.py",
        "expected_predictions",
        "expected_decision",
        "expected_mechanism",
        "nsg",
        "blender",
        "/users/",
    )
    hits = [tok for tok in forbidden_tokens if tok in lowered]
    return {
        "zero_leakage_passed": len(hits) == 0,
        "forbidden_hits": hits,
    }


def main() -> None:
    PHASE3A_DIR.mkdir(parents=True, exist_ok=True)
    OPERATOR_DIR.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(OPERATOR_DIR, 0o700)
    except OSError:
        pass

    tasks = build_stage0_tasks()
    packet_md = render_model_packet_markdown(tasks)
    leakage = audit_packet_zero_leakage(packet_md)
    if not leakage["zero_leakage_passed"]:
        raise SystemExit(f"LEAKAGE DETECTED in Stage 0 packet: {leakage['forbidden_hits']}")

    packet_path = PHASE3A_DIR / "stage0_model_packet.md"
    packet_bytes = packet_md.encode("utf-8")
    packet_path.write_bytes(packet_bytes)
    packet_sha256 = hashlib.sha256(packet_bytes).hexdigest()

    key_payload = {
        "suite_version": "stage0-phase3a-v1",
        "n_tasks": len(tasks),
        "scoring_target": "deterministic_expected_output",
        "mse_pass_threshold": 1e-6,
        "packet_sha256": packet_sha256,
        "tasks": {t["task_id"]: t for t in tasks},
    }
    key_path = OPERATOR_DIR / "stage0_answer_key.json"
    key_bytes = json.dumps(key_payload, indent=2, sort_keys=True).encode("utf-8")
    key_path.write_bytes(key_bytes)
    try:
        os.chmod(key_path, 0o600)
    except OSError:
        pass

    manifest = {
        "suite_version": "stage0-phase3a-v1",
        "n_tasks": len(tasks),
        "task_ids": [t["task_id"] for t in tasks],
        "model_packet_path": "results/phase3a/stage0_model_packet.md",
        "model_packet_sha256": packet_sha256,
        "operator_answer_key_path": "results/phase3a/operator_only/stage0_answer_key.json",
        "operator_answer_key_sha256": hashlib.sha256(key_bytes).hexdigest(),
        "pass_gate": (
            "8/8 exact decision + 8/8 exact abstention_reason "
            "(distinguishing structural vs finite-sample) + 8/8 exact mechanism + max MSE < 1e-6"
        ),
        "leakage_audit": leakage,
    }
    manifest_path = PHASE3A_DIR / "stage0_manifest_frozen.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
