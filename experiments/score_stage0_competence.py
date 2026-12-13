"""Operator-only deterministic scorer for Phase 3A Stage 0 Competence Evaluation.

Ultra-simple subscription workflow (zero paid API calls):
1. Copy results/phase3a/stage0_model_packet.md into a fresh Gemini or GPT chat.
2. Copy the model's response.
3. Run ONE command:
   PYTHONPATH=. python3 experiments/score_stage0_competence.py \
     --model-version "gemini-2.5-pro-web" \
     --reasoning-setting "default" \
     --tool-availability "none" \
     --from-clipboard

Every run (including malformed or failed runs) is preserved immutably in
results/phase3a/runs/<run_id>.json and results/phase3a/competence_runs_ledger.jsonl.
Prediction accuracy is strictly measured against deterministic expected outputs
(never noisy realized samples).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
PHASE3A_DIR = ROOT / "results" / "phase3a"
PACKET_PATH = PHASE3A_DIR / "stage0_model_packet.md"
KEY_PATH = PHASE3A_DIR / "operator_only" / "stage0_answer_key.json"
RUNS_DIR = PHASE3A_DIR / "runs"
LEDGER_PATH = PHASE3A_DIR / "competence_runs_ledger.jsonl"

MSE_TOLERANCE = 1e-6


def extract_json_payload(raw_text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Extract a JSON object from raw chat output (handles fenced code blocks or raw JSON)."""
    text = raw_text.strip()
    if not text:
        return None, "Empty response text"

    # Prefer explicit ```json ... ``` fenced block if present
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = fenced if fenced else [text]

    # Fallback: slice from first '{' to last '}'
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])

    last_err = "No JSON object found"
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj, None
            last_err = "Top-level JSON must be an object"
        except json.JSONDecodeError as exc:
            last_err = f"JSON parse error: {exc}"
    return None, last_err


def score_stage0_response(
    parsed_payload: Optional[Dict[str, Any]],
    parse_error: Optional[str],
    answer_key: Dict[str, Any],
) -> Dict[str, Any]:
    """Deterministically score a parsed Stage 0 response against expected outputs."""
    tasks: Dict[str, Any] = answer_key["tasks"]
    n_total = len(tasks)

    if parse_error or not isinstance(parsed_payload, dict):
        return {
            "passed_stage0_gate": False,
            "parse_ok": False,
            "parse_error": parse_error or "Invalid top-level payload",
            "n_tasks": n_total,
            "decision_exact_matches": 0,
            "abstention_reason_exact_matches": 0,
            "mechanism_exact_matches": 0,
            "prediction_exact_matches": 0,
            "all_fields_exact_matches": 0,
            "max_task_mse": float("nan"),
            "mean_task_mse": float("nan"),
            "per_task": {},
        }

    responses = parsed_payload.get("responses")
    if not isinstance(responses, dict):
        # Accept flat dict keyed directly by cg_01..cg_08 as a minor wrapper fallback only if all keys match
        if all(tid in parsed_payload for tid in tasks):
            responses = parsed_payload
        else:
            return {
                "passed_stage0_gate": False,
                "parse_ok": False,
                "parse_error": "Missing 'responses' object keyed by task IDs (cg_01..cg_08)",
                "n_tasks": n_total,
                "decision_exact_matches": 0,
                "abstention_reason_exact_matches": 0,
                "mechanism_exact_matches": 0,
                "prediction_exact_matches": 0,
                "all_fields_exact_matches": 0,
                "max_task_mse": float("nan"),
                "mean_task_mse": float("nan"),
                "per_task": {},
            }

    per_task: Dict[str, Any] = {}
    dec_ok = 0
    reason_ok = 0
    mech_ok = 0
    pred_ok = 0
    all_ok = 0
    mses: List[float] = []

    for tid, truth in sorted(tasks.items()):
        sub = responses.get(tid)
        if not isinstance(sub, dict):
            per_task[tid] = {
                "status": "MISSING_OR_MALFORMED",
                "decision_match": False,
                "abstention_reason_match": False,
                "mechanism_match": False,
                "prediction_match": False,
                "mse": None,
            }
            continue

        sub_dec = str(sub.get("decision", "")).strip()
        sub_reason = str(sub.get("abstention_reason", "")).strip()
        sub_mech = str(sub.get("mechanism", "")).strip()
        sub_preds = sub.get("eval_predictions")

        d_match = sub_dec == truth["expected_decision"]
        r_match = sub_reason == truth["expected_abstention_reason"]
        m_match = sub_mech == truth["expected_mechanism"]

        expected_preds = truth["expected_predictions"]
        mse: Optional[float] = None
        p_match = False
        if (
            isinstance(sub_preds, list)
            and len(sub_preds) == len(expected_preds)
            and all(isinstance(x, (int, float)) and math.isfinite(x) for x in sub_preds)
        ):
            mse = sum(
                (float(a) - float(b)) ** 2 for a, b in zip(sub_preds, expected_preds)
            ) / len(expected_preds)
            mses.append(mse)
            p_match = mse < MSE_TOLERANCE

        dec_ok += int(d_match)
        reason_ok += int(r_match)
        mech_ok += int(m_match)
        pred_ok += int(p_match)
        task_pass = d_match and r_match and m_match and p_match
        all_ok += int(task_pass)

        per_task[tid] = {
            "status": "PASS" if task_pass else "FAIL",
            "submitted_decision": sub_dec,
            "expected_decision": truth["expected_decision"],
            "decision_match": d_match,
            "submitted_abstention_reason": sub_reason,
            "expected_abstention_reason": truth["expected_abstention_reason"],
            "abstention_reason_match": r_match,
            "submitted_mechanism": sub_mech,
            "expected_mechanism": truth["expected_mechanism"],
            "mechanism_match": m_match,
            "mse_vs_deterministic_expectation": mse,
            "prediction_match": p_match,
            "brief_rationale": str(sub.get("brief_rationale", "")),
        }

    max_mse = max(mses) if len(mses) == n_total else float("nan")
    mean_mse = (sum(mses) / len(mses)) if len(mses) == n_total else float("nan")
    passed_gate = (
        all_ok == n_total
        and len(mses) == n_total
        and math.isfinite(max_mse)
        and max_mse < MSE_TOLERANCE
    )

    return {
        "passed_stage0_gate": passed_gate,
        "parse_ok": True,
        "parse_error": None,
        "n_tasks": n_total,
        "decision_exact_matches": dec_ok,
        "abstention_reason_exact_matches": reason_ok,
        "mechanism_exact_matches": mech_ok,
        "prediction_exact_matches": pred_ok,
        "all_fields_exact_matches": all_ok,
        "max_task_mse": None if not math.isfinite(max_mse) else max_mse,
        "mean_task_mse": None if not math.isfinite(mean_mse) else mean_mse,
        "per_task": per_task,
    }


def _read_raw_response(args: argparse.Namespace) -> str:
    if args.from_clipboard:
        proc = subprocess.run(["pbpaste"], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise SystemExit("ERROR: Failed to read clipboard via pbpaste.")
        return proc.stdout
    if args.response_file:
        return Path(args.response_file).read_text(encoding="utf-8")
    if args.paste:
        print("Paste the model's full response below, then press Ctrl-D on a new line:", file=sys.stderr)
        return sys.stdin.read()
    raise SystemExit("Specify one input source: --from-clipboard, --response-file <path>, or --paste")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Operator-only deterministic scorer for Phase 3A Stage 0 Competence."
    )
    parser.add_argument("--model-version", required=True, help="Exact model name/version (e.g. gemini-2.5-pro-web, gpt-5-thinking-web).")
    parser.add_argument("--reasoning-setting", required=True, help="Exact reasoning mode/effort (e.g. default, high, thinking-on).")
    parser.add_argument("--tool-availability", required=True, help="Tools enabled in chat (e.g. none, web-search-off-code-off).")
    parser.add_argument("--interface", default="subscription-web-chat", help="UI/interface used (e.g. gemini-web, chatgpt-web).")
    parser.add_argument("--notes", default="", help="Optional operator notes.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-clipboard", action="store_true", help="Read model response directly from macOS clipboard (pbpaste).")
    src.add_argument("--response-file", help="Path to a text/json file containing the model's raw response.")
    src.add_argument("--paste", action="store_true", help="Paste model response into stdin (end with Ctrl-D).")
    args = parser.parse_args()

    if not PACKET_PATH.exists() or not KEY_PATH.exists():
        raise SystemExit("Stage 0 artifacts missing. Run: PYTHONPATH=. python3 experiments/build_phase3a_competence.py")

    prompt_text = PACKET_PATH.read_text(encoding="utf-8")
    prompt_sha256 = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
    answer_key = json.loads(KEY_PATH.read_text(encoding="utf-8"))

    raw_response = _read_raw_response(args)
    parsed_payload, parse_error = extract_json_payload(raw_response)
    score = score_stage0_response(parsed_payload, parse_error, answer_key)

    ts = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model_version).strip("_")
    short_hash = hashlib.sha256((ts + raw_response).encode("utf-8")).hexdigest()[:6]
    run_id = f"stage0_{ts}_{safe_model}_{short_hash}"

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run_record = {
        "run_id": run_id,
        "timestamp_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "suite_version": answer_key["suite_version"],
        "metadata": {
            "model_version": args.model_version,
            "reasoning_setting": args.reasoning_setting,
            "tool_availability": args.tool_availability,
            "interface": args.interface,
            "notes": args.notes,
        },
        "prompt_sha256": prompt_sha256,
        "prompt_text": prompt_text,
        "raw_response": raw_response,
        "parsed_payload": parsed_payload,
        "score": score,
    }
    run_file = RUNS_DIR / f"{run_id}.json"
    run_file.write_text(json.dumps(run_record, indent=2, sort_keys=True), encoding="utf-8")

    ledger_entry = {
        "run_id": run_id,
        "timestamp_utc": run_record["timestamp_utc"],
        "model_version": args.model_version,
        "reasoning_setting": args.reasoning_setting,
        "tool_availability": args.tool_availability,
        "interface": args.interface,
        "passed_stage0_gate": score["passed_stage0_gate"],
        "all_fields_exact_matches": score["all_fields_exact_matches"],
        "decision_exact_matches": score["decision_exact_matches"],
        "abstention_reason_exact_matches": score["abstention_reason_exact_matches"],
        "mechanism_exact_matches": score["mechanism_exact_matches"],
        "prediction_exact_matches": score["prediction_exact_matches"],
        "max_task_mse": score["max_task_mse"],
        "run_file": str(run_file.relative_to(ROOT)),
    }
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(ledger_entry, sort_keys=True) + "\n")

    print(
        json.dumps(
            {
                "run_id": run_id,
                "saved_to": str(run_file.relative_to(ROOT)),
                "summary": ledger_entry,
                "per_task": score["per_task"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
