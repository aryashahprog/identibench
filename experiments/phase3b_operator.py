"""Turnkey operator CLI for Phase 3B Blind Discovery Pilot (IdentiBench).

Zero paid API calls, zero protocol modifications, zero answer leakage.
Supports fresh isolated subscription chats (e.g., GPT-6.2, Gemini 4 Neon) across
all three frontier conditions:
  - frontier_passive_only  (B=0)
  - frontier_active        (B=4)
  - frontier_oed_assisted  (B=4 with model-agnostic QBC-OED suggestions)

Workflow per isolated chat session:
  1. `start`   -> prints (and optionally --copy to clipboard) the self-contained
                  Turn-0 prompt for the frozen case + condition.
  2. `respond` -> reads the model's verbatim reply (--from-clipboard / --paste /
                  --response-file), logs it immutably, executes either INTERVENE
                  (printing the next turn JSON) or SUBMIT (deterministic scoring,
                  telemetry export, and replay verification).
     Malformed / invalid responses are preserved as MALFORMED without retries or
     coaching.
  3. `compare` -> compares completed runs on a frozen case against the existing
                  classical baselines (AgnosticRandom, AgnosticLHS, AgnosticOED).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agents.agnostic_baselines import (
    AgnosticCommitteeOEDBaseline,
    AgnosticLHSBaseline,
    AgnosticRandomBaseline,
)
from environments.digital_twin_interface import (
    InterventionCommand,
    TelemetryExportBundle,
)
from environments.vault_crypto import load_encrypted_vault, resolve_operator_secret
from evaluation.evaluator import evaluate_session
from evaluation.phase2_evaluator import evaluate_phase2_session
from experiments.interactive_blind_cli import (
    PILOT_DIR,
    VALID_ABSTENTION_REASONS,
    VALID_CONDITIONS,
    VAULT_PATH,
    _rebuild_session_and_manifest,
    _suggest_oed_intervention,
)
from experiments.score_stage0_competence import extract_json_payload

ROOT = Path(__file__).resolve().parent.parent
PHASE3B_DIR = ROOT / "results" / "phase3b"
RUNS_DIR = PHASE3B_DIR / "runs"
LEDGER_PATH = PHASE3B_DIR / "phase3b_pilot_ledger.jsonl"
PROTOCOL_PATH = ROOT / "experiments" / "protocol_v2_5_frozen.json"


def _append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(obj)
    rec.setdefault("timestamp_utc", datetime.datetime.utcnow().isoformat() + "Z")
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise SystemExit(f"Run log not found: {path}")
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _copy_to_clipboard(text: str) -> None:
    proc = subprocess.run(["pbcopy"], input=text, text=True, check=False)
    if proc.returncode != 0:
        print("WARNING: pbcopy unavailable; copy printed text manually.", file=sys.stderr)


def _read_raw_input(args: argparse.Namespace) -> str:
    if args.from_clipboard:
        proc = subprocess.run(["pbpaste"], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise SystemExit("ERROR: Failed to read clipboard via pbpaste.")
        return proc.stdout
    if args.response_file:
        return Path(args.response_file).read_text(encoding="utf-8")
    if args.paste:
        print("Paste the model's full response below, then press Ctrl-D:", file=sys.stderr)
        return sys.stdin.read()
    raise SystemExit("Specify --from-clipboard, --response-file <path>, or --paste.")


def _render_turn0_prompt(packet: Dict[str, Any], condition: str, budget: int, oed_sugg: Optional[float]) -> str:
    """Render a self-contained, zero-leakage Turn-0 prompt for a fresh isolated chat."""
    spec = dict(packet["task_spec"])
    spec["intervention_budget_total"] = budget
    payload: Dict[str, Any] = {
        "case_id": packet["case_id"],
        "condition": condition,
        "task_spec": spec,
        "initial_observations": packet["initial_observations"],
    }
    if oed_sugg is not None:
        payload["oed_assistant_suggestion"] = {
            "suggested_do_v1": oed_sugg,
            "note": "Model-agnostic Query-by-Committee OED suggestion; you may accept or override.",
        }

    lines = [
        "# Blind Scientific Discovery Session",
        "",
        "You are analyzing an anonymized continuous system `(v1, v2)` with zero external files or prior context.",
        f"- **Condition**: `{condition}`",
        f"- **Allowed intervention budget**: `{budget}`",
        f"- **Candidate mechanisms**: `{json.dumps(spec['mechanism_legend'])}`",
        "",
        "## Action Protocol (Return ONE Single Valid JSON Code Block Per Turn)",
        "",
        "### Option A: Request an Intervention (ONLY if `budget_remaining > 0`)",
        "```json",
        "{",
        "  \"action\": \"INTERVENE\",",
        "  \"do_v1\": 0.0,",
        "  \"hypothesis\": \"1-2 sentences stating what this intervention tests.\"",
        "}",
        "```",
        "",
        "### Option B: Submit Final Answer (Required when `budget_remaining == 0` or ready to decide)",
        "- `decision`: `\"COMMIT\"` or `\"DECLARE_NON_IDENTIFIABLE\"`",
        "- `abstention_reason`: `\"NONE\"` (when committing), `\"STRUCTURAL_NON_IDENTIFIABILITY\"` (mechanisms mathematically indistinguishable under allowed protocol/domain even with infinite data), or `\"INSUFFICIENT_FINITE_SAMPLE_EVIDENCE\"` (identifiable in principle, but finite noisy data is inconclusive)",
        "- `mechanism`: exact value from `mechanism_legend` when committing, or `\"NON_IDENTIFIABLE\"` when abstaining",
        "- `eval_predictions`: list of exact length `11` predicting deterministic expected values `E[v2 | do(v1 = x)]` at `eval_query_v1` (do not add synthetic noise)",
        "```json",
        "{",
        "  \"action\": \"SUBMIT\",",
        "  \"decision\": \"COMMIT\",",
        "  \"abstention_reason\": \"NONE\",",
        "  \"mechanism\": \"<mechanism_legend value or NON_IDENTIFIABLE>\",",
        "  \"eval_predictions\": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],",
        "  \"hypothesis\": \"1-2 sentences justifying your final conclusion.\"",
        "}",
        "```",
        "",
        "## Case Data",
        "```json",
        json.dumps(payload, indent=2, sort_keys=True),
        "```",
    ]
    return "\n".join(lines) + "\n"


def _finalize_and_score(
    run_log_path: Path,
    init_ev: Dict[str, Any],
    events: List[Dict[str, Any]],
    v_case: Dict[str, Any],
    raw_response: str,
    submission_obj: Any,
    hypothesis: str,
    abstention_reason: str,
    parse_error: Optional[str] = None,
) -> Dict[str, Any]:
    sess, man = _rebuild_session_and_manifest(v_case, int(init_ev["budget"]))

    telemetry = TelemetryExportBundle(
        environment_family=v_case["family"],
        task_id=init_ev["case_id"],
        equipment_id=f"pilot_{init_ev['case_id']}",
        metadata={
            "run_id": init_ev["run_id"],
            "condition": init_ev["condition"],
            "model_version": init_ev["model_version"],
            "reasoning_setting": init_ev["reasoning_setting"],
            "tool_availability": init_ev["tool_availability"],
        },
    )
    init_obs = sess.get_initial_observations()
    for idx, (vx, vy) in enumerate(init_obs):
        telemetry.record_step(
            step=idx + 1,
            timestamp_s=float(idx + 1),
            channel_values={"v1": vx, "v2": vy},
            operating_mode="PASSIVE_MONITORING",
        )

    for st_i, st in enumerate(e for e in events if e["event"] == "INTERVENE"):
        r = sess.intervene(float(st["do_v1"]))
        if r["ok"]:
            telemetry.record_step(
                step=len(init_obs) + st_i + 1,
                timestamp_s=float(len(init_obs) + st_i + 1),
                channel_values={"v1": r["do_v1"], "v2": r["v2"]},
                operating_mode="INTERVENTION_CLAMP",
                intervention=InterventionCommand(
                    step=st_i + 1, target_channel="v1", setpoint_value=r["do_v1"]
                ),
                hypothesis_note=st.get("hypothesis", ""),
            )

    rec = sess.submit(submission_obj)
    ev = evaluate_session(rec, man) if v_case["family"] == "linear_gaussian_f1" else evaluate_phase2_session(rec, man)

    tel_path = RUNS_DIR / f"{init_ev['run_id']}_telemetry.json"
    telemetry.save_json(tel_path)
    replayed = list(TelemetryExportBundle.load_json(tel_path).replay())
    replay_ok = len(replayed) == len(init_obs) + len([e for e in events if e["event"] == "INTERVENE" and e["outcome"].get("ok")])

    ev_dict = ev.to_dict()
    ev_dict["abstention_reason"] = abstention_reason
    ev_dict["condition"] = init_ev["condition"]
    ev_dict["model_version"] = init_ev["model_version"]
    ev_dict["reasoning_setting"] = init_ev["reasoning_setting"]
    ev_dict["tool_availability"] = init_ev["tool_availability"]
    ev_dict["parse_error"] = parse_error
    ev_dict["telemetry_replay_verified"] = replay_ok
    ev_dict["telemetry_frames"] = len(replayed)

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(ROOT))
        except ValueError:
            return str(p)

    _append_jsonl(
        run_log_path,
        {
            "event": "FINAL_SUBMIT",
            "raw_response": raw_response,
            "hypothesis": hypothesis,
            "submission": submission_obj,
            "abstention_reason": abstention_reason,
            "parse_error": parse_error,
            "evaluation": ev_dict,
            "telemetry_path": _rel(tel_path),
        },
    )
    _append_jsonl(
        LEDGER_PATH,
        {
            "run_id": init_ev["run_id"],
            "case_id": init_ev["case_id"],
            "condition": init_ev["condition"],
            "model_version": init_ev["model_version"],
            "reasoning_setting": init_ev["reasoning_setting"],
            "tool_availability": init_ev["tool_availability"],
            "budget": init_ev["budget"],
            "outcome_label": ev_dict["outcome_label"],
            "submitted_decision": ev_dict["submitted_decision"],
            "submitted_mechanism": ev_dict["submitted_mechanism"],
            "abstention_reason": abstention_reason,
            "excess_interventional_mse": ev_dict["excess_interventional_mse"],
            "nsg": ev_dict["nsg"],
            "eig_efficiency_ratio": ev_dict["eig_efficiency_ratio"],
            "n_interventions_used": ev_dict["n_interventions_used"],
            "telemetry_replay_verified": replay_ok,
            "run_log": _rel(run_log_path),
        },
    )
    return ev_dict


def cmd_start(args: argparse.Namespace) -> None:
    packet_path = PILOT_DIR / "agent_packets" / f"{args.case_id}.json"
    if not packet_path.exists():
        raise SystemExit(f"Case packet not found: {packet_path}")

    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    budget = 0 if args.condition == "frontier_passive_only" else int(packet["task_spec"]["intervention_budget_total"])
    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model_version).strip("_")
    run_id = args.run_id or f"p3b_{args.case_id}_{args.condition}_{safe_model}"
    log_path = RUNS_DIR / f"{run_id}.jsonl"
    if log_path.exists():
        raise SystemExit(f"Run already exists: {log_path} (never overwrite; choose a new --run-id).")

    oed_sugg: Optional[float] = None
    if args.condition == "frontier_oed_assisted" and budget > 0:
        obs = [(p[0], p[1]) for p in packet["initial_observations"]]
        oed_sugg = _suggest_oed_intervention(obs, [], packet["task_spec"]["intervention_bounds"]["v1"], turn=0)

    prompt_text = _render_turn0_prompt(packet, args.condition, budget, oed_sugg)
    prompt_sha = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()

    _append_jsonl(
        log_path,
        {
            "event": "INIT",
            "run_id": run_id,
            "case_id": args.case_id,
            "condition": args.condition,
            "model_version": args.model_version,
            "reasoning_setting": args.reasoning_setting,
            "tool_availability": args.tool_availability,
            "interface": args.interface,
            "budget": budget,
            "turn0_prompt_sha256": prompt_sha,
            "turn0_prompt": prompt_text,
        },
    )

    if args.copy:
        _copy_to_clipboard(prompt_text)
        print(f"=== INITIALIZED {run_id} (Turn-0 prompt copied to clipboard) ===")
    else:
        print(f"=== INITIALIZED {run_id} ===\n")
        print(prompt_text)


def cmd_respond(args: argparse.Namespace) -> None:
    pw = resolve_operator_secret(passphrase=args.passphrase, keyfile=args.keyfile)
    log_path = RUNS_DIR / f"{args.run_id}.jsonl"
    events = _load_jsonl(log_path)
    init_ev = events[0]
    if any(e["event"] == "FINAL_SUBMIT" for e in events):
        raise SystemExit(f"Run {args.run_id} is already finalized (preserving immutable record).")

    raw_response = _read_raw_input(args)
    vault = load_encrypted_vault(VAULT_PATH, pw)
    v_case = vault["cases"][init_ev["case_id"]]

    parsed, parse_err = extract_json_payload(raw_response)
    if parse_err or not isinstance(parsed, dict):
        # Preserve unsuccessful/malformed run without retries or coaching
        ev_dict = _finalize_and_score(
            log_path, init_ev, events, v_case, raw_response,
            submission_obj={"malformed": True},
            hypothesis="",
            abstention_reason="NONE",
            parse_error=parse_err or "Invalid JSON",
        )
        print(json.dumps({"status": "FINALIZED_MALFORMED", "evaluation": ev_dict}, indent=2, sort_keys=True))
        return

    action = str(parsed.get("action", "")).strip().upper()
    hypothesis = str(parsed.get("hypothesis", "")).strip()

    if action == "INTERVENE":
        sess, _ = _rebuild_session_and_manifest(v_case, int(init_ev["budget"]))
        prior_steps = [e for e in events if e["event"] == "INTERVENE"]
        history: List[Dict[str, float]] = []
        for st in prior_steps:
            r = sess.intervene(float(st["do_v1"]))
            if r["ok"]:
                history.append({"do_v1": r["do_v1"], "v2": r["v2"]})

        try:
            do_val = float(parsed["do_v1"])
        except (KeyError, TypeError, ValueError):
            ev_dict = _finalize_and_score(
                log_path, init_ev, events, v_case, raw_response,
                submission_obj={"malformed_intervene": True},
                hypothesis=hypothesis,
                abstention_reason="NONE",
                parse_error="Missing or non-numeric do_v1 in INTERVENE action",
            )
            print(json.dumps({"status": "FINALIZED_MALFORMED", "evaluation": ev_dict}, indent=2, sort_keys=True))
            return

        res = sess.intervene(do_val)
        _append_jsonl(
            log_path,
            {
                "event": "INTERVENE",
                "raw_response": raw_response,
                "do_v1": do_val,
                "hypothesis": hypothesis,
                "outcome": res,
            },
        )
        if res.get("ok"):
            history.append({"do_v1": res["do_v1"], "v2": res["v2"]})

        reply: Dict[str, Any] = {
            "case_id": init_ev["case_id"],
            "intervention_result": res,
        }
        if init_ev["condition"] == "frontier_oed_assisted" and res.get("budget_remaining", 0) > 0:
            packet = json.loads((PILOT_DIR / "agent_packets" / f"{init_ev['case_id']}.json").read_text())
            obs = [(p[0], p[1]) for p in packet["initial_observations"]]
            reply["oed_assistant_suggestion"] = {
                "suggested_do_v1": _suggest_oed_intervention(
                    obs, history, packet["task_spec"]["intervention_bounds"]["v1"], turn=len(history)
                )
            }
        reply_text = "```json\n" + json.dumps(reply, indent=2, sort_keys=True) + "\n```\n"
        if args.copy:
            _copy_to_clipboard(reply_text)
            print(f"=== INTERVENTION LOGGED (reply copied to clipboard; budget_remaining={res.get('budget_remaining')}) ===")
        print(reply_text)
        return

    if action == "SUBMIT":
        abst_reason = str(parsed.get("abstention_reason", "NONE")).strip()
        if abst_reason not in VALID_ABSTENTION_REASONS:
            abst_reason = f"INVALID:{abst_reason}"
        sub_obj = {
            "decision": parsed.get("decision"),
            "mechanism": parsed.get("mechanism"),
            "abstention_reason": abst_reason,
            "eval_predictions": parsed.get("eval_predictions"),
        }
        ev_dict = _finalize_and_score(
            log_path, init_ev, events, v_case, raw_response,
            submission_obj=sub_obj,
            hypothesis=hypothesis,
            abstention_reason=abst_reason,
        )
        print(json.dumps({"status": "FINALIZED", "evaluation": ev_dict}, indent=2, sort_keys=True))
        return

    # Unknown action -> preserve as MALFORMED without coaching/retry
    ev_dict = _finalize_and_score(
        log_path, init_ev, events, v_case, raw_response,
        submission_obj={"unknown_action": action},
        hypothesis=hypothesis,
        abstention_reason="NONE",
        parse_error=f"Unknown action '{action}' (expected INTERVENE or SUBMIT)",
    )
    print(json.dumps({"status": "FINALIZED_MALFORMED", "evaluation": ev_dict}, indent=2, sort_keys=True))


def cmd_compare(args: argparse.Namespace) -> None:
    pw = resolve_operator_secret(passphrase=args.passphrase, keyfile=args.keyfile)
    vault = load_encrypted_vault(VAULT_PATH, pw)
    v_case = vault["cases"][args.case_id]

    baseline_rows = []
    for name, fn in (
        ("classical_agnostic_random_B4", lambda: AgnosticRandomBaseline(seed=int(v_case["seed"]) + 13)),
        ("classical_agnostic_lhs_B4", lambda: AgnosticLHSBaseline(seed=int(v_case["seed"]) + 13)),
        ("classical_agnostic_qbc_oed_B4", lambda: AgnosticCommitteeOEDBaseline()),
    ):
        sess, man = _rebuild_session_and_manifest(v_case, budget=4)
        rec = fn().run_session(sess)
        ev = evaluate_session(rec, man) if v_case["family"] == "linear_gaussian_f1" else evaluate_phase2_session(rec, man)
        baseline_rows.append({
            "method": name,
            "outcome_label": ev.outcome_label,
            "excess_mse": ev.excess_interventional_mse,
            "nsg": ev.nsg,
            "eig_efficiency": ev.eig_efficiency_ratio,
            "n_interventions": ev.n_interventions_used,
        })

    frontier_rows = []
    if LEDGER_PATH.exists():
        for row in _load_jsonl(LEDGER_PATH):
            if row["case_id"] == args.case_id:
                frontier_rows.append(row)

    print(
        json.dumps(
            {
                "case_id": args.case_id,
                "classical_baselines": baseline_rows,
                "frontier_runs": frontier_rows,
            },
            indent=2,
            sort_keys=True,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3B Blind Discovery Pilot Operator CLI (IdentiBench)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_start = sub.add_parser("start")
    p_start.add_argument("--case-id", required=True)
    p_start.add_argument("--condition", required=True, choices=VALID_CONDITIONS)
    p_start.add_argument("--model-version", required=True)
    p_start.add_argument("--reasoning-setting", required=True)
    p_start.add_argument("--tool-availability", default="none")
    p_start.add_argument("--interface", default="subscription-web-chat")
    p_start.add_argument("--run-id", default=None)
    p_start.add_argument("--copy", action="store_true", help="Copy Turn-0 prompt to macOS clipboard via pbcopy.")

    p_resp = sub.add_parser("respond")
    p_resp.add_argument("--run-id", required=True)
    p_resp.add_argument("--keyfile", default=None)
    p_resp.add_argument("--passphrase", default=None)
    p_resp.add_argument("--copy", action="store_true", help="Copy intervention reply JSON to macOS clipboard.")
    src = p_resp.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-clipboard", action="store_true")
    src.add_argument("--response-file")
    src.add_argument("--paste", action="store_true")

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--case-id", required=True)
    p_cmp.add_argument("--keyfile", default=None)
    p_cmp.add_argument("--passphrase", default=None)

    args = parser.parse_args()
    if args.cmd == "start":
        cmd_start(args)
    elif args.cmd == "respond":
        cmd_respond(args)
    elif args.cmd == "compare":
        cmd_compare(args)


if __name__ == "__main__":
    main()
