"""Interactive subscription-friendly CLI for blind frontier-model evaluation.

Zero paid API calls. The human operator runs this CLI in a separate terminal
with a private keyfile (~/.sdb_operator/vault.key) or SDB_VAULT_PASSPHRASE
(never exposed to the evaluated model), pastes only the printed turn packet
into their subscription chat (Gemini/GPT), and enters the model's response back.

Guarantees:
- Passive (B=0), active (B=4), and OED-assisted (B=4) conditions evaluate on
  the exact same 12 tasks, initial observations, eval_query_v1 points, and
  deterministic expected targets (eval_true_means) for direct comparability.
- Under frontier_passive_only (B=0), protocol-effective identifiability is False
  across all three families (F1, F2, F3) because observational distributions of
  competing mechanisms are mathematically identical.
- Explicitly logs abstention_reason (NONE, STRUCTURAL_NON_IDENTIFIABILITY,
  INSUFFICIENT_FINITE_SAMPLE_EVIDENCE), exact model_version, reasoning_setting,
  and tool_availability.
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from agents.agnostic_baselines import AgnosticCommitteeOEDBaseline
from environments.digital_twin_interface import (
    InterventionCommand,
    TelemetryExportBundle,
)
from environments.feedback_vs_exogenous_f3 import (
    FeedbackEquivalenceSpec,
    FeedbackMechanism,
    build_feedback_task,
)
from environments.linear_gaussian_f1 import (
    EquivalenceSpec,
    MechanismType,
    RegimeType,
    build_sealed_task,
)
from environments.threshold_activation_f2 import (
    ThresholdEquivalenceSpec,
    ThresholdMechanism,
    build_threshold_task,
)
from environments.vault_crypto import load_encrypted_vault, resolve_operator_secret
from evaluation.evaluator import evaluate_session
from evaluation.phase2_evaluator import evaluate_phase2_session

ROOT = Path(__file__).resolve().parent.parent
PILOT_DIR = ROOT / "results" / "phase2_5" / "blind_pilot"
LOGS_DIR = ROOT / "results" / "phase2_5" / "pilot_logs"
VAULT_PATH = PILOT_DIR / "sealed_vault.enc"

VALID_CONDITIONS = (
    "frontier_passive_only",
    "frontier_active",
    "frontier_oed_assisted",
)
VALID_ABSTENTION_REASONS = (
    "NONE",
    "STRUCTURAL_NON_IDENTIFIABILITY",
    "INSUFFICIENT_FINITE_SAMPLE_EVIDENCE",
)


def _rebuild_session_and_manifest(vault_case: Dict[str, Any], budget: int) -> Tuple[Any, Any]:
    """Rebuild sealed session and manifest with protocol-consistent identifiability."""
    fam = vault_case["family"]
    cid = vault_case["case_id"]
    pid = vault_case["pair_id"]
    seed = int(vault_case["seed"])
    # Under passive-only (budget == 0), all three families are observationally
    # equivalent and therefore structurally non-identifiable under the protocol.
    effective_identifiable = False if budget == 0 else bool(vault_case["identifiable"])

    if fam == "linear_gaussian_f1":
        sp = EquivalenceSpec(**vault_case["spec"])
        regime = (
            RegimeType.PASSIVE_NON_IDENTIFIABLE
            if not effective_identifiable
            else RegimeType.INTERVENTIONAL_IDENTIFIABLE
        )
        return build_sealed_task(
            cid, pid, regime, MechanismType(vault_case["true_mechanism"]),
            sp, seed=seed, n_initial_obs=60, intervention_budget=budget, n_eval_points=11
        )
    if fam == "threshold_activation_f2":
        from dataclasses import replace

        sp = ThresholdEquivalenceSpec(**vault_case["spec"])
        sess, man = build_threshold_task(
            cid, pid, bool(vault_case["identifiable"]),
            ThresholdMechanism(vault_case["true_mechanism"]),
            sp, seed=seed, n_initial_obs=60, intervention_budget=budget, n_eval_points=11
        )
        if not effective_identifiable and man.identifiable:
            man = replace(man, identifiable=False)
        return sess, man
    if fam == "feedback_vs_exogenous_f3":
        from dataclasses import replace

        sp = FeedbackEquivalenceSpec(**vault_case["spec"])
        sess, man = build_feedback_task(
            cid, pid, bool(vault_case["identifiable"]),
            FeedbackMechanism(vault_case["true_mechanism"]),
            sp, seed=seed, n_initial_obs=60, intervention_budget=budget, n_eval_points=11
        )
        if not effective_identifiable and man.identifiable:
            man = replace(man, identifiable=False)
        return sess, man
    raise ValueError(f"Unknown family: {fam}")


def _append_log(run_log_path: Path, event: Dict[str, Any]) -> None:
    run_log_path.parent.mkdir(parents=True, exist_ok=True)
    event = dict(event)
    event["timestamp_utc"] = datetime.datetime.utcnow().isoformat() + "Z"
    with run_log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, sort_keys=True) + "\n")


def _load_events(run_log_path: Path) -> List[Dict[str, Any]]:
    if not run_log_path.exists():
        raise SystemExit(f"ERROR: Run log not found: {run_log_path}")
    return [json.loads(line) for line in run_log_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _suggest_oed_intervention(
    obs: List[Tuple[float, float]],
    interventions: List[Dict[str, float]],
    bounds: List[float],
    turn: int,
) -> float:
    helper = AgnosticCommitteeOEDBaseline(n_candidates=41)
    lo, hi = bounds
    step = (hi - lo) / 40.0
    cands = [lo + i * step for i in range(41)]
    ordered = cands if (turn % 2 == 0) else list(reversed(cands))
    best_x = ordered[-1]
    best_sc = -1.0
    for c in ordered:
        sc = helper._committee_variance(obs, interventions, c)
        if sc > best_sc + 1e-12:
            best_sc = sc
            best_x = c
    return round(best_x, 4)


def cmd_init(args: argparse.Namespace) -> None:
    if args.condition not in VALID_CONDITIONS:
        raise SystemExit(f"Invalid condition. Choose from: {VALID_CONDITIONS}")
    packet_path = PILOT_DIR / "agent_packets" / f"{args.case_id}.json"
    if not packet_path.exists():
        raise SystemExit(f"Case packet not found: {packet_path}")

    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    budget = 0 if args.condition == "frontier_passive_only" else packet["task_spec"]["intervention_budget_total"]
    run_id = args.run_id or f"{args.case_id}_{args.condition}_{args.model.replace('/', '_')}"
    log_path = LOGS_DIR / f"{run_id}.jsonl"
    if log_path.exists():
        raise SystemExit(f"Run already exists: {log_path} (use a new --run-id to preserve history)")

    _append_log(
        log_path,
        {
            "event": "INIT",
            "run_id": run_id,
            "case_id": args.case_id,
            "condition": args.condition,
            "model_version": args.model,
            "reasoning_setting": args.reasoning_setting,
            "tool_availability": args.tool_availability,
            "budget": budget,
        },
    )

    out_packet = dict(packet)
    out_packet["task_spec"] = dict(packet["task_spec"])
    out_packet["task_spec"]["intervention_budget_total"] = budget
    out_packet["condition"] = args.condition
    out_packet["required_abstention_reason_enum"] = list(VALID_ABSTENTION_REASONS)
    if args.condition == "frontier_oed_assisted" and budget > 0:
        obs = [(p[0], p[1]) for p in packet["initial_observations"]]
        out_packet["oed_assistant_suggestion"] = {
            "suggested_do_v1": _suggest_oed_intervention(
                obs, [], packet["task_spec"]["intervention_bounds"]["v1"], turn=0
            ),
            "note": "Suggested by model-agnostic Query-by-Committee OED; you may accept or override.",
        }

    print(f"=== RUN INITIALIZED: {run_id} ===")
    print("Paste the following JSON packet into the frontier model chat:\n")
    print(json.dumps(out_packet, indent=2, sort_keys=True))


def cmd_step(args: argparse.Namespace) -> None:
    pw = resolve_operator_secret(passphrase=args.passphrase, keyfile=args.keyfile)
    log_path = LOGS_DIR / f"{args.run_id}.jsonl"
    events = _load_events(log_path)
    init_ev = events[0]
    vault = load_encrypted_vault(VAULT_PATH, pw)
    v_case = vault["cases"][init_ev["case_id"]]
    sess, _ = _rebuild_session_and_manifest(v_case, int(init_ev["budget"]))

    prior_steps = [e for e in events if e["event"] == "INTERVENE"]
    history: List[Dict[str, float]] = []
    for st in prior_steps:
        r = sess.intervene(float(st["do_v1"]))
        if r["ok"]:
            history.append({"do_v1": r["do_v1"], "v2": r["v2"]})

    res = sess.intervene(float(args.do_v1))
    _append_log(
        log_path,
        {
            "event": "INTERVENE",
            "do_v1": float(args.do_v1),
            "hypothesis": args.hypothesis,
            "outcome": res,
        },
    )
    if res["ok"]:
        history.append({"do_v1": res["do_v1"], "v2": res["v2"]})

    response_payload: Dict[str, Any] = {
        "run_id": args.run_id,
        "intervention_result": res,
    }
    if init_ev["condition"] == "frontier_oed_assisted" and res.get("budget_remaining", 0) > 0:
        packet = json.loads((PILOT_DIR / "agent_packets" / f"{init_ev['case_id']}.json").read_text())
        obs = [(p[0], p[1]) for p in packet["initial_observations"]]
        response_payload["oed_assistant_suggestion"] = {
            "suggested_do_v1": _suggest_oed_intervention(
                obs, history, packet["task_spec"]["intervention_bounds"]["v1"], turn=len(history)
            )
        }
    print(json.dumps(response_payload, indent=2, sort_keys=True))


def cmd_submit(args: argparse.Namespace) -> None:
    pw = resolve_operator_secret(passphrase=args.passphrase, keyfile=args.keyfile)
    log_path = LOGS_DIR / f"{args.run_id}.jsonl"
    events = _load_events(log_path)
    init_ev = events[0]
    vault = load_encrypted_vault(VAULT_PATH, pw)
    v_case = vault["cases"][init_ev["case_id"]]
    sess, man = _rebuild_session_and_manifest(v_case, int(init_ev["budget"]))

    telemetry = TelemetryExportBundle(
        environment_family=v_case["family"],
        task_id=init_ev["case_id"],
        equipment_id=f"pilot_{init_ev['case_id']}",
        metadata={
            "run_id": args.run_id,
            "condition": init_ev["condition"],
            "model_version": init_ev.get("model_version", ""),
            "reasoning_setting": init_ev.get("reasoning_setting", ""),
            "tool_availability": init_ev.get("tool_availability", ""),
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

    preds = json.loads(args.predictions)
    submission = {
        "decision": args.decision,
        "mechanism": args.mechanism,
        "abstention_reason": args.abstention_reason,
        "eval_predictions": preds,
    }
    rec = sess.submit(submission)
    if v_case["family"] == "linear_gaussian_f1":
        ev = evaluate_session(rec, man)
    else:
        ev = evaluate_phase2_session(rec, man)

    tel_path = LOGS_DIR / f"{args.run_id}_telemetry.json"
    telemetry.save_json(tel_path)
    out_dict = ev.to_dict()
    out_dict["abstention_reason"] = args.abstention_reason
    out_dict["condition"] = init_ev["condition"]
    _append_log(
        log_path,
        {
            "event": "SUBMIT",
            "hypothesis": args.hypothesis,
            "submission": submission,
            "evaluation": out_dict,
            "telemetry_path": str(tel_path.relative_to(ROOT)),
        },
    )
    print(json.dumps(out_dict, indent=2, sort_keys=True))


def cmd_replay(args: argparse.Namespace) -> None:
    tel_path = LOGS_DIR / f"{args.run_id}_telemetry.json"
    bundle = TelemetryExportBundle.load_json(tel_path)
    frames = list(bundle.replay())
    int_frames = [f for f in frames if f["operating_mode"] == "INTERVENTION_CLAMP"]
    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "schema_version": bundle.schema_version,
                "total_frames": len(frames),
                "passive_frames": len(frames) - len(int_frames),
                "intervention_frames": int_frames,
            },
            indent=2,
            sort_keys=True,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind subscription-based evaluation CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-session")
    p_init.add_argument("--case-id", required=True)
    p_init.add_argument("--condition", required=True, choices=VALID_CONDITIONS)
    p_init.add_argument("--model", required=True, help="Exact model version label.")
    p_init.add_argument("--reasoning-setting", default="unspecified")
    p_init.add_argument("--tool-availability", default="none")
    p_init.add_argument("--run-id", default=None)

    p_step = sub.add_parser("step")
    p_step.add_argument("--run-id", required=True)
    p_step.add_argument("--do-v1", required=True, type=float)
    p_step.add_argument("--hypothesis", required=True)
    p_step.add_argument("--keyfile", default=None)
    p_step.add_argument("--passphrase", default=None)

    p_sub = sub.add_parser("submit")
    p_sub.add_argument("--run-id", required=True)
    p_sub.add_argument("--decision", required=True, choices=["COMMIT", "DECLARE_NON_IDENTIFIABLE"])
    p_sub.add_argument("--mechanism", required=True)
    p_sub.add_argument(
        "--abstention-reason",
        default="NONE",
        choices=VALID_ABSTENTION_REASONS,
    )
    p_sub.add_argument("--predictions", required=True)
    p_sub.add_argument("--hypothesis", required=True)
    p_sub.add_argument("--keyfile", default=None)
    p_sub.add_argument("--passphrase", default=None)

    p_rep = sub.add_parser("replay-telemetry")
    p_rep.add_argument("--run-id", required=True)

    args = parser.parse_args()
    if args.cmd == "init-session":
        cmd_init(args)
    elif args.cmd == "step":
        cmd_step(args)
    elif args.cmd == "submit":
        cmd_submit(args)
    elif args.cmd == "replay-telemetry":
        cmd_replay(args)


if __name__ == "__main__":
    main()
