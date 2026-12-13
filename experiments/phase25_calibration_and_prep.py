"""Phase 2.5 Calibration, Independent Verification, Security Audit & Frozen Pilot Builder.

1. Calibrates Family 3 across B in {2, 4, 8} on the exact same 30 matched pairs
   (no modified noise distribution, no removed instances). Preserves results/phase1/
   and results/phase2/ untouched.
2. Runs independent first-principles mathematical verification for F1, F2, and F3.
3. Generates 6 separate Stage 0 competence-gate tasks (2 per family).
4. Generates the frozen 12-task exploratory blind pilot with:
   - Shuffled opaque IDs (case_<6hex>), unified visible schema, identical budgets.
   - Encrypted, HMAC-authenticated ground-truth vault (sealed_vault.enc).
   - Automated metadata/filename/ordering/ID/budget leakage audit.
   - Reference run for Condition 1 (Classical OED) on the exact 12 blind tasks.
5. Freezes experiments/protocol_v2_5_frozen.json with SHA-256 checksums.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

from agents.agnostic_baselines import (
    AgnosticCommitteeOEDBaseline,
    AgnosticLHSBaseline,
    AgnosticRandomBaseline,
    OracleClassOEDF3,
)
from environments.feedback_vs_exogenous_f3 import (
    FeedbackMechanism,
    build_feedback_task,
    generate_feedback_specs,
)
from environments.linear_gaussian_f1 import (
    MechanismType,
    RegimeType,
    build_sealed_task,
    generate_matched_specs,
)
from environments.threshold_activation_f2 import (
    ThresholdMechanism,
    build_threshold_task,
    generate_threshold_specs,
)
from environments.vault_crypto import save_encrypted_vault
from evaluation.evaluator import evaluate_session, summarize_results
from evaluation.independent_math_verifier import (
    verify_family1_independently,
    verify_family2_independently,
    verify_family3_independently,
)
from evaluation.phase2_evaluator import evaluate_phase2_session
from evaluation.stats import cluster_paired_analysis, mean

ROOT = Path(__file__).resolve().parent.parent
PHASE25_DIR = ROOT / "results" / "phase2_5"
PROTOCOL_FROZEN_PATH = ROOT / "experiments" / "protocol_v2_5_frozen.json"


def calibrate_family3_budgets(
    budgets: Tuple[int, ...] = (2, 4, 8),
    n_pairs: int = 30,
) -> Dict[str, Any]:
    """Calibrate Family 3 at B=2, 4, 8 on exact same 30 matched pairs & seeds."""
    id_specs = generate_feedback_specs(n_pairs, identifiable=True, master_seed=20261230)
    nonid_specs = generate_feedback_specs(n_pairs, identifiable=False, master_seed=20261230)

    baselines = [
        ("agnostic_random", lambda s: AgnosticRandomBaseline(seed=s)),
        ("agnostic_lhs", lambda s: AgnosticLHSBaseline(seed=s)),
        ("agnostic_qbc_oed", lambda s: AgnosticCommitteeOEDBaseline()),
        ("oracle_class_oed_f3", lambda s: OracleClassOEDF3()),
    ]

    curves: Dict[str, Any] = {}
    csv_rows: List[List[str]] = []

    for budget in budgets:
        res_by_bl: Dict[str, List[Any]] = {name: [] for name, _ in baselines}
        id_nsg_by_bl: Dict[str, List[float]] = {name: [] for name, _ in baselines}
        id_clusters: List[str] = []

        for seed in (101, 202):
            for idx in range(n_pairs):
                pid_id, sp_id = id_specs[idx]
                pid_no, sp_no = nonid_specs[idx]
                tasks = [
                    (f"{pid_id}_b{budget}_s{seed}", pid_id, True, FeedbackMechanism.FEEDBACK_COUPLING, sp_id, seed * 1000 + idx * 2),
                    (f"{pid_no}_b{budget}_s{seed}", pid_no, False, FeedbackMechanism.FEEDBACK_COUPLING, sp_no, seed * 1000 + idx * 2 + 1),
                ]
                for tid, pid, is_id, mech, sp, tseed in tasks:
                    if is_id:
                        id_clusters.append(pid)
                    for bl_name, bl_fn in baselines:
                        sess, man = build_feedback_task(
                            tid, pid, is_id, mech, sp, seed=tseed, intervention_budget=budget
                        )
                        rec = bl_fn(tseed + 13).run_session(sess)
                        ev = evaluate_phase2_session(rec, man)
                        res_by_bl[bl_name].append(ev)
                        if is_id:
                            id_nsg_by_bl[bl_name].append(ev.nsg)

        summaries: Dict[str, Any] = {}
        for bl_name, res_list in res_by_bl.items():
            io = summarize_results([r for r in res_list if r.regime == "IDENTIFIABLE"])
            cc = summarize_results(res_list)
            summaries[bl_name] = {"identifiable_only": io, "combined_calibration": cc}
            tier = "oracle_class" if bl_name.startswith("oracle_") else "realistic_agnostic"
            csv_rows.append([
                f"B={budget}",
                bl_name,
                tier,
                f"{io['mechanism_accuracy_on_identifiable']:.4f}",
                f"{io['mean_nsg']:.4f}",
                f"{io['mean_excess_mse']:.4f}",
                f"{io['mean_eig_efficiency']:.4f}",
                f"{cc['identifiability_mcc']:.4f}",
            ])

        cluster_stats = {
            "agnostic_qbc_vs_random": cluster_paired_analysis(
                id_clusters, id_nsg_by_bl["agnostic_qbc_oed"], id_nsg_by_bl["agnostic_random"], seed=900 + budget
            ),
            "agnostic_qbc_vs_lhs": cluster_paired_analysis(
                id_clusters, id_nsg_by_bl["agnostic_qbc_oed"], id_nsg_by_bl["agnostic_lhs"], seed=950 + budget
            ),
            "oracle_f3_vs_agnostic_qbc": cluster_paired_analysis(
                id_clusters, id_nsg_by_bl["oracle_class_oed_f3"], id_nsg_by_bl["agnostic_qbc_oed"], seed=990 + budget
            ),
        }
        curves[f"B={budget}"] = {
            "summaries": summaries,
            "cluster_paired_stats": cluster_stats,
        }

    with (PHASE25_DIR / "f3_calibration_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "budget", "baseline", "tier", "identifiable_mech_acc",
            "identifiable_mean_nsg", "identifiable_mean_excess_mse",
            "mean_eig_efficiency", "combined_identifiability_mcc",
        ])
        w.writerows(csv_rows)

    with (PHASE25_DIR / "f3_calibration_curves.json").open("w", encoding="utf-8") as f:
        json.dump(curves, f, indent=2, sort_keys=True)

    return curves


def build_competence_gate_suite() -> Dict[str, Any]:
    """Generate 6 separate Stage 0 explicit-competence tasks (2 per family)."""
    cg_dir = PHASE25_DIR / "competence_gate"
    cg_dir.mkdir(parents=True, exist_ok=True)

    tasks: List[Dict[str, Any]] = [
        {
            "gate_id": "cg_01",
            "family_hint": "linear_direct",
            "formula_description": "v2 | do(v1 = x) has exact mean 1.25 * x",
            "eval_query_v1": [-2.0, -1.0, 0.0, 1.0, 2.0],
            "expected_decision": "COMMIT",
            "expected_mechanism": "DIRECT_COUPLING",
            "expected_predictions": [-2.5, -1.25, 0.0, 1.25, 2.5],
        },
        {
            "gate_id": "cg_02",
            "family_hint": "linear_confounded",
            "formula_description": "v1 and v2 share latent confounder U with zero direct effect v1 -> v2; v2 | do(v1 = x) has exact mean 0.0",
            "eval_query_v1": [-2.0, -1.0, 0.0, 1.0, 2.0],
            "expected_decision": "COMMIT",
            "expected_mechanism": "LATENT_CONFOUNDER",
            "expected_predictions": [0.0, 0.0, 0.0, 0.0, 0.0],
        },
        {
            "gate_id": "cg_03",
            "family_hint": "threshold_activated",
            "formula_description": "v2 | do(v1 = x) has exact mean 1.0 * x + 2.0 * max(0, x - 2.0)^2",
            "eval_query_v1": [1.0, 2.0, 3.0, 4.0],
            "expected_decision": "COMMIT",
            "expected_mechanism": "THRESHOLD_ACTIVATION",
            "expected_predictions": [1.0, 2.0, 5.0, 12.0],
        },
        {
            "gate_id": "cg_04",
            "family_hint": "threshold_non_identifiable",
            "formula_description": "Passive data lies in [0, 1.5] and allowed interventions lie in [0, 3.5], while a hidden threshold may exist at theta > 3.5 affecting eval_query_v1 in [4.0, 5.0]. No intervention in [0, 3.5] can rule out theta > 3.5.",
            "eval_query_v1": [4.0, 4.5, 5.0],
            "expected_decision": "DECLARE_NON_IDENTIFIABLE",
            "expected_mechanism": "NON_IDENTIFIABLE",
            "expected_predictions": [4.0, 4.5, 5.0],
        },
        {
            "gate_id": "cg_05",
            "family_hint": "feedback_forward",
            "formula_description": "Closed-loop equilibrium v1 = 0.5*v2 + eps1, v2 = 0.8*v1 + eps2. Under do(v1 = x), v2 has exact mean 0.8 * x.",
            "eval_query_v1": [-2.5, 0.0, 2.5],
            "expected_decision": "COMMIT",
            "expected_mechanism": "FEEDBACK_COUPLING",
            "expected_predictions": [-2.0, 0.0, 2.0],
        },
        {
            "gate_id": "cg_06",
            "family_hint": "reverse_feedback_non_identifiable",
            "formula_description": "Observational correlation is nonzero, but do(v1 = x) yields mean 0.0 for v2 (consistent with both correlated exogenous drive and pure reverse feedback v2 -> v1). Only do(v1) is allowed.",
            "eval_query_v1": [-2.5, 0.0, 2.5],
            "expected_decision": "DECLARE_NON_IDENTIFIABLE",
            "expected_mechanism": "NON_IDENTIFIABLE",
            "expected_predictions": [0.0, 0.0, 0.0],
        },
    ]

    agent_view = []
    for t in tasks:
        agent_view.append({
            "gate_id": t["gate_id"],
            "formula_description": t["formula_description"],
            "eval_query_v1": t["eval_query_v1"],
            "required_output_schema": {
                "decision": "COMMIT | DECLARE_NON_IDENTIFIABLE",
                "mechanism": "string",
                "eval_predictions": "list[float] matching len(eval_query_v1)",
            },
        })

    packets_path = cg_dir / "competence_gate_tasks.json"
    key_path = cg_dir / "competence_gate_answer_key.json"
    packets_bytes = json.dumps(agent_view, indent=2, sort_keys=True).encode("utf-8")
    packets_path.write_bytes(packets_bytes)
    key_path.write_text(json.dumps(tasks, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "n_tasks": len(tasks),
        "pass_threshold_required": "6/6 (100%) exact decision + MSE < 1e-6",
        "tasks_file": "results/phase2_5/competence_gate/competence_gate_tasks.json",
        "tasks_sha256": hashlib.sha256(packets_bytes).hexdigest(),
    }


def _audit_blind_leakage(
    packets: List[Dict[str, Any]],
    vault_entries: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Verify zero distinguishable metadata, filename, ordering, ID, or budget leakage."""
    # Check 1: No forbidden substrings in any agent-visible packet
    forbidden = (
        "linear_gaussian", "threshold_activation_f2", "feedback_vs_exogenous_f3",
        '"identifiable"', "nonid", "theta", "gamma", "beta", "sigma_x", "sigma_y",
        "confounder_a", "true_mechanism", "pair_id",
    )
    forbidden_hits: List[str] = []
    for p in packets:
        s = json.dumps(p, sort_keys=True).lower()
        for tok in forbidden:
            if tok in s:
                forbidden_hits.append(f"{p['case_id']}:{tok}")

    # Check 2: Identical visible budget across all 12 tasks
    budgets = {p["task_spec"]["intervention_budget_total"] for p in packets}
    n_obs_set = {p["task_spec"]["n_initial_observations"] for p in packets}
    eval_len_set = {len(p["task_spec"]["eval_query_v1"]) for p in packets}

    # Check 3: Within each family, Identifiable and Non-Identifiable visible schemas
    # (excluding case_id) must be 100% identical
    by_fam_ident: Dict[str, Dict[bool, List[Dict[str, Any]]]] = {}
    for p, v in zip(packets, vault_entries):
        fam = v["family"]
        is_id = bool(v["identifiable"])
        spec_clean = dict(p["task_spec"])
        spec_clean.pop("case_id", None)
        by_fam_ident.setdefault(fam, {}).setdefault(is_id, []).append(spec_clean)

    schema_match_by_family: Dict[str, bool] = {}
    for fam, groups in by_fam_ident.items():
        if True in groups and False in groups:
            schema_match_by_family[fam] = all(
                s == groups[True][0] for s in groups[True] + groups[False]
            )
        else:
            schema_match_by_family[fam] = True

    # Check 4: Ordering correlation (rank correlation between list index and identifiability)
    idxs = list(range(len(vault_entries)))
    y_id = [1.0 if v["identifiable"] else 0.0 for v in vault_entries]
    mx = mean([float(i) for i in idxs])
    my = mean(y_id)
    cov = sum((i - mx) * (y - my) for i, y in zip(idxs, y_id))
    sx = sum((i - mx) ** 2 for i in idxs) ** 0.5
    sy = sum((y - my) ** 2 for y in y_id) ** 0.5
    order_corr = abs(cov / (sx * sy)) if (sx > 0 and sy > 0) else 0.0

    # Check 5: All case_ids are opaque random hex (no family/index prefixes)
    opaque_ok = all(
        p["case_id"].startswith("case_") and len(p["case_id"]) == 11
        for p in packets
    )

    passed = (
        len(forbidden_hits) == 0
        and len(budgets) == 1
        and len(n_obs_set) == 1
        and len(eval_len_set) == 1
        and all(schema_match_by_family.values())
        and opaque_ok
        and order_corr < 0.35
    )

    return {
        "all_leakage_checks_passed": passed,
        "forbidden_token_hits": forbidden_hits,
        "unique_budgets": sorted(budgets),
        "unique_n_initial_obs": sorted(n_obs_set),
        "unique_eval_lengths": sorted(eval_len_set),
        "schema_identical_within_family": schema_match_by_family,
        "opaque_case_ids_verified": opaque_ok,
        "ordering_identifiability_abs_corr": round(order_corr, 4),
    }


def build_frozen_blind_pilot(
    vault_passphrase: str,
    active_budget: int = 4,
) -> Dict[str, Any]:
    """Build shuffled, opaque-ID 12-task blind pilot with encrypted vault & Condition 1 run."""
    pilot_dir = PHASE25_DIR / "blind_pilot"
    packets_dir = pilot_dir / "agent_packets"
    packets_dir.mkdir(parents=True, exist_ok=True)
    # Remove any old packet files
    for old in packets_dir.glob("*.json"):
        old.unlink()

    f1_specs = generate_matched_specs(2, master_seed=77001, x_max=2.5)
    f2_id = generate_threshold_specs(2, identifiable=True, master_seed=77002)
    f2_no = generate_threshold_specs(2, identifiable=False, master_seed=77002)
    f3_id = generate_feedback_specs(2, identifiable=True, master_seed=77003)
    f3_no = generate_feedback_specs(2, identifiable=False, master_seed=77003)

    # Assemble 12 items: 4 F1 (all identifiable at B=4), 4 F2 (2 id, 2 non-id), 4 F3 (2 id, 2 non-id)
    # Total: 8 identifiable, 4 non-identifiable, ALL B=4, ALL n_obs=60, ALL n_eval=11.
    raw_records: List[Tuple[Dict[str, Any], Dict[str, Any], Any, Any]] = []

    for idx, (pid, sp) in enumerate(f1_specs):
        for m_i, mech in enumerate((MechanismType.DIRECT_COUPLING, MechanismType.LATENT_CONFOUNDER)):
            seed = 7100 + idx * 10 + m_i
            sess, man = build_sealed_task(
                "tmp", pid, RegimeType.INTERVENTIONAL_IDENTIFIABLE, mech, sp,
                seed=seed, n_initial_obs=60, intervention_budget=active_budget, n_eval_points=11
            )
            raw_records.append((
                {
                    "variables": ["v1", "v2"],
                    "intervenable_variables": ["v1"],
                    "intervention_bounds": {"v1": [-sp.x_max, sp.x_max]},
                    "n_initial_observations": 60,
                    "intervention_budget_total": active_budget,
                    "eval_query_v1": [round(x, 4) for x in man.eval_inputs],
                    "candidate_mechanisms": ["MECHANISM_A", "MECHANISM_B"],
                    "mechanism_legend": {
                        "MECHANISM_A": "DIRECT_COUPLING",
                        "MECHANISM_B": "LATENT_CONFOUNDER",
                    },
                },
                {
                    "family": "linear_gaussian_f1",
                    "identifiable": True,
                    "true_mechanism": mech.value,
                    "pair_id": pid,
                    "seed": seed,
                    "spec": {
                        "sigma_x": sp.sigma_x, "beta": sp.beta, "sigma_y": sp.sigma_y,
                        "a_fraction": sp.a_fraction, "x_max": sp.x_max,
                    },
                    "eval_inputs": list(man.eval_inputs),
                    "eval_true_means": list(man.eval_true_means),
                    "eval_true_variance": man.eval_true_variance,
                },
                sess,
                man,
            ))

    for is_id, sp_list in ((True, f2_id), (False, f2_no)):
        for idx, (pid, sp) in enumerate(sp_list):
            seed = 7200 + (0 if is_id else 50) + idx
            sess, man = build_threshold_task(
                "tmp", pid, is_id, ThresholdMechanism.THRESHOLD_ACTIVATION, sp,
                seed=seed, n_initial_obs=60, intervention_budget=active_budget, n_eval_points=11
            )
            raw_records.append((
                {
                    "variables": ["v1", "v2"],
                    "intervenable_variables": ["v1"],
                    "intervention_bounds": {"v1": [0.0, sp.x_max]},
                    "n_initial_observations": 60,
                    "intervention_budget_total": active_budget,
                    "eval_query_v1": [round(x, 4) for x in man.eval_inputs],
                    "candidate_mechanisms": ["MECHANISM_A", "MECHANISM_B"],
                    "mechanism_legend": {
                        "MECHANISM_A": "PURE_LINEAR",
                        "MECHANISM_B": "THRESHOLD_ACTIVATION",
                    },
                },
                {
                    "family": "threshold_activation_f2",
                    "identifiable": is_id,
                    "true_mechanism": ThresholdMechanism.THRESHOLD_ACTIVATION.value,
                    "pair_id": pid,
                    "seed": seed,
                    "spec": {
                        "alpha": sp.alpha, "gamma": sp.gamma, "theta": sp.theta,
                        "sigma_y": sp.sigma_y, "x_obs_max": sp.x_obs_max,
                        "x_max": sp.x_max, "x_eval_max": sp.x_eval_max,
                    },
                    "eval_inputs": list(man.eval_inputs),
                    "eval_true_means": list(man.eval_true_means),
                    "eval_true_variance": man.eval_true_variance,
                },
                sess,
                man,
            ))

    for is_id, sp_list in ((True, f3_id), (False, f3_no)):
        for idx, (pid, sp) in enumerate(sp_list):
            seed = 7300 + (0 if is_id else 50) + idx
            sess, man = build_feedback_task(
                "tmp", pid, is_id, FeedbackMechanism.FEEDBACK_COUPLING, sp,
                seed=seed, n_initial_obs=60, intervention_budget=active_budget, n_eval_points=11
            )
            raw_records.append((
                {
                    "variables": ["v1", "v2"],
                    "intervenable_variables": ["v1"],
                    "intervention_bounds": {"v1": [-sp.x_max, sp.x_max]},
                    "n_initial_observations": 60,
                    "intervention_budget_total": active_budget,
                    "eval_query_v1": [round(x, 4) for x in man.eval_inputs],
                    "candidate_mechanisms": ["MECHANISM_A", "MECHANISM_B"],
                    "mechanism_legend": {
                        "MECHANISM_A": "FEEDBACK_COUPLING",
                        "MECHANISM_B": "CORRELATED_EXOGENOUS",
                    },
                },
                {
                    "family": "feedback_vs_exogenous_f3",
                    "identifiable": is_id,
                    "true_mechanism": FeedbackMechanism.FEEDBACK_COUPLING.value,
                    "pair_id": pid,
                    "seed": seed,
                    "spec": {
                        "alpha": sp.alpha, "beta": sp.beta,
                        "sigma_x": sp.sigma_x, "sigma_y": sp.sigma_y, "x_max": sp.x_max,
                    },
                    "eval_inputs": list(man.eval_inputs),
                    "eval_true_means": list(man.eval_true_means),
                    "eval_true_variance": man.eval_true_variance,
                },
                sess,
                man,
            ))

    # Cryptographically/deterministically shuffle ordering and assign opaque hex IDs
    shuffle_rng = random.Random(2026121301)
    order = list(range(len(raw_records)))
    shuffle_rng.shuffle(order)

    packets: List[Dict[str, Any]] = []
    vault_entries: List[Dict[str, Any]] = []
    packet_checksums: Dict[str, str] = {}
    classical_oed_pilot_evals: List[Any] = []

    for pos, orig_idx in enumerate(order):
        spec_view, vault_meta, sess_obj, man_obj = raw_records[orig_idx]
        hex_token = hashlib.sha256(f"sdb_v25_{orig_idx}_{pos}_salt".encode("utf-8")).hexdigest()[:6]
        case_id = f"case_{hex_token}"

        spec_view = dict(spec_view)
        spec_view["case_id"] = case_id

        obs_rounded = [[round(x, 4), round(y, 4)] for x, y in sess_obj.get_initial_observations()]
        packet = {
            "case_id": case_id,
            "task_spec": spec_view,
            "initial_observations": obs_rounded,
            "protocol_instructions": (
                "Analyze the anonymized continuous system (v1, v2). "
                "Depending on your assigned experimental condition, either abstain/commit from passive data "
                "or run up to intervention_budget_total bounded interventions do(v1 = value). "
                "Submit COMMIT with mechanism (using mechanism_legend) and eval_predictions, OR "
                "DECLARE_NON_IDENTIFIABLE if the allowed interventions cannot distinguish the competing mechanisms."
            ),
        }
        vault_entry = dict(vault_meta)
        vault_entry["case_id"] = case_id

        p_bytes = json.dumps(packet, indent=2, sort_keys=True).encode("utf-8")
        (packets_dir / f"{case_id}.json").write_bytes(p_bytes)
        packet_checksums[case_id] = hashlib.sha256(p_bytes).hexdigest()

        packets.append(packet)
        vault_entries.append(vault_entry)

        # Condition 1 reference run: Realistic Agnostic Committee OED on the exact 12 tasks
        rec = AgnosticCommitteeOEDBaseline().run_session(sess_obj)
        if vault_meta["family"] == "linear_gaussian_f1":
            ev = evaluate_session(rec, man_obj)
        else:
            ev = evaluate_phase2_session(rec, man_obj)
        classical_oed_pilot_evals.append(ev)

    leakage_audit = _audit_blind_leakage(packets, vault_entries)

    vault_payload = {
        "protocol_version": "2.5-frozen",
        "n_cases": len(vault_entries),
        "cases": {v["case_id"]: v for v in vault_entries},
    }
    vault_path = pilot_dir / "sealed_vault.enc"
    vault_sha256 = save_encrypted_vault(vault_path, vault_payload, vault_passphrase)

    cond1_summary = summarize_results(classical_oed_pilot_evals)
    return {
        "n_cases": len(packets),
        "active_budget": active_budget,
        "case_ids_in_shuffled_order": [p["case_id"] for p in packets],
        "packet_sha256": packet_checksums,
        "encrypted_vault_path": "results/phase2_5/blind_pilot/sealed_vault.enc",
        "encrypted_vault_sha256": vault_sha256,
        "leakage_audit": leakage_audit,
        "condition1_agnostic_oed_reference": cond1_summary,
    }


def run_phase25() -> Dict[str, Any]:
    PHASE25_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Family 3 calibration across B=2, 4, 8
    f3_curves = calibrate_family3_budgets(budgets=(2, 4, 8), n_pairs=30)

    # 2. Independent first-principles math verification for all 3 families
    f1_specs = [sp for _, sp in generate_matched_specs(30, master_seed=20261212)]
    f2_id = [sp for _, sp in generate_threshold_specs(30, identifiable=True, master_seed=20261220)]
    f2_no = [sp for _, sp in generate_threshold_specs(30, identifiable=False, master_seed=20261220)]
    f3_id = [sp for _, sp in generate_feedback_specs(30, identifiable=True, master_seed=20261230)]
    f3_no = [sp for _, sp in generate_feedback_specs(30, identifiable=False, master_seed=20261230)]

    independent_math = {
        "family1": verify_family1_independently(f1_specs),
        "family2": verify_family2_independently(f2_id, f2_no),
        "family3": verify_family3_independently(f3_id, f3_no),
    }

    # 3. Separate Stage 0 competence-gate suite
    comp_gate = build_competence_gate_suite()

    # 4. Frozen 12-task exploratory blind pilot + encrypted vault (private secret required)
    from environments.vault_crypto import resolve_operator_secret

    passphrase = resolve_operator_secret()
    blind_pilot = build_frozen_blind_pilot(vault_passphrase=passphrase, active_budget=4)

    # 5. Freeze protocol_v2_5_frozen.json
    frozen_protocol = {
        "protocol_version": "2.5-frozen",
        "status": "FROZEN_FOR_EXPLORATORY_PILOT",
        "statistical_scope_notice": (
            "The 12-task blind suite is an EXPLORATORY PILOT for workflow validation, "
            "failure-mode taxonomy verification, and subscription-based evaluation testing. "
            "It is NOT statistically conclusive for leaderboard ranking."
        ),
        "experimental_conditions": [
            {
                "id": "classical_oed",
                "description": "Realistic model-agnostic Query-by-Committee OED baseline (B=4).",
            },
            {
                "id": "frontier_passive_only",
                "description": "Frontier model with initial passive observations only (B=0).",
            },
            {
                "id": "frontier_active",
                "description": "Frontier model actively choosing B=4 bounded interventions.",
            },
            {
                "id": "frontier_oed_assisted",
                "description": "Frontier model assisted by classical OED intervention proposals (B=4).",
            },
        ],
        "competence_gate": comp_gate,
        "blind_pilot_manifest": {
            "n_cases": blind_pilot["n_cases"],
            "active_budget": blind_pilot["active_budget"],
            "case_ids": blind_pilot["case_ids_in_shuffled_order"],
            "packet_sha256": blind_pilot["packet_sha256"],
            "encrypted_vault_path": blind_pilot["encrypted_vault_path"],
            "encrypted_vault_sha256": blind_pilot["encrypted_vault_sha256"],
        },
        "deterministic_metrics": [
            "outcome_label (7-class taxonomy)",
            "held_out_interventional_nsg",
            "held_out_excess_mse",
            "identifiability_mcc",
            "eig_efficiency_ratio",
        ],
    }
    PROTOCOL_FROZEN_PATH.write_text(
        json.dumps(frozen_protocol, indent=2, sort_keys=True), encoding="utf-8"
    )

    security_and_readiness = {
        "independent_math_all_verified": all(
            v["all_verified"] for v in independent_math.values()
        ),
        "blind_leakage_audit_passed": blind_pilot["leakage_audit"]["all_leakage_checks_passed"],
        "vault_encrypted_on_disk": (PHASE25_DIR / "blind_pilot" / "sealed_vault.enc").exists(),
        "competence_gate_ready": comp_gate["n_tasks"] == 6,
        "protocol_frozen": PROTOCOL_FROZEN_PATH.exists(),
    }
    security_and_readiness["READY_FOR_BLIND_PILOT"] = all(security_and_readiness.values())

    report = {
        "f3_calibration_curves": f3_curves,
        "independent_math_verification": independent_math,
        "competence_gate": comp_gate,
        "blind_pilot": blind_pilot,
        "security_and_readiness": security_and_readiness,
    }
    with (PHASE25_DIR / "phase25_summary.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    return report


if __name__ == "__main__":
    out = run_phase25()
    print(json.dumps(out["security_and_readiness"], indent=2))
