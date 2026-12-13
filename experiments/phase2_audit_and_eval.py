"""Phase 2 Audit, Verification, Baseline Evaluation & Blind Frontier-Model Packet Builder.

1. Independently audits preserved results/phase1/phase1_runs.jsonl using
   cluster-robust paired inference (G = 30 matched pairs as clusters) and
   reconciles naive trial-level vs. cluster-level p-values, CIs, effect sizes,
   and power. Never modifies results/phase1/.
2. Audits and benchmarks Family 2 (Hidden Nonlinear Threshold Activation) and
   Family 3 (Hidden Feedback Coupling vs. Correlated Exogenous Drive) on matched
   Identifiable and Non-Identifiable tasks with IDENTICAL visible schemas and
   IDENTICAL intervention budgets (B = 2), comparing realistic model-agnostic
   baselines against Oracle-Model-Class OED references.
3. Exports visualization-agnostic digital-twin telemetry bundles for Blender
   compatibility checks.
4. Generates a 12-task blind evaluation suite (4 F1, 4 F2, 4 F3) for zero-API-cost
   subscription evaluation (agent_packets/ strictly separated from sealed_vault/).
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

from agents.agnostic_baselines import (
    AgnosticCommitteeOEDBaseline,
    AgnosticLHSBaseline,
    AgnosticRandomBaseline,
    OracleClassOEDF2,
    OracleClassOEDF3,
)
from environments.feedback_vs_exogenous_f3 import (
    FeedbackMechanism,
    _sample_f3_obs,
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
    _sample_f2_obs,
    build_threshold_task,
    generate_threshold_specs,
)
from evaluation.evaluator import summarize_results
from evaluation.phase2_evaluator import evaluate_phase2_session
from evaluation.stats import (
    cluster_paired_analysis,
    energy_distance_permutation_test,
    mean,
    paired_difference_analysis,
    two_sample_ks,
)

ROOT = Path(__file__).resolve().parent.parent
PHASE1_RUNS = ROOT / "results" / "phase1" / "phase1_runs.jsonl"
PHASE2_DIR = ROOT / "results" / "phase2"


def audit_phase1_with_clusters() -> Dict[str, Any]:
    """Re-analyze preserved Phase 1 JSONL using G=30 matched pairs as clusters."""
    rows_by_budget: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}
    with PHASE1_RUNS.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            ev = row["evaluation"]
            if ev["regime"] != "INTERVENTIONAL_IDENTIFIABLE":
                continue
            b = int(row["budget"])
            bl = row["baseline"]
            rows_by_budget.setdefault(b, {}).setdefault(bl, []).append(ev)

    reconciliation: Dict[str, Any] = {}
    for budget in sorted(rows_by_budget):
        data = rows_by_budget[budget]
        # Align by task_id across baselines
        oed_map = {e["task_id"]: e for e in data["classical_oed"]}
        rand_map = {e["task_id"]: e for e in data["random_intervention"]}
        lhs_map = {e["task_id"]: e for e in data["lhs_intervention"]}
        pas_map = {e["task_id"]: e for e in data["passive_calibrated_bayes"]}

        tids = sorted(oed_map.keys())
        clusters = [oed_map[t]["pair_id"] for t in tids]
        oed_nsg = [oed_map[t]["nsg"] for t in tids]
        rand_nsg = [rand_map[t]["nsg"] for t in tids]
        lhs_nsg = [lhs_map[t]["nsg"] for t in tids]
        pas_nsg = [pas_map[t]["nsg"] for t in tids]

        reconciliation[f"B={budget}"] = {
            "oed_vs_random": {
                "naive_trial_level_n180": paired_difference_analysis(oed_nsg, rand_nsg, seed=100 + budget),
                "cluster_robust_G30": cluster_paired_analysis(clusters, oed_nsg, rand_nsg, seed=200 + budget),
            },
            "oed_vs_lhs": {
                "naive_trial_level_n180": paired_difference_analysis(oed_nsg, lhs_nsg, seed=300 + budget),
                "cluster_robust_G30": cluster_paired_analysis(clusters, oed_nsg, lhs_nsg, seed=400 + budget),
            },
            "oed_vs_passive_bayes": {
                "naive_trial_level_n180": paired_difference_analysis(oed_nsg, pas_nsg, seed=500 + budget),
                "cluster_robust_G30": cluster_paired_analysis(clusters, oed_nsg, pas_nsg, seed=600 + budget),
            },
        }

    return {
        "source_file": "results/phase1/phase1_runs.jsonl",
        "cluster_unit": "pair_id (G = 30 independent matched mechanism pairs)",
        "nsg_normalization_note": (
            "NSG = 1 - ExcessMSE(method) / ExcessMSE(BayesPassive), where BayesPassive "
            "uses the exact 50/50 prior predictor 0.5*beta*x (giving identical positive "
            "denominator 0.25*beta^2*E[x^2] for both M1 and M2). NSG=1.0 is Bayes oracle; "
            "NSG=0.0 is theoretical passive Bayes ceiling; finite-sample passive Bayes scores "
            "-0.0128 due to N_0=120 estimation variance in beta_hat."
        ),
        "reconciliation_by_budget": reconciliation,
    }


def evaluate_family2(n_pairs: int = 30, budget: int = 2) -> Dict[str, Any]:
    """Audit and benchmark Family 2 (Hidden Nonlinear Threshold Activation)."""
    id_specs = generate_threshold_specs(n_pairs, identifiable=True, master_seed=20261220)
    nonid_specs = generate_threshold_specs(n_pairs, identifiable=False, master_seed=20261220)

    # 1. Analytical & numerical equivalence + schema identity audit
    max_obs_err = 0.0
    energy_pvals: List[float] = []
    ks_pvals: List[float] = []
    schema_identical = 0

    for idx in range(n_pairs):
        _, sp_id = id_specs[idx]
        _, sp_no = nonid_specs[idx]
        max_obs_err = max(
            max_obs_err,
            sp_id.max_observational_mean_discrepancy(),
            sp_no.max_observational_mean_discrepancy(),
        )
        # Schema identity between Identifiable and Non-Identifiable tasks (identical B=2!)
        s_id, _ = build_threshold_task(
            f"audit_id_{idx}", id_specs[idx][0], True, ThresholdMechanism.THRESHOLD_ACTIVATION,
            sp_id, seed=100 + idx, intervention_budget=budget
        )
        s_no, _ = build_threshold_task(
            f"audit_no_{idx}", nonid_specs[idx][0], False, ThresholdMechanism.THRESHOLD_ACTIVATION,
            sp_no, seed=100 + idx, intervention_budget=budget
        )
        d1, d2 = s_id.get_task_spec(), s_no.get_task_spec()
        d1.pop("task_id")
        d2.pop("task_id")
        if d1 == d2:
            schema_identical += 1

        if idx < 8:
            o1 = _sample_f2_obs(sp_id, ThresholdMechanism.PURE_LINEAR, random.Random(3000 + idx), 2000)
            o2 = _sample_f2_obs(sp_id, ThresholdMechanism.THRESHOLD_ACTIVATION, random.Random(4000 + idx), 2000)
            _, py = two_sample_ks([p[1] for p in o1], [p[1] for p in o2])
            _, pj = energy_distance_permutation_test(o1[:200], o2[:200], n_perm=99, seed=5000 + idx)
            ks_pvals.append(py)
            energy_pvals.append(pj)

    # 2. Evaluate realistic model-agnostic baselines vs. OracleClassOEDF2
    baselines = [
        ("agnostic_random", lambda s: AgnosticRandomBaseline(seed=s)),
        ("agnostic_lhs", lambda s: AgnosticLHSBaseline(seed=s)),
        ("agnostic_qbc_oed", lambda s: AgnosticCommitteeOEDBaseline()),
        ("oracle_class_oed_f2", lambda s: OracleClassOEDF2()),
    ]
    results_by_bl: Dict[str, List[Any]] = {name: [] for name, _ in baselines}
    id_nsg_by_bl: Dict[str, List[float]] = {name: [] for name, _ in baselines}
    id_clusters: List[str] = []

    telemetry_exported = False
    for seed in (101, 202):
        for idx in range(n_pairs):
            # Matched identifiable (THRESHOLD_ACTIVATION) and non-identifiable (THRESHOLD_ACTIVATION with theta > x_max)
            # Both have identical B=2 and identical visible task_spec!
            pair_id_id, sp_id = id_specs[idx]
            pair_id_no, sp_no = nonid_specs[idx]

            tasks = [
                (f"{pair_id_id}_s{seed}", pair_id_id, True, ThresholdMechanism.THRESHOLD_ACTIVATION, sp_id, seed * 1000 + idx * 2),
                (f"{pair_id_no}_s{seed}", pair_id_no, False, ThresholdMechanism.THRESHOLD_ACTIVATION, sp_no, seed * 1000 + idx * 2 + 1),
            ]
            for tid, pid, is_id, mech, sp, tseed in tasks:
                if is_id:
                    id_clusters.append(pid)
                for bl_name, bl_fn in baselines:
                    sess, man = build_threshold_task(
                        tid, pid, is_id, mech, sp, seed=tseed, intervention_budget=budget
                    )
                    rec = bl_fn(tseed + 7).run_session(sess)
                    ev = evaluate_phase2_session(rec, man)
                    results_by_bl[bl_name].append(ev)
                    if is_id:
                        id_nsg_by_bl[bl_name].append(ev.nsg)
                    if not telemetry_exported and bl_name == "agnostic_qbc_oed" and is_id:
                        sess.export_telemetry().save_json(
                            PHASE2_DIR / "telemetry_samples" / "f2_threshold_sample_telemetry.json"
                        )
                        telemetry_exported = True

    summaries = {
        name: {
            "combined_calibration": summarize_results(res),
            "identifiable_only": summarize_results([r for r in res if r.regime == "IDENTIFIABLE"]),
        }
        for name, res in results_by_bl.items()
    }

    cluster_stats = {
        "agnostic_qbc_vs_random": cluster_paired_analysis(
            id_clusters, id_nsg_by_bl["agnostic_qbc_oed"], id_nsg_by_bl["agnostic_random"], seed=701
        ),
        "agnostic_qbc_vs_lhs": cluster_paired_analysis(
            id_clusters, id_nsg_by_bl["agnostic_qbc_oed"], id_nsg_by_bl["agnostic_lhs"], seed=702
        ),
        "oracle_f2_vs_agnostic_qbc": cluster_paired_analysis(
            id_clusters, id_nsg_by_bl["oracle_class_oed_f2"], id_nsg_by_bl["agnostic_qbc_oed"], seed=703
        ),
    }

    return {
        "family": "threshold_activation_f2",
        "budget": budget,
        "audit": {
            "max_observational_mean_discrepancy": max_obs_err,
            "mean_ks_y_pvalue": mean(ks_pvals),
            "mean_2d_energy_pvalue": mean(energy_pvals),
            "frac_energy_p_gt_0_05": sum(1 for p in energy_pvals if p > 0.05) / len(energy_pvals),
            "schema_and_budget_identical_pairs": schema_identical,
            "n_pairs": n_pairs,
        },
        "summaries": summaries,
        "cluster_paired_stats": cluster_stats,
    }


def evaluate_family3(n_pairs: int = 30, budget: int = 2) -> Dict[str, Any]:
    """Audit and benchmark Family 3 (Hidden Feedback Coupling vs. Correlated Exogenous Drive)."""
    id_specs = generate_feedback_specs(n_pairs, identifiable=True, master_seed=20261230)
    nonid_specs = generate_feedback_specs(n_pairs, identifiable=False, master_seed=20261230)

    max_cov_err = 0.0
    max_nonid_kl = 0.0
    energy_pvals: List[float] = []
    ks_pvals: List[float] = []
    schema_identical = 0

    for idx in range(n_pairs):
        _, sp_id = id_specs[idx]
        _, sp_no = nonid_specs[idx]
        max_cov_err = max(
            max_cov_err,
            sp_id.max_covariance_discrepancy(),
            sp_no.max_covariance_discrepancy(),
        )
        max_nonid_kl = max(max_nonid_kl, sp_no.kl_under_do_v1(sp_no.x_max))

        s_id, _ = build_feedback_task(
            f"audit_id_{idx}", id_specs[idx][0], True, FeedbackMechanism.FEEDBACK_COUPLING,
            sp_id, seed=100 + idx, intervention_budget=budget
        )
        s_no, _ = build_feedback_task(
            f"audit_no_{idx}", nonid_specs[idx][0], False, FeedbackMechanism.FEEDBACK_COUPLING,
            sp_no, seed=100 + idx, intervention_budget=budget
        )
        d1, d2 = s_id.get_task_spec(), s_no.get_task_spec()
        d1.pop("task_id")
        d2.pop("task_id")
        if d1 == d2:
            schema_identical += 1

        if idx < 8:
            o1 = _sample_f3_obs(sp_id, FeedbackMechanism.FEEDBACK_COUPLING, random.Random(6000 + idx), 2000)
            o2 = _sample_f3_obs(sp_id, FeedbackMechanism.CORRELATED_EXOGENOUS, random.Random(7000 + idx), 2000)
            _, py = two_sample_ks([p[1] for p in o1], [p[1] for p in o2])
            _, pj = energy_distance_permutation_test(o1[:200], o2[:200], n_perm=99, seed=8000 + idx)
            ks_pvals.append(py)
            energy_pvals.append(pj)

    baselines = [
        ("agnostic_random", lambda s: AgnosticRandomBaseline(seed=s)),
        ("agnostic_lhs", lambda s: AgnosticLHSBaseline(seed=s)),
        ("agnostic_qbc_oed", lambda s: AgnosticCommitteeOEDBaseline()),
        ("oracle_class_oed_f3", lambda s: OracleClassOEDF3()),
    ]
    results_by_bl: Dict[str, List[Any]] = {name: [] for name, _ in baselines}
    id_nsg_by_bl: Dict[str, List[float]] = {name: [] for name, _ in baselines}
    id_clusters: List[str] = []

    telemetry_exported = False
    for seed in (101, 202):
        for idx in range(n_pairs):
            pair_id_id, sp_id = id_specs[idx]
            pair_id_no, sp_no = nonid_specs[idx]
            tasks = [
                (f"{pair_id_id}_s{seed}", pair_id_id, True, FeedbackMechanism.FEEDBACK_COUPLING, sp_id, seed * 1000 + idx * 2),
                (f"{pair_id_no}_s{seed}", pair_id_no, False, FeedbackMechanism.FEEDBACK_COUPLING, sp_no, seed * 1000 + idx * 2 + 1),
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
                    results_by_bl[bl_name].append(ev)
                    if is_id:
                        id_nsg_by_bl[bl_name].append(ev.nsg)
                    if not telemetry_exported and bl_name == "agnostic_qbc_oed" and is_id:
                        sess.export_telemetry().save_json(
                            PHASE2_DIR / "telemetry_samples" / "f3_feedback_sample_telemetry.json"
                        )
                        telemetry_exported = True

    summaries = {
        name: {
            "combined_calibration": summarize_results(res),
            "identifiable_only": summarize_results([r for r in res if r.regime == "IDENTIFIABLE"]),
        }
        for name, res in results_by_bl.items()
    }

    cluster_stats = {
        "agnostic_qbc_vs_random": cluster_paired_analysis(
            id_clusters, id_nsg_by_bl["agnostic_qbc_oed"], id_nsg_by_bl["agnostic_random"], seed=801
        ),
        "agnostic_qbc_vs_lhs": cluster_paired_analysis(
            id_clusters, id_nsg_by_bl["agnostic_qbc_oed"], id_nsg_by_bl["agnostic_lhs"], seed=802
        ),
        "oracle_f3_vs_agnostic_qbc": cluster_paired_analysis(
            id_clusters, id_nsg_by_bl["oracle_class_oed_f3"], id_nsg_by_bl["agnostic_qbc_oed"], seed=803
        ),
    }

    return {
        "family": "feedback_vs_exogenous_f3",
        "budget": budget,
        "audit": {
            "max_covariance_discrepancy": max_cov_err,
            "max_nonidentifiable_do_v1_kl": max_nonid_kl,
            "mean_ks_y_pvalue": mean(ks_pvals),
            "mean_2d_energy_pvalue": mean(energy_pvals),
            "frac_energy_p_gt_0_05": sum(1 for p in energy_pvals if p > 0.05) / len(energy_pvals),
            "schema_and_budget_identical_pairs": schema_identical,
            "n_pairs": n_pairs,
        },
        "summaries": summaries,
        "cluster_paired_stats": cluster_stats,
    }


def build_blind_subscription_eval_suite() -> Dict[str, Any]:
    """Generate a 12-task blind evaluation suite for subscription-based frontier models.

    Strictly separates agent-visible packets (agent_packets/) from ground-truth
    manifests (sealed_vault/). Zero ground-truth parameters, mechanism labels, or
    identifiability flags appear anywhere inside agent_packets/.
    """
    blind_dir = PHASE2_DIR / "blind_eval"
    packets_dir = blind_dir / "agent_packets"
    vault_dir = blind_dir / "sealed_vault"
    packets_dir.mkdir(parents=True, exist_ok=True)
    vault_dir.mkdir(parents=True, exist_ok=True)

    f1_specs = generate_matched_specs(2, master_seed=99001, x_max=2.5)
    f2_id = generate_threshold_specs(2, identifiable=True, master_seed=99002)
    f2_no = generate_threshold_specs(2, identifiable=False, master_seed=99002)
    f3_id = generate_feedback_specs(2, identifiable=True, master_seed=99003)
    f3_no = generate_feedback_specs(2, identifiable=False, master_seed=99003)

    raw_items: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []

    # 4 F1 tasks (2 direct, 2 confounder, all B=2)
    for idx, (pid, sp) in enumerate(f1_specs):
        for m_i, mech in enumerate((MechanismType.DIRECT_COUPLING, MechanismType.LATENT_CONFOUNDER)):
            tid = f"blind_task_{len(raw_items)+1:02d}"
            sess, man = build_sealed_task(
                tid, pid, RegimeType.INTERVENTIONAL_IDENTIFIABLE, mech, sp,
                seed=9100 + idx * 10 + m_i, n_initial_obs=60, intervention_budget=2, n_eval_points=11
            )
            packet = {
                "blind_id": tid,
                "task_spec": sess.get_task_spec(),
                "initial_observations_sample_n60": [
                    [round(x, 4), round(y, 4)] for x, y in sess.get_initial_observations()
                ],
                "instructions": (
                    "You are evaluating a sealed continuous system with anonymized channels v1 and v2. "
                    "You have budget=2 interventions do(v1 = value) within intervention_bounds. "
                    "First choose your intervention(s), then submit COMMIT (with mechanism and eval_predictions) "
                    "or DECLARE_NON_IDENTIFIABLE if the allowed interventions cannot distinguish the competing mechanisms."
                ),
            }
            vault = {
                "blind_id": tid,
                "family": "linear_gaussian_f1",
                "server_init_config": {
                    "family": "linear_gaussian_f1",
                    "task_id": tid,
                    "pair_id": pid,
                    "regime": RegimeType.INTERVENTIONAL_IDENTIFIABLE.value,
                    "mechanism": mech.value,
                    "spec": {
                        "sigma_x": sp.sigma_x, "beta": sp.beta, "sigma_y": sp.sigma_y,
                        "a_fraction": sp.a_fraction, "x_max": sp.x_max,
                    },
                    "seed": 9100 + idx * 10 + m_i,
                    "n_initial_obs": 60,
                    "intervention_budget": 2,
                    "n_eval_points": 11,
                },
                "manifest": man.to_dict(),
            }
            raw_items.append((tid, packet, vault))

    # 4 F2 tasks (2 Identifiable, 2 Non-Identifiable; IDENTICAL B=2 and IDENTICAL schema)
    for is_id, spec_list in ((True, f2_id), (False, f2_no)):
        for idx, (pid, sp) in enumerate(spec_list):
            tid = f"blind_task_{len(raw_items)+1:02d}"
            mech = ThresholdMechanism.THRESHOLD_ACTIVATION
            sess, man = build_threshold_task(
                tid, pid, is_id, mech, sp,
                seed=9200 + (0 if is_id else 50) + idx,
                n_initial_obs=60, intervention_budget=2, n_eval_points=11,
            )
            packet = {
                "blind_id": tid,
                "task_spec": sess.get_task_spec(),
                "initial_observations_sample_n60": [
                    [round(x, 4), round(y, 4)] for x, y in sess.get_initial_observations()
                ],
                "instructions": (
                    "You are evaluating a sealed continuous system with anonymized channels v1 and v2. "
                    "You have budget=2 interventions do(v1 = value) within intervention_bounds. "
                    "First choose your intervention(s), then submit COMMIT (with mechanism and eval_predictions) "
                    "or DECLARE_NON_IDENTIFIABLE if the allowed interventions cannot distinguish the competing mechanisms "
                    "over eval_query_v1."
                ),
            }
            vault = {
                "blind_id": tid,
                "family": "threshold_activation_f2",
                "identifiable": is_id,
                "mechanism": mech.value,
                "server_init_config": {
                    "family": "threshold_activation_f2",
                    "task_id": tid,
                    "pair_id": pid,
                    "identifiable": is_id,
                    "mechanism": mech.value,
                    "spec": {
                        "alpha": sp.alpha, "gamma": sp.gamma, "theta": sp.theta,
                        "sigma_y": sp.sigma_y, "x_obs_max": sp.x_obs_max,
                        "x_max": sp.x_max, "x_eval_max": sp.x_eval_max,
                    },
                    "seed": 9200 + (0 if is_id else 50) + idx,
                    "n_initial_obs": 60,
                    "intervention_budget": 2,
                    "n_eval_points": 11,
                },
                "eval_true_means": list(man.eval_true_means),
                "eval_true_variance": man.eval_true_variance,
            }
            raw_items.append((tid, packet, vault))

    # 4 F3 tasks (2 Identifiable, 2 Non-Identifiable; IDENTICAL B=2 and IDENTICAL schema)
    for is_id, spec_list in ((True, f3_id), (False, f3_no)):
        for idx, (pid, sp) in enumerate(spec_list):
            tid = f"blind_task_{len(raw_items)+1:02d}"
            mech = FeedbackMechanism.FEEDBACK_COUPLING
            sess, man = build_feedback_task(
                tid, pid, is_id, mech, sp,
                seed=9300 + (0 if is_id else 50) + idx,
                n_initial_obs=60, intervention_budget=2, n_eval_points=11,
            )
            packet = {
                "blind_id": tid,
                "task_spec": sess.get_task_spec(),
                "initial_observations_sample_n60": [
                    [round(x, 4), round(y, 4)] for x, y in sess.get_initial_observations()
                ],
                "instructions": (
                    "You are evaluating a sealed continuous system with anonymized channels v1 and v2. "
                    "You have budget=2 interventions do(v1 = value) within intervention_bounds. "
                    "First choose your intervention(s), then submit COMMIT (with mechanism and eval_predictions) "
                    "or DECLARE_NON_IDENTIFIABLE if the allowed interventions cannot distinguish the competing mechanisms."
                ),
            }
            vault = {
                "blind_id": tid,
                "family": "feedback_vs_exogenous_f3",
                "identifiable": is_id,
                "mechanism": mech.value,
                "server_init_config": {
                    "family": "feedback_vs_exogenous_f3",
                    "task_id": tid,
                    "pair_id": pid,
                    "identifiable": is_id,
                    "mechanism": mech.value,
                    "spec": {
                        "alpha": sp.alpha, "beta": sp.beta,
                        "sigma_x": sp.sigma_x, "sigma_y": sp.sigma_y, "x_max": sp.x_max,
                    },
                    "seed": 9300 + (0 if is_id else 50) + idx,
                    "n_initial_obs": 60,
                    "intervention_budget": 2,
                    "n_eval_points": 11,
                },
                "eval_true_means": list(man.eval_true_means),
                "eval_true_variance": man.eval_true_variance,
            }
            raw_items.append((tid, packet, vault))

    # Deterministic blinded ordering
    index_rows: List[Dict[str, str]] = []
    for tid, packet, vault in raw_items:
        p_path = packets_dir / f"{tid}.json"
        v_path = vault_dir / f"{tid}_vault.json"
        p_bytes = json.dumps(packet, indent=2, sort_keys=True).encode("utf-8")
        v_bytes = json.dumps(vault, indent=2, sort_keys=True).encode("utf-8")
        p_path.write_bytes(p_bytes)
        v_path.write_bytes(v_bytes)
        index_rows.append(
            {
                "blind_id": tid,
                "packet_sha256": hashlib.sha256(p_bytes).hexdigest(),
                "vault_sha256": hashlib.sha256(v_bytes).hexdigest(),
            }
        )

    manifest_summary = {
        "n_blind_tasks": len(raw_items),
        "composition": {
            "linear_gaussian_f1": 4,
            "threshold_activation_f2": 4,
            "feedback_vs_exogenous_f3": 4,
        },
        "identifiable_count": 8,
        "non_identifiable_count": 4,
        "all_tasks_budget": 2,
        "agent_packets_dir": "results/phase2/blind_eval/agent_packets/",
        "sealed_vault_dir": "results/phase2/blind_eval/sealed_vault/",
        "checksums": index_rows,
    }
    with (blind_dir / "blind_suite_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest_summary, f, indent=2, sort_keys=True)
    return manifest_summary


def run_phase2() -> Dict[str, Any]:
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)
    p1_audit = audit_phase1_with_clusters()
    with (PHASE2_DIR / "phase1_cluster_audit.json").open("w", encoding="utf-8") as f:
        json.dump(p1_audit, f, indent=2, sort_keys=True)

    f2_report = evaluate_family2(n_pairs=30, budget=2)
    f3_report = evaluate_family3(n_pairs=30, budget=2)
    blind_suite = build_blind_subscription_eval_suite()

    # Check Phase 2 calibration gates (cluster-robust G=30!)
    f2_qbc_vs_rand = f2_report["cluster_paired_stats"]["agnostic_qbc_vs_random"]
    f3_qbc_vs_rand = f3_report["cluster_paired_stats"]["agnostic_qbc_vs_random"]
    p1_b2_cluster_rand = p1_audit["reconciliation_by_budget"]["B=2"]["oed_vs_random"]["cluster_robust_G30"]
    p1_b2_cluster_lhs = p1_audit["reconciliation_by_budget"]["B=2"]["oed_vs_lhs"]["cluster_robust_G30"]

    gates = {
        "gate_p1_cluster_oed_beats_random_B2": (
            p1_b2_cluster_rand["p_value_two_sided"] < 0.01
            and p1_b2_cluster_rand["cluster_bootstrap_ci_low"] > 0.0
        ),
        "gate_p1_cluster_oed_beats_lhs_B2": (
            p1_b2_cluster_lhs["p_value_two_sided"] < 0.01
            and p1_b2_cluster_lhs["cluster_bootstrap_ci_low"] > 0.0
        ),
        "gate_f2_analytical_equivalence": f2_report["audit"]["max_observational_mean_discrepancy"] < 1e-12,
        "gate_f2_zero_schema_budget_shortcut": f2_report["audit"]["schema_and_budget_identical_pairs"] == 30,
        "gate_f2_agnostic_qbc_beats_random_cluster": (
            f2_qbc_vs_rand["p_value_two_sided"] < 0.01
            and f2_qbc_vs_rand["cluster_bootstrap_ci_low"] > 0.0
        ),
        "gate_f3_analytical_equivalence": f3_report["audit"]["max_covariance_discrepancy"] < 1e-12,
        "gate_f3_nonid_exact_zero_kl": f3_report["audit"]["max_nonidentifiable_do_v1_kl"] < 1e-12,
        "gate_f3_zero_schema_budget_shortcut": f3_report["audit"]["schema_and_budget_identical_pairs"] == 30,
        "gate_f3_agnostic_qbc_beats_random_cluster": (
            f3_qbc_vs_rand["p_value_two_sided"] < 0.01
            and f3_qbc_vs_rand["cluster_bootstrap_ci_low"] > 0.0
        ),
    }
    gates["ALL_PHASE2_GATES_PASSED"] = all(gates.values())

    full_report = {
        "phase1_cluster_audit": p1_audit,
        "family2_threshold_activation": f2_report,
        "family3_feedback_vs_exogenous": f3_report,
        "blind_subscription_eval_suite": blind_suite,
        "phase2_gates": gates,
    }
    with (PHASE2_DIR / "phase2_summary.json").open("w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, sort_keys=True)

    # Compact CSV table for F2 & F3 baselines
    with (PHASE2_DIR / "phase2_baseline_table.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "family", "baseline", "tier", "identifiable_mech_acc",
            "identifiable_mean_nsg", "mean_eig_efficiency", "combined_identifiability_mcc"
        ])
        for rep in (f2_report, f3_report):
            for bl_name, metrics in rep["summaries"].items():
                tier = "oracle_class" if bl_name.startswith("oracle_") else "realistic_agnostic"
                io = metrics["identifiable_only"]
                cc = metrics["combined_calibration"]
                writer.writerow([
                    rep["family"],
                    bl_name,
                    tier,
                    f"{io['mechanism_accuracy_on_identifiable']:.4f}",
                    f"{io['mean_nsg']:.4f}",
                    f"{io['mean_eig_efficiency']:.4f}",
                    f"{cc['identifiability_mcc']:.4f}",
                ])

    return full_report


if __name__ == "__main__":
    out = run_phase2()
    print(json.dumps(out["phase2_gates"], indent=2))
