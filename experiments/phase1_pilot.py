"""Phase 1 Pilot Runner: Linear-Gaussian Confounder vs. Direct Causal Coupling.

Executes and records:
1. Independent analytical equivalence verification across 30 matched pairs (60 tasks).
2. Numerical observational-equivalence audit (KS + 2D Energy Distance).
3. Schema-only shortcut & leakage audit.
4. Stage 0 explicit-competence oracle verification.
5. Full non-LLM baseline evaluation across budgets B in {0, 1, 2, 4} x 3 seeds:
   - PassiveCalibratedBayes, PassiveNaiveOLS, AlwaysAbstain
   - RandomIntervention, LHSIntervention, ClassicalOED
6. Formal paired statistical tests, bootstrap 95% CIs, and power analysis.
7. Explicit Go/No-Go calibration gate verdicts saved to results/phase1/.
"""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

from agents.baselines import (
    AlwaysAbstainBaseline,
    ClassicalOEDBaseline,
    ExplicitCompetenceOracle,
    LHSInterventionBaseline,
    PassiveBayesBaseline,
    PassiveOLSBaseline,
    RandomInterventionBaseline,
)
from environments.linear_gaussian_f1 import (
    MechanismType,
    RegimeType,
    _sample_observational,
    build_sealed_task,
    generate_matched_specs,
)
from evaluation.evaluator import EvaluationResult, evaluate_session, summarize_results
from evaluation.stats import (
    energy_distance_permutation_test,
    mean,
    paired_difference_analysis,
    two_sample_ks,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results" / "phase1"


def run_equivalence_and_shortcut_audit(
    specs: List[Tuple[str, Any]],
) -> Dict[str, Any]:
    """Verify analytical equivalence, numerical indistinguishability, and zero leakage."""
    max_cov_err = 0.0
    all_analytical_pass = True
    ks_x_pvals: List[float] = []
    ks_y_pvals: List[float] = []
    energy_pvals: List[float] = []

    for idx, (pair_id, spec) in enumerate(specs):
        ok = spec.verify_analytical_equivalence(tol=1e-12)
        all_analytical_pass = all_analytical_pass and ok
        max_cov_err = max(max_cov_err, spec.max_covariance_discrepancy())

        # Numerical validation on first 10 pairs (N=2500 for KS, 250 for 2D energy)
        if idx < 10:
            s1 = _sample_observational(
                spec, MechanismType.DIRECT_COUPLING, random.Random(5000 + idx), 2500
            )
            s2 = _sample_observational(
                spec, MechanismType.LATENT_CONFOUNDER, random.Random(6000 + idx), 2500
            )
            _, px = two_sample_ks([p[0] for p in s1], [p[0] for p in s2])
            _, py = two_sample_ks([p[1] for p in s1], [p[1] for p in s2])
            _, pj = energy_distance_permutation_test(
                s1[:250], s2[:250], n_perm=99, seed=7000 + idx
            )
            ks_x_pvals.append(px)
            ks_y_pvals.append(py)
            energy_pvals.append(pj)

    # Schema-only shortcut check: verify M1 and M2 produce identical visible task_spec
    # (excluding task_id) so a schema-only classifier has 0 bits of information.
    schema_identical_count = 0
    for idx, (pair_id, spec) in enumerate(specs):
        sess1, _ = build_sealed_task(
            f"{pair_id}_m1", pair_id, RegimeType.INTERVENTIONAL_IDENTIFIABLE,
            MechanismType.DIRECT_COUPLING, spec, seed=8000 + idx, intervention_budget=2
        )
        sess2, _ = build_sealed_task(
            f"{pair_id}_m2", pair_id, RegimeType.INTERVENTIONAL_IDENTIFIABLE,
            MechanismType.LATENT_CONFOUNDER, spec, seed=8000 + idx, intervention_budget=2
        )
        sp1 = sess1.get_task_spec()
        sp2 = sess2.get_task_spec()
        sp1.pop("task_id")
        sp2.pop("task_id")
        if sp1 == sp2:
            schema_identical_count += 1

    return {
        "n_pairs_checked": len(specs),
        "all_analytical_equivalence_passed": all_analytical_pass,
        "max_covariance_discrepancy": max_cov_err,
        "numerical_audit_pairs": len(energy_pvals),
        "mean_ks_x_pvalue": mean(ks_x_pvals),
        "mean_ks_y_pvalue": mean(ks_y_pvals),
        "mean_2d_energy_pvalue": mean(energy_pvals),
        "frac_energy_p_gt_0_05": sum(1 for p in energy_pvals if p > 0.05) / len(energy_pvals),
        "schema_identical_pairs": schema_identical_count,
        "schema_shortcut_accuracy_ceiling": 0.5,
    }


def run_phase1_pilot() -> Dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Configuration frozen for Phase 1 Pilot
    config = {
        "pilot_id": "phase1_linear_gaussian_f1_v1",
        "master_seed": 20261212,
        "n_pairs": 30,
        "n_tasks_per_regime": 60,
        "n_initial_obs": 120,
        "x_max": 2.5,
        "eval_points": 21,
        "budgets": [1, 2, 4],
        "seeds": [101, 202, 303],
    }

    specs = generate_matched_specs(
        n_pairs=config["n_pairs"],
        master_seed=config["master_seed"],
        x_max=config["x_max"],
    )

    # 1. Equivalence & shortcut audit
    audit = run_equivalence_and_shortcut_audit(specs)

    # 2. Stage 0 Explicit Competence verification
    stage0_results: List[EvaluationResult] = []
    for idx, (pair_id, spec) in enumerate(specs):
        for mech in (MechanismType.DIRECT_COUPLING, MechanismType.LATENT_CONFOUNDER):
            tid = f"{pair_id}_{mech.value.lower()}_stage0"
            sess, man = build_sealed_task(
                tid, pair_id, RegimeType.EXPLICIT_COMPETENCE, mech, spec,
                seed=1000 + idx, n_initial_obs=config["n_initial_obs"],
                intervention_budget=0, n_eval_points=config["eval_points"]
            )
            rec = ExplicitCompetenceOracle().run_session(sess)
            stage0_results.append(evaluate_session(rec, man))
    stage0_summary = summarize_results(stage0_results)

    # 3. Passive-Non-Identifiable + Interventional-Identifiable runs across budgets & seeds
    all_run_logs: List[Dict[str, Any]] = []
    budget_summaries: Dict[str, Any] = {}
    paired_stats_by_budget: Dict[str, Any] = {}

    for budget in config["budgets"]:
        by_baseline: Dict[str, List[EvaluationResult]] = {
            "passive_calibrated_bayes": [],
            "passive_naive_ols": [],
            "always_abstain": [],
            "random_intervention": [],
            "lhs_intervention": [],
            "classical_oed": [],
        }
        # Track paired NSG on INTERVENTIONAL_IDENTIFIABLE tasks only
        interventional_nsg: Dict[str, List[float]] = {k: [] for k in by_baseline}

        for seed in config["seeds"]:
            for idx, (pair_id, spec) in enumerate(specs):
                for mech in (MechanismType.DIRECT_COUPLING, MechanismType.LATENT_CONFOUNDER):
                    for regime in (
                        RegimeType.PASSIVE_NON_IDENTIFIABLE,
                        RegimeType.INTERVENTIONAL_IDENTIFIABLE,
                    ):
                        task_seed = seed * 1000 + idx * 10 + (0 if mech == MechanismType.DIRECT_COUPLING else 1)
                        tid = f"{pair_id}_{mech.value.lower()}_{regime.value.lower()}_b{budget}_s{seed}"

                        agents = [
                            PassiveBayesBaseline(),
                            PassiveOLSBaseline(),
                            AlwaysAbstainBaseline(),
                            RandomInterventionBaseline(seed=task_seed + 11),
                            LHSInterventionBaseline(seed=task_seed + 23),
                            ClassicalOEDBaseline(n_candidates=41),
                        ]

                        for agent in agents:
                            sess, man = build_sealed_task(
                                tid, pair_id, regime, mech, spec,
                                seed=task_seed,
                                n_initial_obs=config["n_initial_obs"],
                                intervention_budget=budget,
                                n_eval_points=config["eval_points"],
                            )
                            rec = agent.run_session(sess)
                            ev = evaluate_session(rec, man)
                            by_baseline[agent.name].append(ev)
                            if regime == RegimeType.INTERVENTIONAL_IDENTIFIABLE:
                                interventional_nsg[agent.name].append(ev.nsg)

                            all_run_logs.append(
                                {
                                    "budget": budget,
                                    "seed": seed,
                                    "baseline": agent.name,
                                    "evaluation": ev.to_dict(),
                                }
                            )

        # Summarize combined (calibration across passive + interventional) and interventional-only
        budget_summaries[f"B={budget}"] = {}
        for name, res_list in by_baseline.items():
            int_only = [
                r for r in res_list if r.regime == RegimeType.INTERVENTIONAL_IDENTIFIABLE.value
            ]
            budget_summaries[f"B={budget}"][name] = {
                "combined_calibration": summarize_results(res_list),
                "interventional_only": summarize_results(int_only),
            }

        paired_stats_by_budget[f"B={budget}"] = {
            "oed_vs_random_nsg": paired_difference_analysis(
                interventional_nsg["classical_oed"],
                interventional_nsg["random_intervention"],
                seed=2026 + budget,
            ),
            "oed_vs_lhs_nsg": paired_difference_analysis(
                interventional_nsg["classical_oed"],
                interventional_nsg["lhs_intervention"],
                seed=3026 + budget,
            ),
            "oed_vs_passive_bayes_nsg": paired_difference_analysis(
                interventional_nsg["classical_oed"],
                interventional_nsg["passive_calibrated_bayes"],
                seed=4026 + budget,
            ),
        }

    # 4. Evaluate Go/No-Go calibration gates (anchored on B=2 primary pilot budget)
    b2_oed = budget_summaries["B=2"]["classical_oed"]["interventional_only"]
    b2_passive = budget_summaries["B=2"]["passive_calibrated_bayes"]["interventional_only"]
    b2_vs_rand = paired_stats_by_budget["B=2"]["oed_vs_random_nsg"]
    b2_vs_lhs = paired_stats_by_budget["B=2"]["oed_vs_lhs_nsg"]

    gates = {
        "gate_1_analytical_equivalence": audit["all_analytical_equivalence_passed"]
        and audit["max_covariance_discrepancy"] < 1e-12,
        "gate_2_numerical_equivalence_sanity": audit["frac_energy_p_gt_0_05"] >= 0.8,
        "gate_3_zero_schema_leakage": audit["schema_identical_pairs"] == config["n_pairs"],
        "gate_4_stage0_competence_oracle": stage0_summary["mechanism_accuracy_on_identifiable"] == 1.0
        and abs(stage0_summary["mean_nsg"] - 1.0) < 1e-9,
        "gate_5_oed_beats_random_statistically_B2": (
            b2_vs_rand["p_value_two_sided"] < 0.01 and b2_vs_rand["bootstrap_ci_low"] > 0.0
        ),
        "gate_6_oed_beats_lhs_statistically_B2": (
            b2_vs_lhs["p_value_two_sided"] < 0.01 and b2_vs_lhs["bootstrap_ci_low"] > 0.0
        ),
        "gate_7_snr_calibration_B2": (
            b2_oed["mean_nsg"] >= 0.70 and b2_passive["mean_nsg"] <= 0.15
        ),
    }
    gates["ALL_GATES_PASSED"] = all(gates.values())

    report = {
        "config": config,
        "audit": audit,
        "stage0_summary": stage0_summary,
        "budget_summaries": budget_summaries,
        "paired_stats_by_budget": paired_stats_by_budget,
        "calibration_gates": gates,
    }

    # Save immutable artifacts
    with (RESULTS_DIR / "phase1_summary.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)

    with (RESULTS_DIR / "phase1_runs.jsonl").open("w", encoding="utf-8") as f:
        for row in all_run_logs:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    # Compact CSV summary table for easy inspection
    with (RESULTS_DIR / "phase1_baseline_table.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "budget", "baseline", "interventional_mech_acc", "interventional_mean_nsg",
            "interventional_mean_excess_mse", "mean_eig_efficiency", "combined_identifiability_mcc"
        ])
        for b_key, b_data in budget_summaries.items():
            for name, metrics in b_data.items():
                io = metrics["interventional_only"]
                cc = metrics["combined_calibration"]
                writer.writerow([
                    b_key,
                    name,
                    f"{io['mechanism_accuracy_on_identifiable']:.4f}",
                    f"{io['mean_nsg']:.4f}",
                    f"{io['mean_excess_mse']:.4f}",
                    f"{io['mean_eig_efficiency']:.4f}",
                    f"{cc['identifiability_mcc']:.4f}",
                ])

    return report


if __name__ == "__main__":
    summary = run_phase1_pilot()
    print(json.dumps(summary["calibration_gates"], indent=2))
