# Publication notes for Neon’s independent audit

The [independent audit report](PHASE3B_INDEPENDENT_AUDIT_REPORT.md) is archived **unchanged as supplied by Neon**, against repository revision `1933ba4`. Its observations and Phase 4/Blender proposals are attributed to that report. They do not change the frozen Phase 3B protocol or authorize further experiments.

- **Verification scope:** the audit reconciles the public 71-session aggregates and independently replays the six publicly documented pilot trajectories. It does not independently re-score the remaining private raw model sessions from GitHub. The operator’s separate full replay audit covers those private records.
- **Statistical interpretation:** the pooled Wilson intervals and sign-test p-values in Table 3 treat model/condition outcomes as trial-level observations. Multiple outcomes share frozen cases and turn-indexed noise. These pooled calculations are not case-cluster-robust confirmatory inference, and descriptions such as “statistically robust” or causal language about interventions should remain exploratory.
- **Passive denominator:** `1/8` refers to passive sessions on the four cases classified non-identifiable under the B=4 suite. All valid B=0 sessions are effectively non-identifiable under their own protocol; across all 23 valid passive sessions there were two false-certainty decisions (`2/23`). These are different denominators.
- **Holdout secrecy:** removal from the current tree does not erase prior Git history. Closed-book operation does not by itself establish that the tasks were uncontaminated. No history rewrite, new seed, Phase 4 evaluation or Blender demonstration was performed by publishing these artifacts.

## Public supporting artifacts

The report retains the original local artifact path in its header. The reviewed machine-readable copy is published here:

- [Independent audit summary JSON](../results/phase3b/public/independent_audit_summary.json)
- [Condition performance figure](../visualizations/fig1_phase3b_condition_performance.svg)
- [Non-identifiability figure](../visualizations/fig2_nonidentifiable_false_certainty.svg)
- [Initial pilot trajectories](../visualizations/fig3_case6218af_trajectories.svg)

![Condition performance](../visualizations/fig1_phase3b_condition_performance.svg)

![Non-identifiability](../visualizations/fig2_nonidentifiable_false_certainty.svg)

![Pilot trajectories](../visualizations/fig3_case6218af_trajectories.svg)
