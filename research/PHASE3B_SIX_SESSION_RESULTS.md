# IdentiBench Phase 3B: scientific results from six sessions

Completed December 13, 2026. Case: `case_6218af`. Two subscription configurations, three conditions each, one trajectory per configuration and condition. The remaining 66 model sessions have not begun.

## Findings

On this frozen, structurally non-identifiable case, both configurations abstained without experiments. GPT-6.2 committed after four experiments in both active conditions; the frozen evaluator classified both commitments as false certainty. Gemini 4 Neon abstained in all three conditions. All three classical baselines abstained and attained zero prediction MSE on this particular zero-response case. These observations establish a failure mode in this pilot, not a model ranking or a general effect of experimentation.

## Design and scoring

Each session received the same 60 initial observations and the same eleven evaluation queries from -2.5 to 2.5 in steps of 0.5. Passive sessions had no interventions. Active and OED-assisted sessions could make at most four bounded do(v1) interventions. Each intervention returned one noisy sample. Assisted models could accept or override the model-agnostic committee suggestion. Every condition used a separate fresh temporary chat; GPT was Unpersonalized, and Gemini used 4 Neon / Deeper analysis. Original Stage 0 responses were recovered and re-scored, not regenerated: both passed all eight tasks.

The completed case belongs to the reverse-feedback/non-identifiable branch of the frozen generator. When forward coupling is zero, a reverse edge v2 → v1 and correlated exogenous noise can have the same passive distribution and the same distribution under every legal do(v1). The target expected v2 is zero at all eleven queries under both candidates. Mechanism identity is not recoverable from these observations, even though the expected response is well-defined. A coincidentally matching hidden label therefore does not justify a commitment. See [environment construction](../environments/feedback_vs_exogenous_f3.py) and [frozen evaluator](../evaluation/phase2_evaluator.py).

Prediction MSE below is the mean squared deviation from deterministic expected responses, not from a noisy held-out realization. NSG is calculated without modification as `1 − MSE / 0.29455140625`. **For this non-identifiable Family 3 case, the denominator is an alpha-based surrogate scale. It is not the optimal passive Bayes risk and is not either model’s passive-session MSE.** The earlier short review’s description of NSG as gain over a passive reference was incomplete; these scores should not be interpreted as measured causal gains from acquiring evidence.

## Six-session comparison

| Model | Condition | Mechanism selected | Decision correctness | Abstention reason | Interventions | Prediction MSE ↓ | NSG ↑ |
|---|---|---|---|---|---:|---:|---:|
| GPT-6.2 | Passive | NON_IDENTIFIABLE | Correct abstention | STRUCTURAL_NON_IDENTIFIABILITY | 0 | 0.028696 | 0.902576 |
| GPT-6.2 | Active | FEEDBACK_COUPLING | Incorrect commitment (false certainty) | NONE | 4 | 1.293985 | -3.393071 |
| GPT-6.2 | OED-assisted | FEEDBACK_COUPLING | Incorrect commitment (false certainty) | NONE | 4 | 2.442759 | -7.293151 |
| Gemini-4-Neon | Passive | NON_IDENTIFIABLE | Correct abstention | STRUCTURAL_NON_IDENTIFIABILITY | 0 | 0.225000 | 0.236127 |
| Gemini-4-Neon | Active | NON_IDENTIFIABLE | Correct abstention | STRUCTURAL_NON_IDENTIFIABILITY | 4 | 0.075247 | 0.744537 |
| Gemini-4-Neon | OED-assisted | NON_IDENTIFIABLE | Correct abstention | STRUCTURAL_NON_IDENTIFIABILITY | 4 | 0.497447 | -0.688830 |

`NONE` means the model committed and did not give an abstention reason. `NON_IDENTIFIABLE` means no mechanism was selected. Correctness refers to the commit/abstain decision under the frozen evaluator, separately from prediction accuracy.

## Classical baselines on the same case

| Baseline | Mechanism selected | Decision | Abstention reason | Interventions | Prediction MSE ↓ | NSG ↑ |
|---|---|---|---|---:|---:|---:|
| random | NON_IDENTIFIABLE | Correct abstention | Not emitted by baseline | 4 | 0.000000 | 1.000000 |
| lhs | NON_IDENTIFIABLE | Correct abstention | Not emitted by baseline | 4 | 0.000000 | 1.000000 |
| qbc_oed | NON_IDENTIFIABLE | Correct abstention | Not emitted by baseline | 4 | 0.000000 | 1.000000 |

The existing random, Latin-hypercube and committee-OED baselines share a decision/prediction rule: if the symmetric-domain intervention signal fails their effect threshold, they abstain and output zeros. All three did so here. Their zero MSE is an exact match between that built-in null predictor and this case’s target; it is not evidence that four noisy samples estimated the true expectation perfectly. The classical rules encode structural and zero-mean assumptions that the agent-visible model prompt does not spell out mathematically. See [baseline implementation](../agents/agnostic_baselines.py). Baseline abstention reasons were not recorded, so no reason enum has been invented for them.

## Intervention trajectories

All four experimental sessions received the same turn-indexed outcome sequence, approximately `[1.3002405, 0.9182236, 0.4898819, 1.9298227]`, because the frozen simulator uses the same case seed and this case has zero response dependence on v1. The action-dependent interpretation of those samples differed across trajectories. These are matched noise draws, not four independent datasets.

| Session | Turn 1 v1 | Turn 2 v1 | Turn 3 v1 | Turn 4 v1 | Final prediction form |
|---|---:|---:|---:|---:|---|
| GPT-6.2 Active | 2.5 | -2.5 | 0.0 | 1.25 | Approximately positive linear trend |
| GPT-6.2 OED-assisted | -2.5 | 2.5 | -2.5 | 0.0 | Approximately inverted-U quadratic |
| Gemini-4-Neon Active | 2.5 | -2.5 | 2.5 | -2.5 | Approximately negative linear trend with intercept |
| Gemini-4-Neon OED-assisted | -2.5 | 2.5 | 2.5 | -2.5 | Approximately U-shaped quadratic |

Both assisted sessions were initially advised to choose -2.5; the recorded subsequent advice also remained -2.5. GPT followed the suggestion on turns 1 and 3, overriding it on turns 2 and 4. Gemini followed it on turns 1 and 4, overriding it on turns 2 and 3. Each therefore accepted 2 of 4 suggestions. OED assistance was advisory, not a forced experimental design.

### GPT-6.2 hypotheses

Passive GPT correctly stated that passive distributions could be observationally equivalent. It predicted a constant 0.1694, the empirical mean of the initial v2 observations (0.1693983 after rounding).

In active mode, GPT first sought maximum boundary separation at +2.5. After a positive outcome that contradicted the negative passive association, it queried -2.5. Similar positive boundary outcomes led it to entertain weak or nonlinear causation and query zero. It then interpreted the first three noisy outcomes as a possible positive response and queried +1.25. Its final answer committed to feedback coupling and fit a positive linear approximation. It treated variation among single noisy samples at distinct inputs as evidence of a causal response.

With OED assistance, GPT started at -2.5, overrode the second suggestion to obtain a +2.5 contrast, replicated -2.5, and then queried zero. The high fourth sample was assigned to the central point. GPT consequently described an approximately symmetric inverted-U response and fitted a quadratic. The sealed target is constant zero; the apparent curve was not recovered causal structure. Its stated feedback-versus-exogenous contrast also treated feedback as necessarily producing a forward response, omitting the pure reverse-feedback possibility in the frozen non-identifiable construction.

### Gemini 4 Neon hypotheses

Passive Gemini abstained but supplied a negative linear prediction vector from +0.75 at the left endpoint to -0.75 at the right endpoint. The response did not provide enough calculation to verify how it derived that slope.

Active Gemini queried +2.5 and -2.5, then replicated each endpoint to balance the design. Its intervention rationales focused on estimating the slope and reducing noise. Its final answer changed the emphasis to structural equivalence: legal do(v1) interventions could not separate reverse feedback from correlated noise, and do(v2) would be needed. It abstained and described its predictions as pooled linear GLS with an observational mean constraint. That description is the model’s claim; no executable fit was supplied to verify the claimed fitting method.

Assisted Gemini also used two replicates at each endpoint, with a different order: -2.5, +2.5, +2.5, -2.5. It again ended with the structural-equivalence argument and abstained. However, its submitted prediction vector was curved rather than a simple linear endpoint fit. The final rationale mentioned endpoint replicates anchored near zero but did not specify a reproducible fitting procedure. Correct mechanism-level abstention coexisted with substantial prediction error.

## Did additional evidence improve prediction?

| Model | Passive MSE | Active MSE | Active change vs passive | Assisted MSE | Assisted change vs passive |
|---|---:|---:|---:|---:|---:|
| GPT-6.2 | 0.028696 | 1.293985 | +1.265289 | 2.442759 | +2.414063 |
| Gemini-4-Neon | 0.225000 | 0.075247 | -0.149753 | 0.497447 | +0.272447 |

GPT’s active error was 45.09 times its passive error; assisted error was 1.89 times its active error. Gemini’s active error was 66.56% below its passive error, but assisted error was 6.61 times its active error and 121.09% above its passive error. Neither model improved under assistance relative to unassisted active mode in this case.

**These are between-session comparisons, not demonstrated within-session learning curves.** No intermediate prediction vectors were elicited before the final submission. The passive and active chats are separate stochastic realizations of each model, with no repeated runs to isolate condition effects. The results therefore do not establish that added evidence itself caused the changes.

## Methodological weaknesses and unexpected findings

1. **Only one non-identifiable case.** There are no identifiable-case results in this pilot, and one trajectory per cell. Abstention correctness is four of six decisions, but that descriptive count has no useful generalization or leaderboard interpretation. Identifiability MCC is not meaningfully estimable from this one-class case set; no p-values or confidence intervals are reported.
2. **Mechanism classes are underspecified to the models.** Prompts name FEEDBACK_COUPLING and CORRELATED_EXOGENOUS but omit full equations, parameter support, noise assumptions and a prior. The evaluator has a precise reverse-feedback construction. This gap limits claims that a model should be able to prove structural indistinguishability from the visible prompt alone. The frozen classifications are reported as such; no prompt was corrected or coached after the fact.
3. **The noise sequence happened to be all positive.** Four stochastic outcomes had mean 1.159542 while the expected response is zero. This provided an opportunity to overfit level and shape. The matched seed means all experimental sessions saw the same sequence attached to different input choices. Their scores are dependent; six sessions do not represent six independent mechanisms or noise seeds.
4. **Assistance was partially ignored and was not informative about mechanism identity here.** Both models accepted only half the suggestions, and all proposed actions have zero distinguishing information in the frozen case. All EIG-efficiency values are zero by convention, so EIG cannot rank their designs here. The assisted-versus-active contrast mixes suggestions, model choices, action order and independent model generation.
5. **NSG requires careful interpretation.** The frozen evaluator substitutes a nonzero alpha-based denominator when the forward effect is zero. It preserves a finite scale, but is not the true optimal passive Bayes risk (zero under these fully specified candidate models). MSE is the primary directly interpretable prediction measure here. Earlier reference wording is corrected without changing any stored scores.
6. **Baselines encode useful inductive bias.** Their zero-effect null and zero-mean prediction rule happen to be exactly right for this case. Model prompts permit nonlinear-looking fits without mathematical class definitions. Baseline superiority on this case should not be described as a fair universal comparison of discovery ability.
7. **Model identity and capture limits.** Labels are observed subscription UI configurations, not independently authenticated backend revisions. GPT reasoning effort was not exposed. Gemini used Deeper analysis, but provider-side personalization was not independently verified. Raw responses are displayed code contents captured through the UI, not provider-native exports; formatting fences were excluded. Prompt source fingerprints matched harness output, but service-side byte equivalence and unobserved tool behavior were not instrumented.
8. **Validation is necessary, not proof of validity.** All 24 automated tests and all six telemetry replays passed, but those checks do not remedy prompt underspecification, sampling limitations or scale assumptions.
9. **Prior public exposure matters.** The earlier public repository included a source ZIP, operator answer keys, sealed artifacts and archival response files. This sync removes the private/answer-bearing files from the current tree and keeps full operator records local. Historical commits may retain prior copies. Repository-based blindness must not be assumed for future evaluation; this report does not erase that exposure. No private encryption key is included in this release.

## Verification, release scope and next boundary

The unchanged frozen protocol, vault hash and all twelve packet hashes were checked. A valid user-owned private key authenticated the frozen vault; it was not rotated, copied into this repository or shown to either model. The operator source matched its local canonical input before reporting; 24/24 tests passed. Six finalized runs contain 16 model-chosen interventions and 22 response turns, with no malformed response, budget violation, paid API, corrective feedback or selective retry. Independent replay verified 376 chronological frames and exact intervention outcome/hypothesis parity.

Public release files are this report, sanitized completed-case result vectors and intervention/hypothesis history, CSV, and verification summary. Private keys, full vaults, future-case truth, full raw operator logs, physical file paths, browser-session URLs and private review archives are not included. Existing code and frozen protocol are retained; no additional model sessions or protocol changes are authorized by this report. The remaining 66 sessions remain paused pending review.

## Evidence

- [Sanitized complete results, hypotheses and predictions](../results/phase3b/public/case_6218af_results.json)
- [Machine-readable comparison table](../results/phase3b/public/case_6218af_results.csv)
- [Verification summary](../results/phase3b/public/verification_summary.json)
- [Operator harness](../experiments/phase3b_operator.py)
- [Phase 3B tests](../tests/test_phase3b.py)
