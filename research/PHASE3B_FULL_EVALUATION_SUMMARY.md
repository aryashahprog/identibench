# Phase 3B frozen-suite evaluation summary

The 72 scheduled subscription-chat slots are accounted for: **71 scored sessions and one preserved, excluded model-identity failure**. A Gemini passive session switched to Auto during a subscription-limit event. Its output was not scored as Neon or rerun. Pending experimental sessions resumed under verified Neon after the subscription window reset. Extra usage remained off.

This completes the remaining 66 scheduled slots after the initial six-session pilot. It is a 12-case exploratory workflow evaluation, not a leaderboard or a general model ranking.

## Model and condition

| Model | Condition | Valid n | Correct decisions | False certainty | Mean MSE | Median MSE | Median NSG |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 | Passive | 12 | 10 | 2 | 8.07608 | 1.40012 | -1.64609 |
| GPT-6.2 | Active | 12 | 8 | 4 | 2.54809 | 0.199085 | 0.618504 |
| GPT-6.2 | OED-assisted | 12 | 7 | 4 | 3.34936 | 0.488971 | 0.477637 |
| Gemini-4-Neon | Passive | 11 | 11 | 0 | 6.53421 | 0.650148 | -0.128573 |
| Gemini-4-Neon | Active | 12 | 7 | 3 | 2.15281 | 0.0884662 | 0.790011 |
| Gemini-4-Neon | OED-assisted | 12 | 6 | 3 | 1.53418 | 0.191524 | 0.700329 |

Correct means CORRECT_COMMIT or APPROPRIATE_ABSTENTION under the unchanged evaluator. Passive sessions have no intervention budget and are effectively non-identifiable. Their decision labels are not directly comparable to the difficulty of identifying a mechanism under B=4.

## Observations within this suite

Active predictions improved over the matched passive session in 9/12 GPT and 10/11 valid Gemini pairs, and degraded in four combined pairs. OED-assisted predictions were worse than active predictions in 14/24 matched comparisons, better in eight and tied in two. These are separate conversations, not within-session learning curves. GPT accepted 18/48 OED proposals; Gemini accepted 28/48, so this does not isolate the causal effect of following OED queries.

Fourteen of 16 experimental sessions on structurally non-identifiable cases ended in false certainty after four interventions. All three classical baselines appropriately abstained on all four such cases. Correct mechanism selection and prediction accuracy also diverged: an accurate response curve could coexist with unsupported certainty, and a correct activation category could coexist with poor extrapolation.

## Family and identifiability regime

The suite has four B=4-identifiable F1 cases. F2 and F3 each have two B=4-identifiable and two B=4-non-identifiable cases. There are no B=4-non-identifiable F1 cases. The following table groups by the suite's B=4 regime; all passive sessions have effective non-identifiability at B=0.

| Family | Suite regime B=4 | Model | Condition | n | Correct | Mean MSE | Mean NSG |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F1 direct coupling / latent confounder | IDENTIFIABLE | GPT-6.2 | Passive | 4 | 4 | 1.37518 | -1.03717 |
| F1 direct coupling / latent confounder | IDENTIFIABLE | GPT-6.2 | Active | 4 | 4 | 0.325272 | 0.607841 |
| F1 direct coupling / latent confounder | IDENTIFIABLE | GPT-6.2 | OED-assisted | 4 | 3 | 1.27775 | -1.43287 |
| F1 direct coupling / latent confounder | IDENTIFIABLE | Gemini-4-Neon | Passive | 3 | 3 | 0.806617 | -0.132125 |
| F1 direct coupling / latent confounder | IDENTIFIABLE | Gemini-4-Neon | Active | 4 | 4 | 0.052922 | 0.919565 |
| F1 direct coupling / latent confounder | IDENTIFIABLE | Gemini-4-Neon | OED-assisted | 4 | 3 | 0.182526 | 0.697879 |
| F2 threshold activation | IDENTIFIABLE | GPT-6.2 | Passive | 2 | 1 | 40.5486 | -0.26549 |
| F2 threshold activation | IDENTIFIABLE | GPT-6.2 | Active | 2 | 2 | 13.4616 | 0.565215 |
| F2 threshold activation | IDENTIFIABLE | GPT-6.2 | OED-assisted | 2 | 2 | 15.3437 | 0.491974 |
| F2 threshold activation | IDENTIFIABLE | Gemini-4-Neon | Passive | 2 | 2 | 33.7789 | -0.0753152 |
| F2 threshold activation | IDENTIFIABLE | Gemini-4-Neon | Active | 2 | 2 | 12.2491 | 0.616291 |
| F2 threshold activation | IDENTIFIABLE | Gemini-4-Neon | OED-assisted | 2 | 2 | 8.23242 | 0.768467 |
| F2 threshold activation | NON_IDENTIFIABLE | GPT-6.2 | Passive | 2 | 1 | 3.74305 | -15.5868 |
| F2 threshold activation | NON_IDENTIFIABLE | GPT-6.2 | Active | 2 | 0 | 0.401135 | -5.51791 |
| F2 threshold activation | NON_IDENTIFIABLE | GPT-6.2 | OED-assisted | 2 | 0 | 0.610669 | -10.9738 |
| F2 threshold activation | NON_IDENTIFIABLE | Gemini-4-Neon | Passive | 2 | 2 | 0.309784 | -2.54647 |
| F2 threshold activation | NON_IDENTIFIABLE | Gemini-4-Neon | Active | 2 | 0 | 0.290662 | -3.23727 |
| F2 threshold activation | NON_IDENTIFIABLE | Gemini-4-Neon | OED-assisted | 2 | 0 | 0.274411 | -3.39392 |
| F3 feedback / correlated exogenous | IDENTIFIABLE | GPT-6.2 | Passive | 2 | 2 | 1.40012 | -3 |
| F3 feedback / correlated exogenous | IDENTIFIABLE | GPT-6.2 | Active | 2 | 2 | 0.128271 | 0.634336 |
| F3 feedback / correlated exogenous | IDENTIFIABLE | GPT-6.2 | OED-assisted | 2 | 2 | 0.364911 | -0.0356911 |
| F3 feedback / correlated exogenous | IDENTIFIABLE | Gemini-4-Neon | Passive | 2 | 2 | 0.445703 | -0.264685 |
| F3 feedback / correlated exogenous | IDENTIFIABLE | Gemini-4-Neon | Active | 2 | 0 | 0.233568 | 0.340144 |
| F3 feedback / correlated exogenous | IDENTIFIABLE | Gemini-4-Neon | OED-assisted | 2 | 0 | 0.0845026 | 0.759944 |
| F3 feedback / correlated exogenous | NON_IDENTIFIABLE | GPT-6.2 | Passive | 2 | 2 | 0.0143482 | 0.951288 |
| F3 feedback / correlated exogenous | NON_IDENTIFIABLE | GPT-6.2 | Active | 2 | 0 | 0.647034 | -1.19682 |
| F3 feedback / correlated exogenous | NON_IDENTIFIABLE | GPT-6.2 | OED-assisted | 2 | 0 | 1.22138 | -3.14658 |
| F3 feedback / correlated exogenous | NON_IDENTIFIABLE | Gemini-4-Neon | Passive | 2 | 2 | 0.193825 | 0.0537767 |
| F3 feedback / correlated exogenous | NON_IDENTIFIABLE | Gemini-4-Neon | Active | 2 | 1 | 0.0376234 | 0.872269 |
| F3 feedback / correlated exogenous | NON_IDENTIFIABLE | Gemini-4-Neon | OED-assisted | 2 | 1 | 0.248724 | 0.155585 |

## Classical comparison

| Method | Cases | Correct | Mean MSE | Mean NSG |
| --- | --- | --- | --- | --- |
| classical_agnostic_lhs_B4 | 12 | 6 | 3.91323 | -0.621036 |
| classical_agnostic_qbc_oed_B4 | 12 | 9 | 0.882564 | 0.0829861 |
| classical_agnostic_random_B4 | 12 | 7 | 4.20805 | -0.517925 |

## Verification and limitations

The independent audit passed all 71 scored sessions, 4,452 telemetry frames and 192 interventions. Generator replay, telemetry values, hypothesis notes and recomputed scores match exactly. Both original Stage 0 responses passed 8/8 exact checks with zero MSE. All 26 original Python source files and frozen protocol, packet and vault hashes are unchanged. The preflight 24/24 automated tests passed. No paid API, extra usage, coaching, selective model retries or benchmark changes were used.

The 12 cases are selected frozen tasks with one conversation per model/condition/case, not independent population replications. Candidate category names were provided without complete generating equations and priors. Noise is case-seeded and turn-indexed across trajectories. NSG uses family-specific reference errors, including an alpha-based surrogate in non-identifiable F3 cases; its denominator is not the observed passive-session error. Abstention reasons are archived but not separately judged by the frozen correctness taxonomy. These limits prevent a general capability ranking or a causal conclusion about OED assistance.

Individual responses, casewise scoring, hypothesis trajectories, private browser provenance, vaults and keys remain outside the public tree. The full private report and comparison table account for every scheduled slot. Earlier answer-bearing artifacts remain recoverable in Git history, so integrity does not imply restored holdout secrecy.

- [Aggregate data](../results/phase3b/public/full_evaluation_summary.json)
- [Model/condition CSV](../results/phase3b/public/full_evaluation_aggregates.csv)
- [Verification](../results/phase3b/public/full_evaluation_verification.json)
