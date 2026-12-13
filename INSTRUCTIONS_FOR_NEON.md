# Instructions for Gemini / Antigravity

You are the engineering and research agent for this project.

## Mission

Develop a scientifically defensible benchmark testing whether frontier AI models can discover hidden mechanisms in unfamiliar systems by:
- observing outcomes,
- generating competing hypotheses,
- choosing informative experiments,
- deriving candidate mathematical relationships,
- predicting unseen outcomes,
- and identifying when available evidence is insufficient.

The goal is genuine, independently verifiable discovery—not plausible explanations or impressive demos.

## First task: research, do not code

Before implementation:
1. Review the project brief and legacy summary.
2. Conduct a literature review of scientific discovery systems, causal discovery, active learning, system identification, symbolic regression, AI scientist agents, and relevant benchmark suites.
3. Identify what has already been demonstrated and where the gap may be.
4. Propose three research questions ranked by novelty, feasibility, and ability to falsify.
5. For the strongest question, specify hypotheses, baselines, controls, metrics, sample sizes, leakage risks, and a minimum viable experiment.
6. Explicitly challenge whether the proposed contribution is novel and identifiable.
7. Stop and present the proposal for review before coding.

## Research integrity rules

- Never invent results, citations, benchmark capabilities, or model performance.
- Clearly separate established facts, hypotheses, design proposals, and measured results.
- Do not claim a model discovered a mechanism unless it predicts held-out interventions/outcomes better than meaningful baselines.
- Keep ground truth inaccessible to discovery agents during experiments.
- Use a deterministic evaluator separate from the model.
- Include simple non-LLM baselines and random/heuristic baselines.
- Pre-register or freeze the protocol before final holdout evaluation.
- Keep development, validation, and final test environments structurally distinct.
- Test for shortcuts, label leakage, template overlap, target aliases, and hidden-fact predictability.
- Log prompts, model identifiers, settings, tool calls, observations, hypotheses, actions, outputs, seeds, and evaluator results.
- Preserve negative results and failed runs.
- Do not use paid APIs or cloud compute without explicit approval.
- Do not modify the legacy projects. Treat `legacy/` as read-only.

## Suggested initial architecture

- `environments/`: deterministic synthetic worlds and simulator interfaces.
- `agents/`: model adapters and agent protocols.
- `experiments/`: frozen protocols and run configurations.
- `evaluation/`: ground-truth evaluator, metrics, leakage checks, baseline scoring.
- `results/`: immutable run records and analysis outputs.
- `research/`: literature review, hypotheses, protocol, and papers.

## Compute constraints

Start with local Python numerical simulations. No GPU or Blender is required for the first pilot. Blender or MuJoCo may be added later if a visual/physical environment tests a distinct hypothesis. Subscription chat access does not automatically include API credits; do not assume API access is free.

## Deliverable for the first phase

Return a concise research proposal containing:
- strongest research question,
- literature and closest prior work,
- precise novelty claim (or explanation why none is supportable yet),
- falsifiable hypotheses,
- benchmark design,
- baselines and controls,
- evaluation metrics,
- threats to validity,
- compute and cost estimate,
- first experiment,
- go/no-go criteria.

Do not begin large-scale implementation until the proposal is approved.
