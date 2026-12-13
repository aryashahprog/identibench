# Project brief: Autonomous scientific discovery

## Central question

As AI reasoning capabilities improve, can models independently formulate hypotheses, design informative experiments, discover hidden mechanisms, and derive mathematical relationships from limited observations?

The core boundary of interest is between:
- inferring a mechanism from passive observations,
- identifying what additional evidence is needed,
- actively generating evidence through interventions,
- and discovering a compact, generalizable explanation.

## Working thesis (not an established finding)

A major bottleneck in future AI research may shift from processing existing data toward knowing what evidence to acquire and which experiments to run. More capable models may use fewer observations by selecting more informative experiments—but this must be tested, not assumed.

## Proposed experimental setting

Create unfamiliar, deterministic or controlled stochastic environments with known but concealed mechanisms. Examples may include:
- coupled dynamical systems,
- hidden forces,
- nonlinear interactions,
- changing system parameters,
- confounding variables,
- sparse or noisy observations,
- mechanisms that are observationally indistinguishable without intervention.

The model receives an observation/action interface, not source code or ground-truth parameters. It can propose hypotheses, request measurements, and conduct bounded interventions.

## Candidate research questions

1. **Active discovery vs passive inference:** Does allowing a model to choose experiments improve mechanism discovery under a fixed observation or interaction budget?
2. **Intelligence–evidence substitution:** As model capability increases, how does the minimum evidence required for accurate mechanism recovery change?
3. **Knowing what cannot be known:** Can models recognize non-identifiability from observational evidence and choose interventions that distinguish competing explanations?

These are candidate directions, not novelty claims. Literature review is required before selecting one.

## Candidate outcomes

Measure:
- mechanism identification accuracy,
- held-out prediction accuracy,
- intervention-effect prediction,
- sample efficiency,
- experiment information gain,
- cost per verified discovery,
- calibration and appropriate uncertainty,
- robustness to distribution shift,
- generalization to new system structures.

## Important distinction

A fluent explanation is not a discovery. A discovery must produce a formal or executable hypothesis that survives independent tests on data/interventions not used to generate it.
