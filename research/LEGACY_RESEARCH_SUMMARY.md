# Legacy research summary (recovered from visible Quadrillion workspace)

This summary is based on the visible text from the Quadrillion workspace titled **“Tacit knowledge benchmark”** and its displayed project discussion. It is not a substitute for the original repositories or raw files.

## Legacy projects

- `tacit-knowledge-tax`
- `organizational-rule-inference`

## A. The Tacit Knowledge Tax

### Original question
Can organization-specific information compensate for lower model capability in procurement and accounts-payable decisions? In particular, can a smaller model with organizational sources outperform a larger model with task-only instructions?

### Benchmark design visible in the workspace
- Deterministic synthetic procurement/AP benchmark.
- 80 held-out cases across four fictional organizations; 52 development cases were also mentioned.
- Eight information conditions from subsets of three sources: formal policy, historical traces, and structured records.
- Two locally run instruction-tuned models: `HuggingFaceTB/SmolLM2-135M-Instruct` and `HuggingFaceTB/SmolLM2-360M-Instruct`.
- Complete-information oracle and evidence-aware oracle.
- The evidence-aware oracle enumerated policies/facts compatible with the visible prompt and expected a unique action or `ABSTAIN`.
- Greedy decoding, float32, four CPU threads, 20-token output cap.

### Reported pilot results
- SmolLM2-135M: 640 responses, 0 valid formats, 0 correct complete-information actions.
- SmolLM2-360M: 640 valid outputs, all `ABSTAIN`, 0 correct complete-information actions.
- Thus the pilot did not provide an interpretable test of knowledge-for-capability substitution.
- The benchmark used fictional, structured information; it did not directly measure human tacit knowledge.
- The visible report stated all ten visible held-out templates also appeared in development, and one individual period-policy configuration overlapped.
- Source conditions changed both identifying information and prompt length.
- The report explicitly warned that zero success did not show that knowledge has no value for capable models.

### Other visible details
- Initial SmolLM2 pilot timings were approximately 2,202 seconds wall time for 135M and 2,919 seconds for 360M across 640 calls each. These are not controlled hardware benchmarks.
- No paid compute or API was used.
- The visible project contained a generator, tests, prompts, raw results, analysis code, audit, and reproducibility instructions, but those artifacts were not extracted into this package.

## B. Organizational Rule Inference

### Original question
Can a model infer organization-specific rules from historical decisions rather than being given the rules explicitly?

### Visible model screening results
- Qwen2.5 0.5B: repeated one action.
- Qwen2.5 1.5B: abstained on 15/16 development examples; correctly selected only one of eight identifiable actions.
- Qwen2.5 3B: 9/16 on an explicit-rule development gate.
- Qwen2.5 7B: 13/16 on a mixed-rule gate.
- A separate 7B simple-rule screen: 12/16.
- The prespecified gate was generally 15/16 valid/correct responses, with additional action diversity and abstention requirements.
- None passed. The historical-observation evaluation was therefore not run.

### Benchmark and audit issues visible in workspace
Independent audits identified:
- policy-blind shortcuts where expected labels could be recovered from visible target information,
- insufficient coverage of conjunction and exception branches,
- predictable hidden facts,
- overlap in workflow structures between development and other sets,
- target aliases that could permit cross-case source misjoins,
- insufficient evidence of novel rule-relevant combinations,
- a need for a genuinely fresh final holdout after defects are fixed and protocol frozen.

The workspace explicitly stated that initial holdout fixtures and audit canaries were generated despite an instruction not to expand the benchmark; neither was used for model evaluation or as the final holdout.

### Compute notes
The visible environment was reported as four CPU cores, approximately 15.6 GiB RAM, and no CUDA device. No paid compute or API was used.

## Lessons to preserve

1. Do not interpret model interface failures or unconditional abstention as evidence about the scientific hypothesis.
2. Validate explicit-rule competence before evaluating rule inference.
3. Prevent label shortcuts and hidden-fact leakage.
4. Test conjunctions, exceptions, policy changes, and unseen combinations.
5. Separate development, audit canaries, and final holdout.
6. Make scoring distinguish malformed output, incorrect action, appropriate abstention, and unsafe action.
7. Use independent audits before running final evaluation.
8. Preserve failed runs and negative results.

## Provenance and missing artifacts

The browser-visible workspace exposed links/names for files such as:
- `tacit-knowledge-tax/docs/revised-experimental-plan.md`
- `tacit-knowledge-tax/README.md`
- `organizational-rule-inference/docs/protocol.md`
- `organizational-rule-inference/docs/preservation.md`
- `organizational-rule-inference/archive/README.md`
- `tacit-knowledge-tax/results/pilot-manifest.json`
- `tacit-knowledge-tax/results/pilot-responses.jsonl`
- `tacit-knowledge-tax/results/analysis/summary.csv`
- `tacit-knowledge-tax/results/analysis/organizations.csv`
- `tacit-knowledge-tax/results/analysis/paired_contrasts.csv`
- `tacit-knowledge-tax/scripts/verify_results.py`

These were visible references only; their contents were not downloaded. Obtain original project exports before attempting exact reproduction.
