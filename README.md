# IdentiBench

Research on whether AI systems identify hidden causal mechanisms through observation and controlled experiments.

## Current results

The six-session Phase 3B pilot on `case_6218af` is complete. Both evaluated configurations abstained in passive-only mode. GPT-6.2 committed in both experimental conditions and was classified as falsely certain on this non-identifiable case. Gemini 4 Neon abstained in all three conditions. One case is not a model ranking.

- [Scientific results report](research/PHASE3B_SIX_SESSION_RESULTS.md)
- [Public results, prediction vectors and intervention hypotheses](results/phase3b/public/case_6218af_results.json)
- [CSV comparison](results/phase3b/public/case_6218af_results.csv)
- [Verification summary](results/phase3b/public/verification_summary.json)
- [Stage 0 gate summary](results/phase3a/public_gate_summary.json)
- [Research log](research/RESEARCH_LOG.md)

All 24 automated tests passed in the operator environment with private fixtures configured. All six telemetry replays were verified. No paid APIs, coaching or selective retries were used. **The remaining 66 model sessions are paused.**

## Public source and private operator data

This repository contains public code, historical research and reviewed summaries of completed evaluations. Private vaults, operator answer keys, raw operator archives and private browser provenance are excluded from the current tree. Do not commit `vault.key` or any operator credential.

Earlier commits contained answer-bearing artifacts and a source ZIP. Removing those files from the current tree does not erase Git history or restore holdout secrecy. Published generation code and fixtures must not be treated as inaccessible hidden data. Evaluated models received only agent-visible prompts and outcomes in fresh isolated chats.

## Tests and reproduction

```sh
PYTHONPATH=. python3 -m unittest discover -s tests -v
```

The complete 24-test suite and scored pilot execution require separately provisioned private operator fixtures and a matching keyfile. The public checkout intentionally does not include those fixtures; do not regenerate or rotate a frozen study merely to make a checkout runnable. Public result MSE and NSG can be independently recomputed from the published prediction vectors and declared normalization scale.

The frozen protocol is `experiments/protocol_v2_5_frozen.json`. Older phase guides are historical and include obsolete cipher, competence-gate and placeholder-passphrase instructions. The current code rejects the disclosed placeholder.

## Provenance

This package consolidates the available Quadrillion research summaries and subsequent local implementation. It does not include the full original Quadrillion repository history or every original notebook/export. Preserve historical findings and failed experiments when adding originals.
