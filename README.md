# Identibench

Research on whether AI systems can identify hidden causal mechanisms through observation and controlled experiments.

## Current status

Stage 0 completed on December 13, 2026. GPT-6.2 and Gemini 4 Neon each passed all eight frozen competence tasks with zero prediction error. This is an explicit-formula competence screen, not evidence of autonomous discovery or a model ranking. One response per configuration was evaluated. No paid API was used. Phase 3B has not begun.

See [the evaluation report](Stage0_Comparison.md), raw responses and scores in the source archive, and research log in the source archive.

## Source package

The complete 103-file project is preserved in `identibench-source.zip`, including code, tests, historical results, frozen protocol, raw responses, and scored runs. Extract it into a working directory before running commands. The README inside the archive links to the extracted directory tree.

```sh
python3 -m zipfile -e identibench-source.zip .
```

## Run tests

```sh
python3 -m unittest discover -s tests -v
```

## Protocol and archive notes

The frozen protocol in `experiments/protocol_v2_5_frozen.json` supersedes older phase guides. The Phase 2.5 guide is historical: its custom cipher, six-task gate, and disclosed placeholder passphrase are obsolete. Current vault code rejects the placeholder. Keep the private operator passphrase outside this repository. Run evaluated models in fresh chats without repository access; this repository includes operator answer keys and historical ground truth.

This repository combines the original local research package with the completed Stage 0 subscription evaluation. Earlier artifacts are preserved. The original package provenance follows.

# Scientific Discovery Benchmark

A research project investigating whether frontier AI systems can independently discover hidden mechanisms in unfamiliar systems through observation, hypothesis formation, and controlled experimentation.

## Start here

1. Read `INSTRUCTIONS_FOR_NEON.md`.
2. Read `research/PROJECT_BRIEF.md`.
3. Read `research/LEGACY_RESEARCH_SUMMARY.md`.
4. Produce a literature review and experimental proposal **before coding**.
5. Preserve all legacy findings and failed experiments.

## Important provenance note

This package consolidates the research context visible in the Quadrillion browser workspace and the subsequent research discussion. It does **not** contain the original Quadrillion source code, notebooks, raw JSONL/CSV files, full audit documents, or complete repository history. Those files were not downloadable through the read-only browser access available during preparation. Add the original project exports under `legacy/` when available, without overwriting this summary.
