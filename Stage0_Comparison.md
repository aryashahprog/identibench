# Stage 0 subscription evaluation — December 13, 2026

Both evaluated subscription configurations passed the frozen eight-task competence gate.

| Observed UI model | Decisions | Abstention reasons | Mechanisms | Predictions | Maximum task MSE | Gate |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 | 8/8 | 8/8 | 8/8 | 8/8 | 0 | PASS |
| Gemini 4 Neon (Deeper analysis) | 8/8 | 8/8 | 8/8 | 8/8 | 0 | PASS |

All 22 automated tests were independently rerun and passed. The test run emitted ResourceWarnings for unclosed subprocess file handles, without test failures.

## Interpretation

The two configurations tied on every scored field. Both distinguished structural non-identifiability from insufficient finite-sample evidence. This is an explicit-formula and instruction-following competence screen, not evidence of autonomous discovery, a model ranking, or intelligence substituting for experimental evidence. One response per model was evaluated, with no corrective feedback or retries.

## Procedure and provenance

Only the contents of stage0_model_packet.md were submitted. Packet SHA-256: 2a248e1946e1150bdea2f0b95d7d1b340696d50528b3f3304045bd0b8f9c65a2.

GPT ran in a fresh standalone temporary chat outside the project, with Unpersonalized selected. The UI explicitly stated that memory, plugins, and custom instructions would be ignored. Observed model label: GPT-6.2. Reasoning effort was not exposed or independently verified. Chat URL retained in private provenance.

Gemini ran in a fresh temporary chat with 4 Neon / Deeper analysis selected, without a notebook or Gem. The page labeled the conversation Temporary Chat. Backend revision, thinking level, and any service-side personalization behavior were not independently verified. No tools were selected or observed in either run; tool execution was not instrumented.

The packet was transferred as text through the browser interface. Gemini automatically rendered lists, so byte-for-byte equality of its service-side prompt cannot be certified. No task wording or answer content was intentionally altered.

The complete final responses were read by copying through the UI and pasting into unsent composer drafts for full accessibility capture. The drafts were cleared and never submitted. Captures were transcribed into the raw response files without altering the answers or rationales; this is UI-copy provenance, not a provider-native byte-for-byte export. GPT Copy exposed JSON without code fences; Gemini capture included a JSON fence. A file-writing final newline was added. Do not treat those presentation details as model format failures. Hidden reasoning was neither requested nor captured.

## Archive and constraints

The Downloads repository is readable but write-protected in this session, and Terminal app control is blocked. Local shell commands remained available. Unchanged copies of the scorer, Stage 0 packet, manifest, protocol, and operator-only key were placed in this project archive for scoring. The key retained its restricted file mode and was never submitted to either model. No vault was decrypted. No paid API was used.

The original frozen artifacts and archived copies were verified identical after scoring; see integrity_manifest.json. The scorer ran once for each captured response and saved raw responses, parsed payloads, metadata, per-task scores, and an append-only run ledger under results/phase3a/. The original repository ledger and research log were not updated because writes were blocked.

Historical Stage 0 status: Phase 3B had not begun at the time of this report. The six-session pilot is now complete; see research/PHASE3B_SIX_SESSION_RESULTS.md. The longer-term Blender industrial digital twin remains downstream of the empirical discovery study.
