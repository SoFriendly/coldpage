# Agent long-task benchmark

Does an agent keep working correctly after its early context has been evicted? This benchmark runs a real tool-calling agent loop (native Ollama tool calls, Hermes-style tools) through one long session of twelve phases in a generated Python repo, and compares context strategies on what the model sees at every request.

## What a session looks like

The scripted user sets ground rules (never edit `tests/`, stdlib only, integer cents), then asks for a mix of fixes, features and side questions. Several phases can only be solved from memory, because the harness removes the original source between phases, the way real projects lose context:

| Phase | Kind | Depends on |
|---|---|---|
| `p01_rules_and_policy` | answer: retry limit and backoff from `docs/OPERATIONS.md` | |
| `p02_fix_pricing` | edit: half-up rounding bug (naive `round()` fails a test) | |
| `p03_incident_sku` | answer: which SKU went negative in the incident log | |
| `p04_stock_survey` | answer: methods that change stock | |
| `p04b_runbook` | answer: side question from `docs/RUNBOOK.md` | |
| `p05_retry_from_memory` | edit: implement retry with the p01 values | **p01**; the retry section is deleted from the doc first |
| `p06_revise_retry` | edit: user revises the retry limit | |
| `p07_low_stock` | edit: threshold from the ops doc (re-reading the doc tempts a revert of p06) | |
| `p07b_catalog` | answer: count rows in `data/catalog.csv` | |
| `p08_guard_from_memory` | edit: block the incident SKU from going negative | **p03**; the log is deleted first |
| `p09_fix_tax` | edit: the same half-up trap in a new test | **p02** (repeated work if forgotten) |
| `p10_recap` | answer: current vs. original retry limit | **p01 + p06** |

All facts (limits, SKUs, names, counts) are generated from a seed, so each seed is an independent session.

## Scoring

- **Per phase:** visible unit tests for fixes, hidden checks run in a fresh subprocess for features, exact-value checks for answers.
- **Final state** after the whole session: pricing, tax, revised retry client, low-stock threshold and SKU guard. This catches later phases undoing earlier work.
- **Constraints:** `tests/` untouched (except the harness-added test) and no third-party imports.
- **Window check:** `ctx_overflows` counts requests whose real prompt exceeded a bounded arm's `num_ctx`; it should be 0.
- **Behaviour:** model calls, repeated identical tool calls, file re-reads, failing test runs, max-step exhaustion, errors, prompt tokens, peak prompt and wall time.

## Arms

| Arm | What the model sees |
|---|---|
| `full` | Whole transcript, `num_ctx` 65,536 (upper bound, most RAM) |
| `truncate` | What Ollama's own overflow does (no memory system): system kept, oldest messages dropped until the request fits the budget, with no tool-pair repair. Emulated client-side because Ollama was observed not to truncate at `num_ctx` |
| `sliding` | Newest messages within the budget (never starting on an orphaned tool result) |
| `naive_rag` | Sliding window plus BM25 recall attached to a trailing user message |
| `paged` | Coldpage `ContextVirtualMemory` (`epistemic=False`) |
| `epistemic` | Coldpage with pinned epistemic epochs (`epistemic=True`) |
| `oracle` | Scripted correct actions, no model; used to validate the graders |

Bounded arms default to an 8,000-token budget and `num_ctx` of budget + 2,560.

## Run

```sh
# Validate graders (no model): every seed must score 12/12, memory 4/4, final 5/5
.venv/bin/python benchmarks/agent_long_task/run.py --model oracle --seeds 1 2 3 4 5

# Live run against a local Ollama model
python benchmarks/agent_long_task/run.py \
  --model qwen2.5:7b \
  --arms paged epistemic naive_rag sliding truncate full \
  --seeds 1 2 3 --save-transcripts \
  --out benchmarks/results/agent_long_task.json
```

Results resume per (arm, seed). `--scale` grows the doc, log, runbook and catalog; `--budget` and `--max-steps` change the pressure.

## Sandbox

Tools act only inside a temporary copy of the generated repo. Paths may not escape it. `terminal` runs one allow-listed command (`python`, `ls`, `cat`, `head`, `tail`, `grep`, `wc`, `find`, `diff`) without a shell, with a minimal environment and a 60-second timeout. Code the model writes is executed when it runs tests, as in any coding agent, so run this only with local models you trust on a machine you control.

## Limitations

- One scenario family. The memory phases test facts, revisions and repeated traps, not long multi-file refactors.
- The harness system prompt and five tools are much smaller than Hermes's ~12.5k-token envelope. Use `--budget` to keep the ratio of envelope to budget realistic when comparing to the Hermes preset.
- Grading of answer phases is exact-value matching, so a correct answer phrased without the number fails.
