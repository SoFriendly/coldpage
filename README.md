<p align="center">
  <img src="assets/coldpage-icon.png" alt="Coldpage icon" width="144" />
</p>

<h1 align="center">Coldpage</h1>

<p align="center">
  <strong>A zero-ML drop-in proxy that keeps long local-LLM sessions small: fast cold starts, bounded memory, and conversations that survive restarts.</strong>
</p>

Point your Ollama, llama.cpp or other OpenAI-compatible client at `http://127.0.0.1:11435`. Coldpage keeps a long chat or coding-agent session to a small, bounded prompt: a 108k-token conversation becomes a ~2.5k-token request (**~45× fewer tokens**). That means:

- **New and resumed conversations start in seconds, not minutes.** Reading a prompt from scratch costs time per token on any engine: on Qwen4-35B-A3B (M4 Pro), Coldpage answered 108k-token LongMemEval chats in ~6 s each against ~4.5 min for the full history, with similar accuracy (18/20 vs 17/20).
- **Small models stay inside their window and memory budget.** On 3B–7B models, Coldpage beat sending the full history on accuracy as well as speed ([benchmarks](#benchmarks)).
- **Conversations survive restarts.** With llama-server, `--slot-cache` saves each conversation's model state to disk and brings it back in under a second (0.93 s vs 70.7 s for a 30k-token conversation).

All with **0 MB extra VRAM**: no Postgres/Qdrant, no embedding or NLI models, no LLM summarization stalls, and no memory tool calls for small models to forget.

---

## Why this exists

Every token a local model has to read costs time, and on most models memory too. Long sessions keep adding tokens, and the usual ways of handling that each break something:

- **Keep the whole history:** Prompts balloon to 30k–115k tokens. Every cold start (a new or resumed conversation, a server restart, an evicted cache) re-reads all of it: about 4.5 minutes for 108k tokens even on a fast 35B MoE. Small models also run out of window or memory and silently truncate.
- **Plain sliding window:** Drops early turns, so the model forgets facts from an hour ago *and* shifts the front of the prompt every turn, throwing away the engine's prompt cache.
- **Sliding window + naive RAG:** Recovers old facts, but still shifts the front of the window every turn (re-prefilling from scratch) and sends ~15%–30% more tokens.
- **LLM summarization / auxiliary memory stacks:** Either stall a local model for minutes writing summaries that blur exact numbers and paths, or ask you to run an embedding model, vector DB and agent framework just to chat with a local model.

Coldpage uses pure Python: BM25 + entity matching, batched evictions, and AST code outlining.

How much this matters depends on the model. On small dense models with short windows, context is the main memory cost and the window is a hard wall. On large hybrid models such as Qwen4, which keep context memory small and stay fast once warm, the gain is cold-start time: a single long conversation kept warm in one server is cheaper with the full history ([section 5](#5-qwen4-35b-a3b-on-llamacpp-hybrid-attention-1m-token-window)).

## How it works

Every chat request is laid out in **3 zones**:

```text
+----------------------------------------------------------------------+
| ZONE 1 — Pinned Prefix (don't touch it)                              |
| System prompt + tool definitions stay byte-for-byte intact so        |
| Ollama/MLX KV prefix caches survive evictions.                       |
| With --epistemic (default in --preset agent): append-only epoch      |
| commits for decisions, constraints, and ruled-out attempts.          |
+----------------------------------------------------------------------+
| ZONE 2 — Bounded Working Window                                      |
| Recent verbatim turns. Oversized code reads are shrunk into AST      |
| outlines automatically. When full, older turns evict in one batch    |
| into the Cold Page Store without splitting OpenAI tool_calls pairs.  |
+----------------------------------------------------------------------+
| ZONE 3 — Automatic Chronological Tail Recall                         |
| Sub-millisecond BM25 + entity search pulls relevant cold pages       |
| strictly at the tail, ordered oldest -> newest (noting later turns   |
| supersede earlier ones for current state, keeping earlier turns for  |
| history/comparisons). Zones 1 & 2 stay untouched.                    |
+----------------------------------------------------------------------+
```

## Quickstart

Requires Python 3.11+.

```sh
git clone https://github.com/SoFriendly/coldpage.git
cd coldpage
pip install -e .
# Optional: exact Hugging Face tokenizer.json accounting
pip install -e ".[tokens]"
```

### Run the proxy

```sh
# General chat (default: 8.5k trigger / 3.8k target / 12k hard limit, --no-epistemic)
coldpage proxy --upstream http://127.0.0.1:11434 --port 11435

# Coding-agent tool loops (28k trigger / 6k target / 38k hard limit, --epistemic on)
coldpage proxy --preset agent --upstream http://127.0.0.1:11434 --port 11435

# Hybrid linear-attention models with a small KV cache, e.g. Qwen3.5+/Qwen4 (48k / 20k / 64k)
coldpage proxy --preset hybrid --upstream http://127.0.0.1:8091 --port 11435
```

Point your client at `http://127.0.0.1:11435`:
- **OpenAI-compatible clients / coding agents:** `base_url: http://127.0.0.1:11435/v1`
- **Ollama CLI / SDKs:** `export OLLAMA_HOST=http://127.0.0.1:11435`
- **Live stats:** `GET http://127.0.0.1:11435/coldpage/stats` (or `/stats`)

Common flags:
- `--epistemic` / `--no-epistemic` — toggle append-only Zone 1 state commits (off for `default`, on for `agent`).
- `--soft-limit`, `--target-limit`, `--hard-limit`, `--recall-budget`, `--keep-recent` — tune token ceilings.
- `--mode compact` — stateless 3-stage compactor instead of per-session cold-page storage.
- `--tokenizer /path/to/tokenizer.json` — exact token counting (`coldpage[tokens]`).
- `--log /path/to/events.jsonl` — log per-request compaction telemetry.
- `--watch` — exit when Coldpage's source `.py` files change, after in-flight requests finish, so `launchd`/`systemd` restarts it on the new code. Don't use it for a proxy that runs from a working tree you're editing: every save restarts the proxy, and requests that arrive during the restart fail.
- `--slot-cache DIR` — llama-server upstream only: save each conversation's model state to disk when another conversation takes the slot, and restore it when the conversation comes back, including after a llama-server restart. See [Large models on llama-server](#large-models-on-llama-server).
- `--slot-cache-max-gb N` (default 16), `--slot-cache-archive DIR`, `--slot-cache-archive-max-gb N` (default 200) — size cap for saved states, and a slower, larger directory that older states move to instead of being deleted.
- `--zone2-thinking last|drop|keep` — which reasoning text stays in the working window (default `last`; `drop` for `--preset hybrid`).
- `--sticky-recall` — resend each recalled block unchanged while its turn stays in the working window, so prompts only grow at the end. Off by default: on Qwen4 + llama.cpp it made prompts longer without saving any work.

### Large models on llama-server

For a large hybrid model such as Qwen4-35B-A3B, run llama.cpp's `llama-server` and put Coldpage in front of it. Coldpage forwards `/v1/chat/completions` unchanged and can manage the server's saved state per conversation:

```sh
llama-server -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --port 8091 --jinja \
  -ngl 999 -fa on -c 98304 -np 1 -ot per_layer_token_embd=CPU \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --slot-save-path ~/coldpage-slots

coldpage proxy --preset agent --upstream http://127.0.0.1:8091 --port 11435 \
  --slot-cache ~/coldpage-slots --slot-cache-archive /Volumes/External/coldpage-slots
```

- `--slot-cache` must be the same directory as llama-server's `--slot-save-path`.
- `-ot per_layer_token_embd=CPU` keeps Qwen4's 11.5 GB n-gram (engram) table memory-mapped on the CPU side; in our runs only about 1 GB of it was ever resident.
- `--spec-type draft-mtp --spec-draft-n-max 2` turns on the multi-token-prediction head built into the GGUF (about +30% decode on an M4 Pro, below).
- Keep llama-server's KV cache at the default f16: quantized KV caches lose Qwen4's sparse-attention fast path.
- A saved state is about 47 KB per token on Qwen4 (1.4 GB for a 30k-token conversation). Saving takes about 0.3 s and restoring about 0.2 s from an internal SSD.
- Keep llama-server's in-memory prompt cache (`--cache-ram`, 8 GB by default) for interactive use: it restores a conversation after a side request (an agent's title, vision or summary call) takes the slot. `--cache-ram 0` only suits one-off benchmarks where no conversation repeats.

#### With an agent that compacts its own history

Agent frameworks often summarize old turns with an extra LLM call when the history passes a threshold. In front of a large local model that call can take minutes (Hermes's summary of a ~12k-token span took about 4 minutes on Qwen4 with thinking on), and it rewrites the history, which also invalidates the prompt cache. Let Coldpage do the bounding instead:

- Turn off the agent's own compaction.
- Set the agent's context length well above Coldpage's hard limit, so it never refuses or trims a long history; Coldpage keeps what reaches the model under its limit.

For Hermes (`~/.hermes/config.yaml`):

```yaml
model:
  base_url: "http://localhost:11435/v1"   # the Coldpage proxy
  context_length: 262144
compression:
  enabled: false
```

### Use the built-in AST code outliner (CLI or MCP)

Coldpage includes a tree-sitter/AST code outliner for Python, JS, TS, JSX, and TSX (the same engine the proxy uses internally to compact oversized code tool reads):

```sh
coldpage outline .
coldpage outline src --budget 6000
coldpage outline src --focus "ContextVirtualMemory" --budget 1600
coldpage outline . --changed
```

Or expose `compress_code` over read-only stdio MCP:

```sh
coldpage mcp --root /path/to/repo
```

## How Coldpage compares to similar tools

| Tool | Drop-in HTTP proxy? | Needs model to call memory tools? | Extra ML models / DB? | Protects KV prefix cache? | Built-in AST code outliner? | Persistent cross-session DB? | Best fit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Coldpage** | **Yes** (Ollama / OpenAI / llama-server) | **No** (automatic) | **None** (pure Python BM25) | **Yes** (pinned head + batched epochs + tail recall) | **Yes** (Py / JS / TS) | No memory DB; saves llama-server model state per conversation with `--slot-cache` | Keeping local models fast & bounded with 0 MB extra VRAM |
| **MemGPT / Letta** | No (agent framework) | Yes | Embedding model + DB | Partial | No | **Yes** | Stateful cloud/large-model agents built inside Letta |
| **Pichay** | **Yes** | Semi (model re-requests evicted material) | Lightweight | Partial | No | No | Demand-paging proxies when the model reliably asks for missing pages |
| **Cooperative Memory Paging** | No (prompt protocol) | Yes (keyword bookmarks) | None | Partial | No | No | Models trained/prompted to emit explicit memory bookmarks |
| **Mem0** | No (SDK / service) | Optional | LLM extractor + embeddings + vector DB | No (injects into prompt/system) | No | **Yes** | Long-term personal/user memory across weeks of separate chats |
| **LiteLLM / Headroom** | **Yes** | No | Optional embeddings / DB | Varies | No | **Yes** (with backend) | Multi-provider routing, teams, billing, shared agent memory |
| **Sliding window + naive RAG** | DIY | **No** | Optional embeddings | **No** (front shifts every turn) | No | Optional | Simple single-question Q&A where KV reuse doesn't matter |

## Benchmarks

All runs below used an Apple M4 Pro (48 GB) with a pre-warmed model (`temperature: 0`): Ollama for sections 1–4, llama.cpp's `llama-server` for section 5. The LongMemEval table is a single clean rerun of all three arms on an idle GPU with the shipped code. In the LoCoMo and long-chat tables, the Coldpage rows were rerun with the shipped code, while the `naive_rag`, `sliding` and `full` rows are carried over from earlier runs of the same harness. The coding-agent loop predates the rename and ran on the pre-release code. Full per-split tables, raw JSON runs, and dropped-experiment ablations (including why we deleted our ONNX `bge-small` + DeBERTa Micro-NLI layer after it tied zero-ML Coldpage at 2.5×–56× higher CPU cost) are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### 1. External LongMemEval `knowledge-update` — all 58 untouched held-out chats (`qwen2.5:7b`, ≤6k cap)

Each conversation is ~115,000 tokens (~40 sessions, `3.5×` larger than `qwen2.5:7b`'s 32k context window — no full-context baseline fits).

| Arm | Answerable (52) | Abstention `_abs` (6) | **Total (58)** | Total tokens | **Tokens / correct** | GPU wall | CPU overhead | **Total E2E** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Coldpage** *(zero ML)* | **37/52 (71.2%)** | **6/6** | **43/58 (74.1%)** | **147,830** | **3,438** | **403.5 s** | 10.9 s | **414.4 s** |
| `naive_rag` *(sliding + BM25)* | 33/52 (63.5%) | 5/6 | 38/58 (65.5%) | 170,914 | 4,498 | 469.1 s | **5.6 s** | 474.7 s |
| `sliding` *(window only)* | 3/52 (5.8%) | 6/6 | 9/58 (15.5%) | 239,527 | 26,614 | 667.4 s | 0.0 s | 667.4 s |

*~45× token reduction (~115k → ~2.5k tokens/query), +8.6 pts accuracy, 23.6% fewer tokens/correct, and 12.7% faster end-to-end than `naive_rag`.*

### 2. External LoCoMo-MC10 — 50 stratified 10-way questions (13k–26k chats, ≤5k cap)

| Model | Arm | **Accuracy** | Peak prompt | Total tokens | **Tokens / correct** | Wall time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`qwen2.5:7b`** | **Coldpage** | **38/50 (76.0%)** | **3,244** | **127,836** | **3,364** | **122.7 s** |
| | `naive_rag` | 32/50 (64.0%) | 3,256 | 150,402 | 4,700 | 130.2 s |
| | `full` *(unbounded)* | 28/50 (56.0%) | 25,714 | 1,109,316 | 39,618 | 866.3 s |
| | `sliding` | 25/50 (50.0%) | 4,164 | 196,874 | 7,875 | 128.9 s |
| **`llama3.2:3b`** | **Coldpage** | 27/50 (54.0%) | **3,209** | **126,286** | **4,677** | **55.0 s** |
| | `naive_rag` | **29/50 (58.0%)** | 3,226 | 149,089 | 5,141 | 59.7 s |
| | `full` *(unbounded)* | 26/50 (52.0%) | 25,475 | 1,099,016 | 42,270 | 510.4 s |
| | `sliding` | 16/50 (32.0%) | 4,144 | 195,715 | 12,232 | 62.4 s |

*On 7B, Coldpage beat `naive_rag` by +12 pts and `full` by +20 pts at 8.7× fewer tokens and 7.1× lower latency. On 3B, `naive_rag` edged Coldpage on raw accuracy (58% vs 54%), while Coldpage beat both `naive_rag` and `full` on tokens/correct and wall time.*

### 3. Continuous 113-message multi-topic chat (11 sequential Qs, ~30k tokens, ≤10k cap)

| Model | **Coldpage** | `naive_rag` | `sliding` | `full` |
| :--- | :--- | :--- | :--- | :--- |
| **`llama3.2:3b`** | **11/11 · 40,577 toks · 11.5 s** | 11/11 · 56,794 toks · 19.1 s | 0/11 · 65,619 toks · 19.4 s | 11/11 · 316,585 toks · 79.6 s |
| **`qwen2.5:7b`** | **11/11 · 42,277 toks · 22.5 s** | 11/11 · 59,075 toks · 40.7 s | 0/11 · 68,208 toks · 37.2 s | 11/11 · 328,761 toks · 130.3 s |

*KV-prefix stability + batched epochs cut wall time **39.8%–44.7%** and tokens **28.4%–28.6%** versus `naive_rag`, and **5.8×–6.9×** faster at **7.8×** fewer tokens versus `full`.*

### 4. Multi-phase coding-agent loop (12 phases, 26B local model, 8k cap — early 2-seed run)

Unbounded `full` context won seed 1 at **12/12** phases. Among bounded 8k arms, `--epistemic` (`--preset agent`) passed **10/12** (seed 1) and **11/12** (seed 2), vs **7–8/12** for `--no-epistemic`, **6/12** for `sliding`, and **4/12** for `naive_rag` on seed 1. *(Caveat: only 2 seeds completed so far; seed 3 and `truncate` are still pending. See [benchmarks/agent_long_task/README.md](benchmarks/agent_long_task/README.md).)*

### 5. Qwen4-35B-A3B on llama.cpp (hybrid attention, 1M-token window)

Qwen4-35B-A3B (Unsloth `UD-Q4_K_XL`, MTP on) on `llama-server` b12977, Apple M4 Pro 48 GB. The benchmarks reach llama-server through [benchmarks/ollama_shim.py](benchmarks/ollama_shim.py), which also reports how many prompt tokens came from llama-server's cache. This model changes where Coldpage helps: 30 of its 40 layers keep a fixed-size state, so long context costs little memory and little decode speed. What stays expensive is reading a prompt from scratch (~430 tok/s here, or about 4.5 minutes for a 108k-token chat).

**Raw speed** (no Coldpage, 32k context):

| | MTP off | MTP on |
| :--- | :---: | :---: |
| Decode, 512-token reply | 43.6 tok/s | **57.6 tok/s** (76% of drafts accepted) |
| Decode, 4,096-token reply | 42.4 tok/s | **55.2 tok/s** (74% accepted) |
| Prefill, 20k-token prompt | 433 tok/s | 416 tok/s |
| Model memory resident | 25.6 GB | 25.8 GB |

**Long conversation** (the 113-message chat from section 3, ~30k Qwen4 tokens, 11 questions):

| Arm | Correct | Total | First question (cold) | Each later question |
| :--- | :---: | :---: | :---: | :---: |
| `full` | 11/11 | 75.5 s | 69.8 s | ~0.55 s (~30 new tokens) |
| **Coldpage** | 11/11 | **21.3 s** | **8.7 s** | ~1.2 s (~250 new tokens) |
| Coldpage + `--sticky-recall` | 11/11 | 25.1 s | 12.9 s | ~1.1 s |

*Coldpage's gain here is the cold start (8× faster). Once warm, full context is cheaper per question, because it only ever appends while Coldpage re-sends its recall block. With a second unrelated conversation interleaved between questions, neither arm lost anything: llama-server's in-memory prompt cache (`--cache-ram`, 8 GB by default) restored both conversations.*

**After a llama-server restart** (`--slot-cache`, [benchmarks/slot_cache/restart.py](benchmarks/slot_cache/restart.py)): question 2 of the same 30k-token conversation took **0.93 s** with the slot cache (29,991 of 30,050 tokens restored from disk) against **70.7 s** without it.

**LongMemEval `knowledge-update`, 20 held-out chats** (offset 1, ~108k Qwen4 tokens each, which fit the model's window):

| Arm | Correct | Total time | Per chat |
| :--- | :---: | :---: | :---: |
| **Coldpage** (≤6k cap) | **18/20 (90%)** | **127 s** | ~6 s |
| `full` (~108k–115k tokens per chat) | 17/20 (85%)* | 5,449 s (91 min) | ~4.5 min |

*\*The grader scored `full` 16/20; one rejected reply (`031748ae`, "4 engineers, now 5") is correct and counted here. Same split with `qwen2.5:7b` + Coldpage: 15/20.*

*Similar accuracy, about 43× faster. The two arms failed differently: all three of `full`'s misses picked an outdated value or gave up over contradicting mentions in the 110k-token history, while Coldpage's two misses were retrieval misses (the right page was not recalled, or an older one was). Twenty chats cannot separate a one-question difference.*

## When to use Coldpage (and when not to)

**Use it when:**
- You run local 3B–32B models (Ollama, MLX, LM Studio) in long chats or coding-agent loops where full context slows down, hits RAM limits, or overflows the window.
- You run a large local model where reading a long prompt from scratch takes minutes: Coldpage keeps cold starts short, and `--slot-cache` brings a conversation back in under a second after llama-server restarts.
- You want a drop-in proxy with **0 MB extra VRAM** and zero extra databases/models to maintain.

**Don't use it when:**
- You're calling cloud frontier APIs (Claude, GPT, Gemini) where native 200k–1M prompt caching is already fast and cheap.
- Your whole session fits comfortably in VRAM and runs fast — when `full` fits, `full` is still better for multi-step coding tasks.
- You keep one long conversation warm on a hybrid model such as Qwen4 in llama-server: after the first question, full context was cheaper per turn than Coldpage's prompt rewriting (section 5).
- You need persistent cross-session personal memory across weeks of separate chats (use Mem0 or Letta for that; Coldpage manages in-session context).
- Your queries rely heavily on zero-overlap synonyms (pure BM25 trades semantic embedding recall for zero VRAM and ~0.2 s CPU).

## Tests

```sh
python -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
