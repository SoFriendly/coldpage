# Coldpage Benchmarks & Ablations

All benchmark runners and raw JSON outputs live under [`benchmarks/`](../benchmarks/) so every table below can be checked or rerun locally (`temperature: 0`, Apple M4 Pro 48 GB, warmed model before arm #1). Sections 1–4 ran against Ollama; section 5 ran against llama.cpp's `llama-server` through [`benchmarks/ollama_shim.py`](../benchmarks/ollama_shim.py).

## 1. External LongMemEval `knowledge-update` (`xiaowu0162/longmemeval-cleaned`, all 58 untouched held-out items)

Every conversation is ~115,000 tokens (~40 sessions — `3.5×` past `qwen2.5:7b`'s 32k context window, so no unbounded `full` baseline fits). Bounded arms use a 6,000-token cap (~2.5k prompt tokens/query, **~45× token reduction**).

All 58 items are strictly disjoint from the 20-item `offset 0` dev split that was used during earlier research experiments (`52` answerable + `6` `_abs` abstention items).

### Clean idle-GPU rerun (`qwen2.5:7b`, [`longmemeval_heldout58_qwen25_7b.json`](../benchmarks/results/longmemeval_heldout58_qwen25_7b.json))

| Arm | Answerable (52) | Abstention `_abs` (6) | **Total (58)** | Peak prompt | Total tokens | **Tokens / correct** | GPU wall | CPU overhead | **Total E2E** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Coldpage** *(zero ML, default)* | **37/52 (71.2%)** | **6/6** | **43/58 (74.1%)** | 4,413 | **147,830** | **3,438** | **403.5 s** | 10.9 s | **414.4 s** |
| `naive_rag` *(sliding + BM25)* | 33/52 (63.5%) | 5/6 | 38/58 (65.5%) | **3,736** | 170,914 | 4,498 | 469.1 s | **5.6 s** | 474.7 s |
| `sliding` *(window only)* | 3/52 (5.8%) | 6/6 | 9/58 (15.5%) | 4,828 | 239,527 | 26,614 | 667.4 s | 0.0 s | 667.4 s |

### Earlier ablations — why we dropped auxiliary ONNX models

Before stripping ONNX out of Coldpage, we tested `bge-small-en-v1.5` (33 MB) + `nli-deberta-v3-small` (173 MB) across the exact same 58 held-out items (stored in the per-split JSONs in `benchmarks/results/longmemeval_ku_qwen25_7b_heldout*.json`):

| Ablation arm (same 58 held-out items) | **Total (58)** | Total tokens | CPU indexing | Why we kept or dropped it |
| :--- | :---: | :---: | :---: | :--- |
| **`coldpage`** *(BM25 + 1-line chronological hint)* | **43/58 (74.1%)** | 147,830 | **10.9 s** | **Shipped default.** Best accuracy/token/CPU trade-off, 0 extra models. |
| `lazy_belief` *(read-time `bge-small` + NLI annotate)* | 43/58 (74.1%) | 150,947 | 27.2 s | Tied zero-ML Coldpage while adding 206 MB of ONNX models and 2.5× CPU. Dropped. |
| `paged_rag` *(Coldpage without chronological hint)* | 41/58 (70.7%) | 146,684 | 11.0 s | Adding the 1-line chronological supersession hint gained +2/58 at 0 ms CPU. |
| `belief_vm` *(eager write-time `bge-small` + NLI hide)* | 41/58 (70.7%) | 139,946 | 620.7 s | Led on tuned dev split (`12/20` vs `8/20`), tied plain BM25 on held-out (`+7` wins canceled by `-7` losses, 4 from hiding history), 56× CPU cost. Dropped. |
| `dense_rag` *(sliding + `bge-small` + BM25)* | 38/58 (65.5%) | 171,614 | 441.2 s | Trailed zero-ML Coldpage by 5 items at 40× CPU cost. Dropped. |

*(GPU wall times from those earlier split runs overlapped with another GPU job and are intentionally omitted here; CPU indexing times are deterministic.)*

## 2. External LoCoMo-MC10 (`Percena/locomo-mc10`, 50 stratified 10-way questions, idle GPU)

Conversations are 13k–26k tokens (10 questions per category: `single_hop`, `multi_hop`, `open_domain`, `temporal_reasoning`, `adversarial`; bounded cap: 5,000 tokens).

### `qwen2.5:7b` ([JSON](../benchmarks/results/locomo_qwen25_7b.json))

| Arm | **Accuracy** | Non-adversarial (40) | Peak prompt | Total tokens | **Tokens / correct** | Wall time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Coldpage** | **38/50 (76.0%)** | **32/40 (80.0%)** | **3,244** | **127,836** | **3,364** | **122.7 s** |
| `naive_rag` | 32/50 (64.0%) | 28/40 (70.0%) | 3,256 | 150,402 | 4,700 | 130.2 s |
| `full` *(unbounded)* | 28/50 (56.0%) | 26/40 (65.0%) | 25,714 | 1,109,316 | 39,618 | 866.3 s |
| `sliding` | 25/50 (50.0%) | 18/40 (45.0%) | 4,164 | 196,874 | 7,875 | 128.9 s |

### `llama3.2:3b` ([JSON](../benchmarks/results/locomo_llama32_3b.json))

| Arm | **Accuracy** | Non-adversarial (40) | Peak prompt | Total tokens | **Tokens / correct** | Wall time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Coldpage** | 27/50 (54.0%) | 26/40 (65.0%) | **3,209** | **126,286** | **4,677** | **55.0 s** |
| `naive_rag` | **29/50 (58.0%)** | **28/40 (70.0%)** | 3,226 | 149,089 | 5,141 | 59.7 s |
| `full` *(unbounded)* | 26/50 (52.0%) | 25/40 (62.5%) | 25,475 | 1,099,016 | 42,270 | 510.4 s |
| `sliding` | 16/50 (32.0%) | 13/40 (32.5%) | 4,144 | 195,715 | 12,232 | 62.4 s |

## 3. Continuous 113-message multi-topic chat (idle GPU, ≤10k cap)

11 sequential questions at the end of one continuous 113-message conversation (~30k tokens across 5 topics). Unlike single-question Q&A benchmarks, this tests real turn-by-turn KV prefix reuse.

| Model | Arm | **Score** | Peak prompt | Total tokens | Wall time | Middleware CPU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`llama3.2:3b`** ([JSON](../benchmarks/results/long_conversation_llama32_3b.json)) | **Coldpage** | **11/11** | **3,871** | **40,577** | **11.5 s** | 120.1 ms |
| | `naive_rag` | 11/11 | 5,305 | 56,794 | 19.1 s | 308.2 ms |
| | `sliding` | 0/11 | 6,137 | 65,619 | 19.4 s | 0.2 ms |
| | `full` | 11/11 | 28,954 | 316,585 | 79.6 s | 0.0 ms |
| **`qwen2.5:7b`** ([JSON](../benchmarks/results/long_conversation_qwen25_7b.json)) | **Coldpage** | **11/11** | **4,028** | **42,277** | **22.5 s** | 94.5 ms |
| | `naive_rag` | 11/11 | 5,500 | 59,075 | 40.7 s | 273.2 ms |
| | `sliding` | 0/11 | 6,384 | 68,208 | 37.2 s | 0.2 ms |
| | `full` | 11/11 | 30,066 | 328,761 | 130.3 s | 0.0 ms |

## 4. Multi-phase coding-agent loop (`benchmarks/agent_long_task/`, early 2-seed run)

A 12-phase tool-calling session in a generated Python repo where earlier docs and incident logs are removed mid-session so the model must rely on memory (oracle grader verified `60/60` phases, `20/20` memory phases, `25/25` final checks across seeds 1–5).

On a 26B local model (8,000-token cap for bounded arms; [JSON](../benchmarks/results/agent_long_task_inkling.json)):
- **Seed 1:** `full` **12/12** (`4/4` memory) · `epistemic` (`--preset agent`) **10/12** (`3/4`) · `paged` (`--no-epistemic`) 7/12 (`1/4`) · `sliding` 6/12 (`1/4`) · `naive_rag` 4/12 (`0/4`).
- **Seed 2:** `epistemic` **11/12** (`3/4`) · `paged` 8/12 (`1/4`).

*Caveat:* Only 2 seeds have been run so far (seed 3 and the `truncate` baseline are still pending). This early split is why `--preset default` (chat) leaves `--epistemic` off while `--preset agent` (long tool-calling coding loops) turns `--epistemic` on.

## 5. Qwen4-35B-A3B on llama.cpp

**Setup:** Unsloth `UD-Q4_K_XL` GGUF (24.7 GB core file + 11.5 GB n-gram table), `llama-server` b12977 on an Apple M4 Pro 48 GB, f16 KV cache, one slot, `-ngl 999 -fa on -ot per_layer_token_embd=CPU`. MTP (`--spec-type draft-mtp --spec-draft-n-max 2`) is on except where a table says otherwise. Model files were on the internal SSD.

**Why this model behaves differently:** 30 of its 40 layers are Gated DeltaNet layers with a fixed-size state, and the other 10 use sparse attention with 2 KV heads that reads about 2,048 selected tokens per step. Context therefore costs little memory and little decode speed even at 100k+ tokens. Reading a prompt from scratch is still about 2.3 ms per token, which is where the time goes.

### 5.1 Raw speed and memory, no Coldpage ([JSONL](../benchmarks/results/weight_paging/qwen4_q4kxl.jsonl), [runner](../benchmarks/weight_paging/run.py))

Each configuration started from an empty file cache (`purge`), 32k context.

| Test | MTP off | MTP on | MTP draft acceptance |
| :--- | :---: | :---: | :---: |
| Decode, 512-token coding reply | 43.6 tok/s | **57.6 tok/s** | 76.5% |
| Decode, same prompt varied | 44.1 tok/s | **57.2 tok/s** | 75.4% |
| Decode, 4,096-token HTML/canvas page | 42.4 tok/s | **55.2 tok/s** | 73.5% |
| Prefill, 20,369-token prompt | 433 tok/s | 416 tok/s | — |
| Load time | 11.1 s | 8.0 s | — |

Resident model memory after all tests, from `mincore()` on the memory-mapped GGUF files ([residency probe](../benchmarks/weight_paging/tensor_map.py)):

| Weights | Size | Resident (MTP off) | Resident (MTP on) |
| :--- | :---: | :---: | :---: |
| Routed experts (256 per layer × 41 layers) | 21.94 GB | 100% | 100% |
| Attention, DeltaNet, shared expert, norms | 2.05 GB | 100% | 100% |
| Token embedding + output | 0.70 GB | 99% | 99% |
| N-gram (engram) table | 11.52 GB | **0.93 GB (8.1%)** | **1.10 GB (9.6%)** |
| **Total** | 36.23 GB | **25.63 GB** | **25.80 GB** |

With `-ngl 999` llama.cpp copies every expert to the GPU at load, so no expert paging happens in these runs. The n-gram table is only memory-mapped, and after about 25k tokens of traffic less than a tenth of it was in RAM.

### 5.2 Long conversation ([JSON](../benchmarks/results/long_conversation_qwen4_35b_a3b.json))

The 113-message chat from section 3 (29,995 Qwen4 tokens; Coldpage's byte-based estimate says ~46.6k), 11 questions in one live conversation. "Cached" and "new" are llama-server's own counts of prompt tokens reused from its cache and processed fresh.

| Arm | Correct | Total time | First question | Later questions (each) |
| :--- | :---: | :---: | :---: | :---: |
| `full` | 11/11 | 75.5 s | 69.8 s, 29,982 new | ~0.55 s, ~30 new / ~30k cached |
| **Coldpage** (10k cap) | 11/11 | **21.3 s** | **8.7 s**, 3,596 new | ~1.2 s, ~220–600 new / ~3.5k cached |
| Coldpage + `--sticky-recall` | 11/11 | 25.1 s | 12.9 s, 5,402 new | ~1.1 s, ~130–1,000 new / 5–8k cached |
| `coldpage_hybrid` (48k/20k/64k) | — | — | — | not run: never evicts below 48k, so identical to `full` here |

- **Cold start:** Coldpage's first question was 8× faster than full context's.
- **Warm turns:** full context was cheaper. It only appends, so each later question processed ~30 new tokens; Coldpage re-sent its recall block every question.
- **Sticky recall did not help.** It was meant to keep Coldpage's prompts append-only for hybrid models, whose recurrent layers can only resume from saved checkpoints. llama-server reused Coldpage's ordinary prompts up to the changed recall block anyway, so sticky recall only made prompts longer. It stays available as `--sticky-recall`, off by default.

**Interleaved** (`--interleave --tag _interleaved`): an unrelated 18k-token conversation took a turn between every question. Both arms lost nothing: llama-server's in-memory prompt cache (`--cache-ram`, 8 GB default) restored each conversation with ~20 new tokens per switch. `full` 11/11 in 17.2 s (it also reused 26k tokens left from the previous run), Coldpage 11/11 in 20.9 s.

### 5.3 Restart with `--slot-cache` ([JSON](../benchmarks/results/slot_cache_restart_qwen4_35b_a3b.json), [script](../benchmarks/slot_cache/restart.py))

Question 1 of the 30k-token conversation, one turn of a different conversation (which makes the slot cache save the first one), a llama-server restart, then question 2:

| Question 2 after the restart | Prompt tokens cached / new | Time |
| :--- | :---: | :---: |
| Without slot cache | 0 / 30,050 | 70.7 s |
| **With `--slot-cache`** | **29,991 / 59** | **0.93 s** |

Saving the state took 311 ms and restoring it 223 ms. The saved file was 1,420 MB (about 47 KB per token: KV cache, DeltaNet state, sparse-attention index and MTP draft cache). After the restart the cache also detected that the slot no longer held the distractor conversation and skipped saving it (`stale_skips: 1`), so the empty slot never overwrote a saved file.

### 5.4 LongMemEval `knowledge-update`, 20 held-out chats ([JSON](../benchmarks/results/longmemeval_ku_qwen4_35b_a3b_heldout1.json))

Offset 1 of the section 1 data (the same 20 chats as `longmemeval_ku_qwen25_7b_heldout1.json`). Each chat is about 108k–112k Qwen4 tokens, which fits the model's window, so for the first time `full` can run. llama-server ran with `-c 163840 --cache-ram 0`, since every chat is a separate conversation.

| Arm | Correct (graded) | Correct (corrected) | Peak prompt | Total tokens | Total time | Per chat |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Coldpage** (6k cap) | **18/20 (90%)** | **18/20** | **4,459** | **52,535** | **127 s** | ~6 s |
| `full` | 16/20 (80%) | 17/20 | 114,934 | 2,223,511 | 5,449 s | ~4.5 min |
| `qwen2.5:7b` + Coldpage, same chats (for reference) | 15/20 (75%) | — | — | — | — | — |

The grader rejected one correct `full` reply (`031748ae`: asked for the team size at the start of a role and now, it answered "4 engineers … now 5", matching the reference). Prefill was 99.7% of `full`'s time (5,434 s of 5,449 s).

Where the arms disagreed:

| Chat | Reference | Coldpage | `full` | Failure |
| :--- | :--- | :--- | :--- | :--- |
| `2698e78f` | every week | ✓ every week | ✗ every two weeks | `full` used an outdated value |
| `618f13b2` | six | ✓ six | ✗ four | `full` used an outdated count |
| `7401057b` | two | ✓ two | ✗ UNKNOWN | `full` found an older contradicting mention and gave up |
| `c7dc5443` | 5-2 | ✗ 3-2 | ✓ 5-2 | Coldpage recalled an older page, not the latest |
| `eace081b` | Oahu | ✗ never specified | ✓ Oahu | Coldpage's BM25 recall missed the page |

**Reading:** similar accuracy (18 vs 17 of 20) at about 43× less time. The failure modes differ: `full`'s misses are knowledge-update confusion inside a 110k-token prompt, which comes from the model; Coldpage's are retrieval misses, which better recall in Coldpage can address. A one-question difference on 20 chats is not significant; all 58 held-out chats on both arms would be needed for a firm accuracy claim.

## 6. Benchmark tools

| Tool | What it does |
| :--- | :--- |
| [`benchmarks/ollama_shim.py`](../benchmarks/ollama_shim.py) | Serves Ollama's non-streaming `/api/chat` in front of any OpenAI-compatible server (e.g. llama-server), so every runner here works against llama.cpp unchanged. Translates sampling options, `think`, and tool calls, and adds llama-server's `cache_n` / `prompt_n` to each reply (optionally logged to JSONL with `--log`). |
| [`benchmarks/weight_paging/run.py`](../benchmarks/weight_paging/run.py) | Starts llama-server with given flags and records load time, decode (short, varied, long), prefill, MTP acceptance, memory and per-group residency. `--purge` starts from an empty file cache. |
| [`benchmarks/weight_paging/tensor_map.py`](../benchmarks/weight_paging/tensor_map.py) | Maps every GGUF tensor, and each MoE expert inside a layer, to its byte range and reports how much of each is resident in RAM. Needs `pip install -e ".[bench]"`. |
| [`benchmarks/weight_paging/residency.py`](../benchmarks/weight_paging/residency.py) | `mincore()` page-cache residency for any file. |
| [`benchmarks/slot_cache/restart.py`](../benchmarks/slot_cache/restart.py) | The restart test in 5.3, with and without `--restore`. |
| `benchmarks/long_conversation/run.py --interleave` | Sends an unrelated ~18k-token conversation between questions; `--slot-cache DIR` routes requests through `coldpage.slots.SlotCache`. |
