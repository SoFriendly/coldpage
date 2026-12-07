# Continuous Long-Conversation Benchmark

All four arms answer 11 sequential questions at the end of one continuous 113-message multi-topic conversation (~30k tokens across five topics: product ops, lab notes, offsite logistics, API design, and compliance). Bounded arms use a 10,000-token ceiling.

## Idle-GPU scale sweep (`llama3.2:3b` and `qwen2.5:7b`)

| Model | Arm | **Score** | Peak prompt | Total tokens | Tokens / correct | Wall time | Middleware CPU |
|---|---|---:|---:|---:|---:|---:|---:|
| **`llama3.2:3b`** ([JSON](../results/long_conversation_llama32_3b.json)) | **`coldpage`** | **11/11** | **3,871** | **40,577** | **3,689** | **11.5 s** | 120.1 ms |
| | `naive_rag` | 11/11 | 5,305 | 56,794 | 5,163 | 19.1 s | 308.2 ms |
| | `sliding` | 0/11 | 6,137 | 65,619 | — | 19.4 s | 0.2 ms |
| | `full` | 11/11 | 28,954 | 316,585 | 28,780 | 79.6 s | 0.0 ms |
| **`qwen2.5:7b`** ([JSON](../results/long_conversation_qwen25_7b.json)) | **`coldpage`** | **11/11** | **4,028** | **42,277** | **3,843** | **22.5 s** | 94.5 ms |
| | `naive_rag` | 11/11 | 5,500 | 59,075 | 5,370 | 40.7 s | 273.2 ms |
| | `sliding` | 0/11 | 6,384 | 68,208 | — | 37.2 s | 0.2 ms |
| | `full` | 11/11 | 30,066 | 328,761 | 29,887 | 130.3 s | 0.0 ms |

## Why Coldpage ran 40%–45% faster than `naive_rag`

Coldpage leaves Zone 1 untouched, evicts Zone 2 in batches rather than on every turn, and appends transient Zone 3 recalls strictly at the tail — so Ollama's KV prefix cache stays warm across turns. Sliding windows shift their earliest message as the conversation grows, invalidating the cached prefix on every turn.

## Scope and limits

- Authored 113-message synthetic conversation (`temperature: 0`, `seed: 42`, `think: false`). Use [benchmarks/external/](../external/README.md) for external public datasets (LongMemEval and LoCoMo-MC10).

## Reproduce locally

```sh
python -u benchmarks/long_conversation/run.py \
  --model qwen2.5:7b \
  --arms coldpage naive_rag sliding full \
  --budget 10000 \
  --out benchmarks/results/long_conversation_qwen25_7b.json
```
