# External Hugging Face Benchmarks (LongMemEval & LoCoMo-MC10)

Pass dataset paths with `--data /path/to/file.json` or via `COLDPAGE_LONGMEMEVAL_DATA` / `COLDPAGE_LOCOMO_DATA`.

## 1. LongMemEval `knowledge-update` (`xiaowu0162/longmemeval-cleaned`, 58 untouched held-out items)

Clean idle-GPU rerun (`qwen2.5:7b`, warmed model, ≤6,000-token cap, ~115k tokens/chat — [`longmemeval_heldout58_qwen25_7b.json`](../results/longmemeval_heldout58_qwen25_7b.json)):

| Arm | Answerable (52) | Abstention `_abs` (6) | **Total (58)** | Peak prompt | Total tokens | Tokens / correct | GPU wall | CPU overhead | **Total E2E** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`coldpage`** (BM25 + chronological hint, 0 ML) | **37/52 (71.2%)** | **6/6** | **43/58 (74.1%)** | 4,413 | **147,830** | **3,438** | **403.5 s** | 10.9 s | **414.4 s** |
| **`naive_rag`** (sliding + BM25) | 33/52 (63.5%) | 5/6 | 38/58 (65.5%) | **3,736** | 170,914 | 4,498 | 469.1 s | **5.6 s** | 474.7 s |
| **`sliding`** (window only) | 3/52 (5.8%) | 6/6 | 9/58 (15.5%) | 4,828 | 239,527 | 26,614 | 667.4 s | 0.0 s | 667.4 s |

Reproduce:

```sh
python -u benchmarks/external/run_longmemeval.py \
  --data /path/to/longmemeval_s_cleaned.json \
  --model qwen2.5:7b \
  --heldout-all \
  --arms coldpage naive_rag sliding \
  --budget 6000 \
  --out benchmarks/results/longmemeval_heldout58_qwen25_7b.json
```

Earlier per-split ablations (including the dropped ONNX `bge-small` / DeBERTa NLI arms) are preserved in `benchmarks/results/longmemeval_ku_qwen25_7b*.json` and summarized in [docs/BENCHMARKS.md](../../docs/BENCHMARKS.md).

## 2. LoCoMo-MC10 (`Percena/locomo-mc10`, 50 stratified questions, 10 per category)

10-way multiple-choice questions over ~13k–26k token multi-session conversations (bounded cap: 5,000 tokens, idle GPU).

### `qwen2.5:7b` ([JSON](../results/locomo_qwen25_7b.json))

| Arm | Accuracy | Non-adversarial (40 Qs) | Peak prompt | Total tokens | Tokens / correct | Wall time |
|---|---:|---:|---:|---:|---:|---:|
| **`coldpage`** | **38/50 (76.0%)** | **32/40 (80.0%)** | **3,244** | **127,836** | **3,364** | **122.7 s** |
| **`naive_rag`** | 32/50 (64.0%) | 28/40 (70.0%) | 3,256 | 150,402 | 4,700 | 130.2 s |
| **`full`** (unbounded 13k–26k) | 28/50 (56.0%) | 26/40 (65.0%) | 25,714 | 1,109,316 | 39,618 | 866.3 s |
| **`sliding`** | 25/50 (50.0%) | 18/40 (45.0%) | 4,164 | 196,874 | 7,875 | 128.9 s |

### `llama3.2:3b` ([JSON](../results/locomo_llama32_3b.json))

| Arm | Accuracy | Non-adversarial (40 Qs) | Peak prompt | Total tokens | Tokens / correct | Wall time |
|---|---:|---:|---:|---:|---:|---:|
| **`coldpage`** | 27/50 (54.0%) | 26/40 (65.0%) | **3,209** | **126,286** | **4,677** | **55.0 s** |
| **`naive_rag`** | **29/50 (58.0%)** | **28/40 (70.0%)** | 3,226 | 149,089 | 5,141 | 59.7 s |
| **`full`** (unbounded 13k–26k) | 26/50 (52.0%) | 25/40 (62.5%) | 25,475 | 1,099,016 | 42,270 | 510.4 s |
| **`sliding`** | 16/50 (32.0%) | 13/40 (32.5%) | 4,144 | 195,715 | 12,232 | 62.4 s |

Reproduce:

```sh
python -u benchmarks/external/run_locomo.py \
  --data /path/to/locomo_mc10_with_name.json \
  --model qwen2.5:7b \
  --per-type 10 \
  --arms coldpage naive_rag sliding full \
  --budget 5000 \
  --out benchmarks/results/locomo_qwen25_7b.json
```
