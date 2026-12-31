# Two-pass Cauchy–Schwarz search

Exact top-k selection for model inference, with most of the scoring done on a 4-bit copy of the weights.

Several steps of inference score every candidate and keep only the best few: the output head scores about 150,000
vocabulary rows to emit one token, a sparse-attention indexer scores tens of thousands of keys to keep 512, an
embedding search scores every passage to return ten. This repository returns the same winners with less work:

1. Pass 1 scores every candidate with a low-bit copy (4 to 8 bits per value).
2. A certified error bound says which candidates cannot be among the best: the Cauchy–Schwarz inequality per group
   of dimensions, with every floating-point rounding step accounted for.
3. Pass 2 scores only the remaining candidates at native precision.

The ids that come out are those of a full native scan. The model's weights are not changed; the low-bit copy is
extra data. The method is not new ([docs/PRIOR_ART.md](docs/PRIOR_ART.md)). What is offered here is one tested code
base that applies it in four places, says what is guaranteed, and reports where it helps and where it does not.

## Results

Measured from 28 to 30 December 2026 on an RTX 4090 Laptop GPU and on rented L4, L40S and H200 GPUs, on data
captured from models and public data sets. Every number comes from a record in [results/](results/README.md);
[docs/RESULTS.md](docs/RESULTS.md) has the full tables, the terms and the limits.

| Where | Result | The same answer? | Record |
|---|---|---|---|
| Output head, kernel alone | 2.8–3.4× faster than a BF16 matmul (436–534 µs against 1,421–1,485 µs) | 0 errors on 14,386 captured states | `headbench-20261228-203958-9f3284` |
| Output head inside vLLM | −5.6% time per output token | 4 of 292,727 tokens differ from vLLM's head; all 4 are the pinned scorer's | `e2e-20261228-222154-96cd00`, `e2e-20261228-224151-2df282` |
| Speculative decoding inside vLLM | −4.8% (laptop) and −5.7% (L40S) time per output token | 2 and 5 of about 156,000 tokens differ; all are the pinned scorer's | `e2e-20261229-135320-5a282e`, `e2e-20261229-221927-13e4c5` |
| Embedding search, top-1 of 1,048,576 | 3.7–3.8× faster than a BF16 matmul; 3.5–5.4× faster than FAISS's exact GPU search | The BF16 scan's passage, which is below the true best on 28 of 1,024 queries | `retrieval-20261229-210839-7a8d40`, `faiss-20261229-162405-4a6156` |
| GPU energy per output token | −5.5% | As in the vLLM rows | `e2e-20261229-103726-06a727` |
| Sparse-attention indexer (bytes modelled, nothing timed) | 0.79× the bytes of a BF16 scan with 4 bits, 0.51× with 6 | The same 512 blocks on 1,920 captured rows | `indexerturned-20261229-195955-4bbdbd` |

Where it does little, or loses:

- A kernel that is three times faster moves a served token by about 6%: the head is about 1.4 ms of a 17 ms step.
- Inside vLLM an approximate INT4 head is as fast (two-pass was 0.3% to 0.5% slower). What two-pass keeps is the
  token stream: 4 of 292,727 tokens differ from vLLM's head, against 4,646 of 292,723 for round-to-nearest INT4.
- In retrieval the answer is a BF16 scorer's, not an FP32 one's. FAISS returned a best passage on every query.
- It can be slower than a plain scan: 630 µs against 461 µs on synthetic embeddings without structure
  (`retrieval-20261228-205643-273860`).
- A rotated first pass helps retrieval on a large corpus and is a loss on the output head and on the indexer.
- On the indexer a 4-bit first pass prunes poorly on captured tensors, and no indexer kernel exists.

## What "exact" means

The selected ids equal those of one named native scorer with one named tie rule: higher score first, then the lower
id. It is not a claim that the model's later numbers are bit-identical, and it is not an approximation with good
recall: a row that cannot be certified falls back to the full native scan, and fallbacks are counted. Two scorers
of the same formula can round a near-tie differently, so the native arithmetic is pinned (`tpc/arith.py`) and
disagreements with other scorers are counted. [docs/METHOD.md](docs/METHOD.md) has the bound and its proofs.

## Try it

Without a GPU, the tests and any recorded run printed again from its record:

```bash
uv venv --python 3.12 .venv-cpu
uv pip install --python .venv-cpu/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.14.0
uv pip install --python .venv-cpu/bin/python numpy==2.3.5 pytest==9.2.0
.venv-cpu/bin/python -m pytest -q
.venv-cpu/bin/python -m tpc.bench.head report --run headbench-20261228-203958-9f3284
```

With an NVIDIA GPU (driver 580 or newer), the pinned environment and a short run of every path:

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.lock
.venv/bin/python -m tpc.bench.suite --tier smoke --model Qwen/Qwen3-0.6B
```

In your own code:

```python
from tpc.linear import LinearIndex

index = LinearIndex(weights)           # [N, K] in BF16, FP16 or FP32; builds the INT4 copy and error norms
found = index.search(queries, k=10)    # found.ids [M, 10]: the same ids as index.reference(queries, 10)
```

[how-to-repro.md](how-to-repro.md) goes through every result, on your own NVIDIA GPU or on a rented one (Modal): the
command, the time it needs and the record to compare with.

## Where things are

| Path | Contents |
|---|---|
| `tpc/`, `tpc/head/` | The library, the Triton kernels and the vLLM 0.35.0 plugin |
| `tpc/bench/`, `tpc/e2e/`, `cloud/` | Gates, benchmarks, the end-to-end vLLM runs, and the same on rented GPUs |
| `tests/` | About 790 tests, including variants with a term of the bound removed, which must be caught |
| `results/`, `traces/` | Append-only records behind every number, and the request traces of the serving runs |
| [docs/](docs/) | [Results](docs/RESULTS.md), [method](docs/METHOD.md), [prior art](docs/PRIOR_ART.md), [the two indexers](docs/QWEN_VS_DEEPSEEK.md), [open work](docs/ROADMAP.md) |
| [CONTRIBUTING.md](CONTRIBUTING.md), [worklog.md](worklog.md) | The rules a measurement follows, and the lab notebook |

## Limits

One model family (Qwen3-4B, with Qwen3-0.6B as draft) and two GPU types for serving. The head kernel is top-1, BF16
and greedy; sampling takes vLLM's own path. The plugin works with vLLM 0.35.0 only. Retrieval is one corpus and one
embedding model. The indexer evidence is one model and three documents. Nothing here is claimed as new.

## Licence

Apache-2.0. The request traces in `traces/` are sampled from GSM8K and SVAMP (both MIT licence).
