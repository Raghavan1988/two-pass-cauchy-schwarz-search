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

Measured from 28 to 31 December 2026 on an RTX 4090 Laptop GPU and on rented L4, L40S and H200 GPUs, on data
captured from models and public data sets. Every number comes from a record in [results/](results/README.md);
[docs/RESULTS.md](docs/RESULTS.md) has the full tables, the terms and the limits.

| Where | Result | The same answer? | Record |
|---|---|---|---|
| Output head, kernel alone | 3.0–3.4× faster than a BF16 matmul up to batch 16 (433–498 µs against 1,419–1,481 µs); level at batch 64 | 0 errors on 14,386 captured states | `headbench-20261230-225836-459f29` |
| Output head inside vLLM | −5.6% time per output token | 4 of 292,727 tokens differ from vLLM's head, all 4 the pinned scorer's; in a later run 1 of 3 was not | `e2e-20261230-233921-78cee4`, `e2e-20261228-224151-2df282`, `e2e-20261231-004912-7cd35f` |
| Speculative decoding inside vLLM | −4.9% (laptop) and −5.7% (L40S) time per output token | 1 and 2 of about 156,000 tokens differ; all are the pinned scorer's | `e2e-20261230-235913-f18b4e`, `e2e-20261231-065642-5d3d49` |
| Embedding search, top-1 of 1,048,576 | 3.4–3.8× faster than a BF16 matmul; 3.5–5.4× faster than FAISS's exact GPU search, over every query | The BF16 scan's passage, which is below the true best on 28 of 1,024 queries | `turned-20261230-232626-b43bc3`, `turned-20261231-070621-bf9fdd`, `faiss-20261230-232029-2c7bfc` |
| GPU energy per output token | −5.5% (the watts do not change, the time does) | As in the vLLM rows; this series has no verify run of its own | `e2e-20261229-103726-06a727` |
| Sparse-attention indexer (bytes modelled, nothing timed) | 0.79× the bytes of a BF16 scan with 4 bits, 0.51× with 6 | The same 512 blocks on 1,920 captured rows | `indexerturned-20261229-195955-4bbdbd` |

Where it does little, or loses:

- A kernel that is three times faster moves a served token by about 6%: the head is about 1.4 ms of a 17 ms step.
- Inside vLLM a calibrated INT4 head is 0.5% faster than two-pass, and approximate: it differs from vLLM's head
  on 1,745 of 293,778 tokens, where two-pass differs on 3 of 292,602.
- In retrieval the answer is a BF16 scorer's, not an FP32 one's. FAISS returned a best passage on every query.
- It can be slower than a plain scan: the head is level with the BF16 head at batch 64 and 0.56× at batch 128,
  and on synthetic embeddings without structure it took 630 µs against 461 µs (`retrieval-20261228-205643-273860`).
- A rotated first pass helps retrieval on a large corpus and is a loss on the output head and on the indexer.
- On the indexer a 4-bit first pass prunes poorly on captured tensors, and no indexer kernel exists.

## What "exact" means

The selected ids equal those of one named native scorer with one named tie rule: higher score first, then the lower
id. For the kernels that scorer is the kernel's own full scan, and the serving gate checks it on every row; for the
PyTorch searches it is the fixed tree sum of `tpc/arith.py`. The two can round a score at a midpoint differently: on
1 of 292,602 served tokens they did (`e2egate-20261231-011439-46b961`), and such tokens are counted. A row that
cannot be certified takes the full scan and is counted. The numeric range is in [docs/METHOD.md](docs/METHOD.md).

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
| `tests/` | About 850 tests, including variants with a term of the bound removed, which must be caught |
| `results/`, `traces/` | Append-only records behind every number, and the request traces of the serving runs |
| [docs/](docs/) | [Results](docs/RESULTS.md), [method](docs/METHOD.md), [prior art](docs/PRIOR_ART.md), [the two indexers](docs/QWEN_VS_DEEPSEEK.md), [open work](docs/ROADMAP.md) |
| [CONTRIBUTING.md](CONTRIBUTING.md), [worklog.md](worklog.md) | The rules a measurement follows, and the lab notebook |

## Limits

One model family (Qwen3-4B, with Qwen3-0.6B as draft) and two GPU types for serving. The head kernel is top-1, BF16
and greedy, and faster only up to about batch 48; sampling takes vLLM's own path. The plugin works with vLLM 0.35.0
only. Retrieval is one corpus and one embedding model, the indexer one model and three documents. Nothing is claimed as new.

## Licence

Apache-2.0. The request traces in `traces/` are sampled from GSM8K and SVAMP (both MIT licence).
