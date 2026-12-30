# Two-pass Cauchy–Schwarz search

Many steps in language-model inference score every candidate and keep only the best few: the output head keeps one
token of 150,000, a sparse-attention indexer keeps a few hundred keys of many thousands. This repository computes
those "best few" **exactly, with less work**:

1. **Pass 1** scores every candidate with a small low-bit copy (4 to 8 bits per value).
2. A **certified error bound** (the Cauchy–Schwarz inequality, with floating-point rounding accounted for) shows
   which candidates cannot be among the best.
3. **Pass 2** scores only the remaining candidates at native precision.

The selected ids are the same as a full native scan would give. Model weights are never changed.

The method itself is not new ([docs/PRIOR_ART.md](docs/PRIOR_ART.md)). What this repository adds is one tested code
base that applies it to four places, says precisely what is guaranteed, and measures where it helps and where it
does not.

## Results at a glance

Measured on 2026-12-28 and 2026-12-29 on one NVIDIA GeForce RTX 4090 Laptop GPU (16 GB), and on a Modal L40S where a row says so. "Real" means hidden states captured from
Qwen3-4B on 64 GSM8K questions (14,386 states, output head 151,936 × 2,560).

| Application | Data | Same answer as the native scan | Result |
|---|---|---|---|
| Output head, kernel alone | Real | 0 errors on 14,386 states | 436–534 µs against 1,421–1,485 µs for the BF16 head: **2.8–3.4× faster** |
| Output head inside vLLM 0.35.0 | Real requests, held-out prompts | 4 of 292,727 tokens differ from vLLM's own head; all 4 equal the pinned native scorer | Time per output token **−5.6%**, tokens per second +6.1%. Level with Marlin INT4 (within 0.3%), which lost 1.8 points of GSM8K accuracy; two-pass lost none |
| Speculative verification step | Real | 0 wrong targets of 256 | 451–471 µs against 1,407–1,441 µs: **about 3.1× faster** |
| Speculative decoding inside vLLM 0.35.0, draft and verification heads | Real requests, held-out prompts | 2 to 5 of about 156,000 verification tokens differ from vLLM's own head; all equal the pinned native scorer | Time per output token **−4.8%** (laptop) and **−5.7%** (Modal L40S) |
| Embedding search, top-1 | Synthetic | Exact in every setting | 4.1–4.5× faster when neighbours stand out. **0.73× (slower)** on structureless data at batch 16 |
| Embedding search, top-1, 1,048,576 passages | Real embeddings, Modal L40S | Exact on every searched query | 3.7–3.8× faster than a BF16 matmul. With the first pass in fitted axes: 6.8–8.7×, reading 0.38× the bytes. **0.88× (slower)** at batch 16 when it reads too little |
| The same corpus against FAISS's exact GPU search | Real embeddings, laptop GPU and Modal L40S | Exact against the pinned BF16 scorer on every query. **That scorer's passage scores below the true best on 28 of 1,024 queries** (by at most 0.36%); FAISS's on none | Faster than FAISS with FP16 storage by 3.5–5.4× (laptop) and 3.9–4.3× (L40S); with the first pass in turned axes 8.0–11.1× and 8.4–8.6×. GPU energy per query at batch 1 on the laptop: 101 and 44 mJ against 356 |
| GPU energy per output token inside vLLM | Real requests | As in the vLLM rows above | **−5.5%** on GSM8K (laptop); with a draft model −4.7% (laptop) and −5.2% (Modal L40S). The watts do not change, the time does |
| Sparse-attention indexer | Queries and keys captured from Qwen4-35B-A3B (3 documents of 131,072 tokens), and synthetic | Exact on all 1,920 captured rows in every setting, and in all 340 synthetic combinations | No kernel yet, so no latency; bytes read are a model. On captured tensors against a BF16 scan: **0.79× with a 4-bit first pass** (far weaker than the 0.31–0.52× on synthetic tensors), 0.51× with 6 bits. **A first pass in fitted axes read 1.05× the bytes of the best plain one (a loss)** |

In short: the selected ids equalled the pinned native scan everywhere it was tested. It is clearly faster where the
winner stands apart from the rest, and marginal or slower where scores crowd together or the native values are
already small. Inside vLLM it is **not** token-identical to vLLM's own head: about one token in 73,000 is a rounding
near-tie that the two scorers settle differently (see "Inside vLLM" below).

## What "exact" means

The selected ids equal those of **one named native scorer with one named tie rule** (higher score first, then
lower id). That is the whole claim.

- It is not a claim that every later number in the model is bit-identical.
- It is not an approximation with good recall: no candidate is ever dropped on a guess. A row that cannot be
  certified falls back to the full native scan, and fallbacks are counted.
- Two scorers of the same formula that add in a different order can round a near-tie differently. The repository
  therefore pins the native arithmetic and counts disagreements with other scorers instead of assuming none. This
  was observed: 4 of 292,727 tokens differed from vLLM's matmul head, and in all 4 the two-pass head returned the
  pinned scorer's token.

- **In retrieval the pinned scorer is a BF16 scorer, and there it is a real limit.** An output head's logits are BF16
  in the model itself. Embeddings are normally searched in FP32. A BF16 score has 8 significant bits, so close
  passages tie and the lower id wins: on 1,048,576 real passages the pinned scorer's passage scored below the true
  best on 28 of 1,024 queries, by 0.17% on average and 0.36% at most (`faiss-20261229-162405-4a6156`). The kernels
  reproduce that scorer on every query. They do not reproduce an FP32 scan such as FAISS's.

[docs/METHOD.md](docs/METHOD.md) has the bound, the two selection rules with their proofs, and the rounding terms.

## Output head

The Triton kernel in `tpc/head/kernel.py` reads an INT4 copy of the head (0.205 GB instead of 0.778 GB), finds the
leading token, and re-scores in BF16 only the blocks of 16 tokens that the bound cannot rule out: on average 11 of
9,496 blocks per row (p99: 159, largest: 4,114).

**Correctness** (run `headcheck-20261228-203950-b1c599`, `headadv-20261228-205029-92a38d`):

- 0 pruning errors and 0 invalid ids on all 14,386 real states, at batch sizes 1 to 16.
- The adversarial suite passed on 186,361 rows: quantization-error vectors as queries, near-ties, inputs scaled from
  2⁻¹⁰⁰ to 2¹⁰⁰, non-finite rows. All 7 deliberately weakened variants of the bound were caught.

**Latency of the head alone**, mean microseconds per call over 50 different batches of real states
(run `headbench-20261228-203958-9f3284`, clock not pinned):

| Batch | BF16 head | Two-pass | Speed-up | Marlin FP8 | Marlin INT4 |
|---|---|---|---|---|---|
| 1 | 1,467 | 436 | 3.37× | 717 | 387 |
| 4 | 1,421 | 453 | 3.14× | 731 | 399 |
| 8 | 1,443 | 485 | 2.98× | 747 | 413 |
| 16 | 1,485 | 534 | 2.78× | 782 | 471 |

| Batch 16, 800 tokens | BF16 head | Two-pass | Marlin FP8 | Marlin INT4 |
|---|---|---|---|---|
| Same token as the BF16 head | 800 | 800 | 796 | 783 |

Marlin FP8 and INT4 are vLLM's quantized matmul kernels used as approximate heads. INT4 is slightly faster than
two-pass, and wrong on 17 of 800 tokens.

Two caveats:

- **Clock.** This GPU runs at its 115 W power cap, so each implementation settles at its own clock. With the clock
  pinned at 660 MHz for all of them (run `headbench-20261228-210019-e4d831`) two-pass takes 716–799 µs against
  1,964–2,057 µs: 2.5–2.8×. Those figures match the earlier project this kernel came from.
- **Tail.** Two-pass has a wider tail than the plain head. At batch 16 its p50, p95 and p99 per call are 498, 596
  and 638 µs; the BF16 head stays within 1,486–1,503 µs.

**Inside vLLM** (`tpc/head/plugin/`, run series `e2e-20261228-210622-0b84a9`): Qwen3-4B, 64 requests from the fixed
trace, 8 in flight, up to 256 output tokens, two server runs per arm in alternating order.

| | Stock head | Two-pass head | Change |
|---|---|---|---|
| Time per output token, p50 | 17.16 ms | 16.20 ms | −5.6% |
| Time per output token, p95 | 17.31 ms | 16.36 ms | −5.5% |
| Decode step, timed on the GPU inside the server | 16.90 ms | 15.94 ms | −5.7% |
| Output tokens per second | 432 | 458 | +6.0% |
| Time to first token, p50 | 59–67 ms | 55–65 ms | Ranges overlap: no measured change |

- The head is about 1.4 ms of a 17 ms decode step, so removing 1 ms of it moves the whole step by about 6%.
- In a separate verify run, vLLM's own head ran next to the kernel and the last saved counters showed 0 different
  tokens in 1,796 steps. That version of the plugin saved its counters periodically and counted steps, not tokens,
  so this does not show that every token was compared. The held-out runs below count every row. In the timed runs
  3,592 steps used the kernel and 8 fell back (4 per server, during start-up).
- The plugin handles plain greedy batches only. Sampling, logprobs, penalties, grammars and draft tokens fall back to
  vLLM's own path.

### Held-out prompts, and Marlin INT4 as a head

The 1,119 GSM8K test questions that were not in the development trace (`traces/gsm8k_heldout.jsonl`), with four
heads: vLLM's own (stock), two-pass, vLLM's Marlin kernel over a round-to-nearest INT4 copy of the head
(approximate, no calibration), and a plain BF16 matmul through the plugin (a control for the plugin's own effect).

**Latency** (run series `e2e-20261228-222154-96cd00`): 128 requests, 8 in flight, up to 256 tokens, 3 server runs
per head in rotating order, clock not pinned (1,611 to 1,651 MHz).

| Head | Time per output token, p50 | p95 | Decode step | Tokens per second | KV cache, tokens |
|---|---|---|---|---|---|
| Stock | 17.224 ms | 17.414 ms | 16.973 ms | 443 | 31,744 |
| Two-pass | 16.253 ms | 16.436 ms | 15.992 ms | 470 | 30,208 |
| Marlin INT4 (approximate) | 16.206 ms | 16.365 ms | 15.944 ms | 474 | 30,208 |
| Plain BF16 through the plugin | 17.259 ms | 17.423 ms | 16.984 ms | 442 | 31,744 |

- Two-pass against stock: −5.6% time per output token, the same as on the development trace.
- **Two-pass against Marlin INT4: +0.3% (slower).** The 13–17% gap of the kernel benchmark is 0.05 ms of a 16 ms
  step in serving.
- The control is level with stock (+0.2%, runs overlap), so the gain comes from the kernel.
- Every generated token came from the head under test; 0 fallback steps.
- The two quantized heads leave 4.8% less memory for the KV cache (30,208 against 31,744 tokens).

**Accuracy** (run series `e2e-20261228-224151-2df282`): all 1,119 questions, up to 512 tokens, one run per head and
a second stock run to show the run-to-run noise. Other jobs ran beside this series, so its timings are not used.

| Head | Correct of 1,119 | Changed against stock run 1 (lost / gained) | Sign test | Tokens that differ from vLLM's own head |
|---|---|---|---|---|
| Stock, run 1 | 1,026 (91.7%) | | | |
| Stock, run 2 | 1,025 (91.6%) | 11 / 10 | p = 1.00 | |
| Two-pass | 1,025 (91.6%) | 9 / 8 | p = 1.00 | 4 of 292,727 (0.0014%) |
| Marlin INT4 | 1,006 (89.9%) | 34 / 14 | p = 0.01 | 4,646 of 292,723 (1.59%) |

- **At equal speed, Marlin INT4 lost 20 answers and two-pass stayed inside the noise of two stock runs.**
- Limits: one run per head, one dataset, one model. A calibrated INT4 head may lose less than this
  round-to-nearest one.
- **Two-pass is not token-identical to vLLM's head.** The 4 differing tokens were re-scored on the CPU
  (`e2ereplay-20261228-235745-1550d6`, GATE PASS): in all 4 the two-pass head returned the pinned native scorer's
  token. Each is a score within 0.00004 of a BF16 rounding midpoint that vLLM's matmul and the pinned scorer round
  to different sides. In FP64 the two-pass token has the higher score in 3 cases and vLLM's in 1.
- **The gate of a verify run** is therefore the replay, not a count of zero: every token that differs from vLLM's
  head is re-scored with the pinned scorer, and the run fails if the two-pass head disagrees with it in any case, or
  if more tokens differ than the plugin saved (64 per server). The count against vLLM's head is always reported as a
  number. Marlin INT4 is not gated this way; its count is its result
  ([docs/METHOD.md](docs/METHOD.md), "The serving gate"). The series above was run under the old check, which
  demanded zero and ended with an error; under the new gate it passes (`e2egate-20261229-073759-9708ba`).

### Can the first pass read fewer than 4 bits?

A work study on 1,024 captured states (`tpc/bench/head_bits.py`, `results/head_bits.jsonl`). It counts tokens and
models bytes read; it is an FP32 probe **without rounding terms, so it certifies nothing and measures no time**.

| First pass | Tokens left for a native score, mean, of 151,936 | Run |
|---|---|---|
| 4 bits, groups of 128 (the kernel's setting) | 10.0 | `headbits-20261228-221113-fa3bdf` |
| 3 bits | 8,256 | same |
| 2 bits | 147,077 | same |
| 3 bits after a rotation fitted to the hidden states | 1,142 (against 9,006 unrotated on the same split) | `headrotate-20261228-225054-eee8f7` |
| 3 bits after a random rotation | 26,818 | `headrotate-20261228-230208-de6c0e` |

- Fewer bits alone fail. A rotation onto the principal axes of the hidden states with more bits on the strong axes
  helps a lot; a random rotation hurts.
- With a 4-bit middle level for the survivors, the best setting that survives batching (about 3 bits, at least 2 per
  group) reads 0.81–0.83× the bytes of the present first pass at batch 1 to 16, with a dense rotation or with
  rotations inside blocks of 128 dimensions (`headcascade-20261228-234216-52092a`,
  `headcascade-20261228-234829-103849`). Lower budgets read **more** than today at batch 8 and above (2 bits on
  average: 1.16× and 1.28×), because the middle level must cover the survivors of every row in the batch.
- The rotation itself is cheap: 4–5 µs per call in blocks of 128, 20–27 µs dense, at a pinned 1,260 MHz
  (`headturn-20261228-233535-3c96aa`).
- **Tried with a kernel, and slower.** The kernel built for retrieval (`tpc/head/turned.py`: fitted axes, 4 bits for
  the leading groups, nothing for the rest) was run on this head with real hidden states
  (`turned-20261229-152145-5f3dcd`, laptop GPU, gate passed in every setting). Its best setting, 14 of 20 groups,
  takes 591 µs at batch 1 and 1,836 µs at batch 16, against 439 and 510 µs for the 4-bit head and 1,467 and 1,483 µs
  for the BF16 head. Leaving 6 of 20 groups unread raises the re-scored blocks from 11 to about 770 per token: hidden
  states concentrate far less than the retrieval queries did. The output head keeps the plain 4-bit first pass.
- A kernel with unequal widths per group, which the 18% above relies on, is **not built**: the head is about 0.5 ms
  of a 16 ms step, so 18% fewer bytes is at best about 0.6% of the time per token. Rotations and unequal bit budgets
  are prior art ([docs/PRIOR_ART.md](docs/PRIOR_ART.md)).

## Speculative verification

Greedy verification asks the target model's head for n + 1 argmaxes at consecutive positions: exactly the head at
batch n + 1. On real states (run `spec-20261228-205404-89d68c`):

| Draft tokens | BF16 head | Two-pass | Speed-up |
|---|---|---|---|
| 1 | 1,407 µs | 451 µs | 3.12× |
| 3 | 1,420 µs | 452 µs | 3.14× |
| 5 | 1,430 µs | 471 µs | 3.04× |
| 7 | 1,441 µs | 466 µs | 3.09× |

Using the draft token to set the pruning floor was tested and **does not help**. Vocabulary rows that still need a
native score, of 151,936 (PyTorch reference, 256 states, all targets exact):

| Where the floor comes from | Mean | p95 |
|---|---|---|
| The first pass's own leader | 7.8 | 27 |
| A right draft token alone | 7.7 | 27 |
| A wrong draft alone: the runner-up | 667 | 3,068 |
| A wrong draft alone: a random token | 151,851 | 151,936 |

The first pass already finds the right leader, and a wrong draft as the only seed can force a full scan.

### Inside vLLM, with a draft model

Qwen3-4B with Qwen3-0.6B as draft model and 3 draft tokens, greedy on both sides. The plugin handles the steps that
carry draft tokens: the target's head returns every verification argmax in one call, and the plugin then applies
vLLM's greedy rule (keep draft tokens while each equals the target's argmax, then emit the target's own token). The
draft model gets a second two-pass head over its own weights (151,936 × 1,024). 512 held-out GSM8K requests, up to
512 tokens, 8 in flight, 3 server runs per arm in rotating order, clock not pinned.

| Time per output token, p50, three runs | Stock | Two-pass, verification only | Two-pass, both heads |
|---|---|---|---|
| Laptop RTX 4090 (`e2e-20261229-135320-5a282e`) | 9.674, 9.725, 9.713 ms | 9.525, 9.532, 9.538 ms | 9.220, 9.255, 9.250 ms |
| Change of the median | | −1.9% | **−4.8%** |
| Modal L40S (`e2e-20261229-221927-13e4c5`) | 6.572, 6.571, 6.571 ms | 6.430, 6.432, 6.418 ms | 6.197, 6.184, 6.204 ms |
| Change of the median | | −2.2% | **−5.7%** |
| Correct of 512, laptop | 478, 478, 477 | 480, 478, 477 | 474, 482, 476 |
| Correct of 512, Modal | 477, 477, 478 | 477, 477, 476 | 478, 476, 477 |

- More than half of the gain comes from the draft model's head, which runs three times per step.
- All 18 timed runs are valid, with 0 fallback steps. Time to first token did not change (107–111 ms on the laptop).
- **Verify runs**, with vLLM's own heads alongside. Laptop: 2 of 156,008 verification tokens and 1 of 119,593 draft
  tokens differ (`e2egate-20261229-143116-d121e5`, GATE PASS: both verification tokens are the pinned scorer's).
  Modal: 5 of 156,560 and 0 of 120,070 (`e2egate-20261229-225215-41ab36`, GATE PASS). With verification only: 1 of
  156,492 and 2 of 155,836, both gates PASS. A draft token is a proposal: a different one can change how many are
  accepted, never the output. The draft-token counts include padded rows of vLLM's CUDA graphs.
- The plugin's acceptance rule disagreed with vLLM's rejection sampler in 0 steps of every verify run. A
  disagreement fails the gate.
- Limits: one model pair, one draft length, greedy only. The draft head serves batches of up to 64 rows.
  Probabilistic drafting or rejection, block and FLy verification, watermarking and adaptive verification stay on
  vLLM's own path.

## Sparse-attention indexer

An indexer scores every past key as `gain · Σ_h w_h · relu(q_h · k)` and attention reads only the top-k keys.
`tpc/indexer/` has a native scorer, three certified bounds (including one that stays sound for negative head weights)
and four search configurations. All 340 combinations of data, context length, bit width and configuration selected
exactly the native set, with no fallbacks (`results/indexer_bench.jsonl`).

Whether it saves work is a different question. There is **no indexer kernel**, so the numbers in this section are
the share of keys that still need a native score and a model of bytes read, not latency. The first table is from
**synthetic** tensors, the second from tensors **captured from a model**.

| Shape | Native keys | First pass | Keys needing a native score | Bytes read against a native scan |
|---|---|---|---|---|
| 4 heads, top-512 of 32,768 to 524,288 | BF16 | INT4 | 2.4–21% | 0.31–0.52× |
| 4 heads, top-512 of 32,768 to 524,288 | FP8 | INT4 | 2.3–22% | 0.58–0.83× |
| 64 signed heads, top-2,048 of 32,768 to 131,072 | FP8 | INT4 | 78–100% | 1.39–1.61× (a loss) |
| 64 signed heads, top-2,048 of 32,768 to 131,072 | FP8 | INT6 | 4.8–19% | 0.91–1.05× |

(Best configuration per setting; the range is over context lengths, group sizes and three levels of structure in the data.)

What decides the outcome:

- **The native key format sets the ceiling.** With its scales and error norms, an INT4 first pass reads
  0.27–0.31× of BF16 keys but 0.54–0.61× of FP8 keys, before any re-scoring.
- **The cut-off sits in the crowd.** The 512th and 513th scores are nearly equal, so the bound must be very narrow.
- **More heads, wider bound.** Each head adds its own worst case, and negative head weights stop errors cancelling.
- **Longer contexts help.** At 4 heads the share of keys needing a native score fell from 22% to 4.1% as the context
  grew from 32,768 to 524,288 keys.
- **Fewer than 4 bits is not a general win.** At 524,288 keys a 2-bit first pass left 72–100% of the keys needing a
  native score. A 3-bit one was level with or slightly ahead of 4 bits on structured data (0.52–0.58× against
  0.58–0.64× with FP8 keys) and far behind on unstructured data (0.97–1.01× against 0.61–0.65×).

What the two published indexers look like, read from source on 2026-12-28:

| | Qwen's indexer (vLLM 0.35.0) | DeepSeek's indexer (V3.2-Exp reference code) |
|---|---|---|
| Score | `Σ_h relu(q_h · k)`, accumulated in FP32, no head weights | `gain · Σ_h w_h · relu(q_h · k)`; weights from a linear layer, so they **can be negative** |
| Keys | One per block of tokens; **BF16 by default**, FP8 optional | One per token; FP8 with one power-of-two scale per key |
| Heads, selection | From the model's configuration | 64 heads of 128 dimensions, top 2,048 |

So Qwen's indexer in its default BF16 form is the promising case, and the DeepSeek-like shape is not. Queries and
keys captured from a real model on long inputs decide it, and for Qwen's indexer that has now been done.

### On tensors captured from Qwen4-35B-A3B

`tpc/bench/indexer_capture.py` ran Qwen/Qwen4-35B-A3B (transformers 5.27.1, BF16, one Modal H200) over three public
documents of 131,072 tokens each (LongBench v2) and recorded what its ten indexers scored: 4 query heads of 128
dimensions, one key per block of 4 tokens, the top 512 blocks of up to 32,768. The script only observes the model.
Its gate passed in every file: the blocks the model chose are a top-512 of the model's own scores, and the
recorded queries and keys reproduce those scores to within 3.4e-07 relative in the searched files. `tpc/bench/indexer_turned.py` then
searched 1,920 rows (10 layers, 2 documents, 96 positions from 8,192 tokens to the end); the third document was used
only to fit axes and bit plans. Run `indexerturned-20261229-195955-4bbdbd`.

- **Exact everywhere.** All 3,420 recorded settings returned the native top-512 on every row, with no fallbacks.
  The FP64 native scan also selected the same blocks as the model itself on all 1,920 rows.
- **A 4-bit first pass prunes poorly on real rows.** The synthetic tensors above were too easy.

| First pass (plain, stored axes) | Bytes per key (native: 256) | Keys needing a native score, p50 / p95 | Bytes read against a native scan |
|---|---|---|---|
| 4 bits, groups of 32 | 78 | 62.3% / 89.5% | 0.794× |
| 5 bits, groups of 32 | 94 | 24.9% / 53.7% | 0.546× |
| 6 bits, groups of 32 | 110 | 12.6% / 34.7% | 0.520× |
| **6 bits, groups of 64** | 104 | 14.0% / 37.1% | **0.507×** |
| 7 bits, groups of 32 | 126 | 8.9% / 27.5% | 0.556× |
| 8 bits, groups of 32 | 142 | 7.4% / 24.6% | 0.609× |

- **Longer contexts prune better.** With 6 bits and groups of 64 the share of keys needing a native score was
  24.4% / 40.1% (p50 / p95) below 32,768 tokens, 10.4% / 14.7% from there to 65,536, and 5.4% / 8.4% from there to
  131,072; the bytes read fell from 0.72× with 2,048 to 4,095 visible blocks to 0.45× with 32,768. The first pass
  alone costs 0.41× here, so about 0.4× is the floor of this design with BF16 keys.
- **Turning the axes did not pay.** Queries and keys are concentrated: 32 of 128 directions hold 77.1% of the
  queries' squared length and 73.4% of the keys' (an even spread would give 25%). But they are concentrated in
  different directions: the queries' 32 strongest directions hold 28.9% of the keys, and the keys' hold 16.7% of the
  queries. With axes and bit plans fitted on another document, the best first pass in fitted axes read 0.533× of a
  native scan against 0.510× for the best plain one on the same rows: **1.046× the bytes, a loss** (1.016–1.056× in
  each of the ten layers). Before the run, 0.8× or less had been set as a win and 1.0× or more as a loss. Fitted on
  the searched document itself, which no deployment could do, it was still 1.010×. With the honest fit and the
  bytes of the turning matrix left out of the count it was 1.001×.

What it means: on a real indexer the method stays exact, a 4-bit copy is not enough, a 6-bit copy roughly halves
the bytes of the scoring scan at long contexts, and fitted axes add nothing there. Whether a ceiling of about 2×
on bytes is worth an indexer kernel is open ([docs/ROADMAP.md](docs/ROADMAP.md)). Limits of this evidence: one
model, three documents, bytes not time, and an FP64 reference scorer rather than a serving backend's arithmetic.

## Embedding search

The same search over stored embeddings (`tpc/retrieval.py`), on a **synthetic** corpus of 262,144 × 384 unit vectors
with planted neighbours (run `retrieval-20261228-205643-273860`). All 36 top-k settings returned exactly the ids of
the full scan.

| Top-1 with the head kernel, BF16 corpus | Batch | BF16 matmul | Two-pass | Speed-up |
|---|---|---|---|---|
| Neighbours at cosine 0.5 | 1 | 427 µs | 96 µs | 4.46× |
| Neighbours at cosine 0.5 | 16 | 461 µs | 113 µs | 4.07× |
| No structure at all | 1 | 427 µs | 213 µs | 2.01× |
| No structure at all | 16 | 461 µs | 630 µs | 0.73× |

For top-k in PyTorch (work, not time): with the leaders scored first, an INT4 first pass left 0.002–12% of the
corpus needing a native score for k from 1 to 100, and INT8 under 0.1%.

### Real embeddings: 1,048,576 passages

BEIR Natural Questions passages embedded with all-mpnet-base-v2 (768 dimensions, half precision), on a Modal L40S.
Everything below passed its gate against the full native scan.

**Work** (`retrieval-20261229-210423-9ec623`, 256 questions, exact in all 12 settings, no fallbacks). Share of
passages that still need a native score with the leaders scored first, mean (p95):

| First pass | Top-1 | Top-10 | Top-100 |
|---|---|---|---|
| 4 bits | 0.001% (0.003%) | 0.010% (0.031%) | 0.121% (0.329%) |
| 3 bits | 0.008% (0.032%) | 0.127% (0.466%) | 1.402% (4.301%) |

**Kernel time, top-1** against `F.linear` + `argmax` on the BF16 corpus (`retrieval-20261229-210839-7a8d40`):
620.2 µs against 2,322.5 µs at batch 1 (3.74×) and 658.6 against 2,488.5 at batch 16 (3.78×).

**First pass in fitted axes** (`tpc/head/turned.py`, run `turned-20261229-220921-66300d`). The axes are fitted to
2,428 questions (their principal directions, then a fixed random mix inside each group of 128); the other 1,024
questions are searched. The first pass stores 4 bits for the first groups only and nothing for the rest; what the
unread groups could add is bounded per passage ([docs/METHOD.md](docs/METHOD.md), section 9). Median of 3 rounds:

| First pass | Bytes read | Batch 1 | Batch 16 | 16-row blocks re-scored per query, of 65,536 |
|---|---|---|---|---|
| BF16 matmul + argmax | | 2,322.4 µs | 2,485.3 µs | |
| Two-pass, 4 bits, stored axes | 1.00× | 620.0 µs | 658.9 µs | 13.8 |
| Fitted axes, 4 of 6 groups | 0.69× | 452.9 µs | 490.5 µs | 16.8 |
| Fitted axes, 3 of 6 groups | 0.54× | 360.2 µs | 399.1 µs | 24.7 |
| Fitted axes, 2 of 6 groups | 0.38× | 267.4 µs | 338.3 µs | 95.7 |
| Fitted axes, 1 of 6 groups | 0.23× | 194.0 µs | **2,828.4 µs** | 6,007.9 |

- With 2 groups the kernel is 2.3× faster than the 4-bit kernel at batch 1 and 1.95× at batch 16, and 8.7× and 7.3×
  faster than the BF16 matmul. Fewer bytes became less time here.
- **With 1 group, batch 16 is slower than the plain BF16 matmul (0.88×)**: about 6,000 blocks per query are re-scored.
- At 262,144 passages the picture is the same (`turned-20261229-220503-52cd23`): 56.5 µs with 2 groups against 137.1
  µs and 593.3 µs at batch 1.
- Without the mix inside the groups, 2 groups left 137.3 blocks instead of 95.7; the time was the same within 1%.
- An earlier study in PyTorch with unequal bit widths per group (`rotation-20261229-210936-9df705`) counted work
  only: 2 bits on average left 10.5 passages against 14.6 for 4 bits everywhere, and turning without unequal bits
  gained nothing (104.1 against 105.0 at 3 bits).
- Limits: one dataset, one embedding model, one run per GPU type, top-1. Rotations, unequal bit budgets and exact
  searches built on them are prior art ([docs/PRIOR_ART.md](docs/PRIOR_ART.md)); nothing here is claimed as new.

### The same corpus on the laptop GPU: energy, the fit, and FAISS

The Modal result holds on a second GPU (`turned-20261229-160612-8c934b`, RTX 4090 Laptop, on mains, gate passed in all
17 settings). Energy is the GPU's sampled power times the time per call; the GPU sat at its 115 W cap throughout.

| First pass | Bytes read | Batch 1 | Batch 16 | GPU energy per call, batch 1 | Blocks re-scored |
|---|---|---|---|---|---|
| BF16 matmul + argmax | | 2,950.2 µs | 3,267.8 µs | 339.0 mJ | |
| Two-pass, 4 bits, stored axes | 1.00× | 862.2 µs | 987.5 µs | 99.1 mJ | 13.8 |
| Turned axes fitted to queries, 3 of 6 groups | 0.54× | 499.2 µs | 579.4 µs | 57.4 mJ | 24.7 |
| Turned axes fitted to queries, 2 of 6 groups | 0.38× | 373.8 µs | 483.8 µs | 43.0 mJ | 95.7 |
| Turned axes fitted to the corpus, 2 of 6 groups | 0.38× | 373.8 µs | 469.6 µs | 43.0 mJ | 70.6 |
| Turned axes fitted to queries, 1 of 6 groups | 0.23× | 307.5 µs | **3,530.5 µs** | 35.3 mJ | 6,008.0 |

- With 2 groups: 2.3× faster than the 4-bit kernel at batch 1 and 2.0× at batch 16, as on the L40S.
- **Fitting the axes to queries is not what makes it work.** Axes fitted to 65,536 passages left fewer blocks than
  axes fitted to 2,428 questions in every setting (70.6 against 95.7 with 2 groups, 20.9 against 24.7 with 3) and were
  as fast or faster. The two samples differ in size, so this does not show that queries are the worse source.
- **On a small corpus the turned kernel is slower than the plain 4-bit kernel** (`turned-20261229-160004-41563e`,
  75,200 passages × 384, real embeddings): 42.6 µs at best against 33.6 µs at batch 1, and 53.2 against 41.3 at batch 16.
  Turning the query costs more than the bytes saved.

**Against FAISS** (`faiss-20261229-162405-4a6156`; FAISS 1.16.1 `GpuIndexFlatIP`, in its own process). FAISS cannot be
replayed in a CUDA graph, so every row is a blocking call with host memory in and out (`tpc/bench/faiss_cmp.py`):

| 1,048,576 passages × 768 | Batch 1 | Batch 16 | GPU energy per call, batch 1 | Passage below the true best |
|---|---|---|---|---|
| FAISS, FP32 storage | 5,924.6 µs | 7,156.4 µs | 680.8 mJ | 0 of 1,024 queries |
| FAISS, FP16 storage | 3,096.7 µs | 5,334.4 µs | 355.9 mJ | 0 |
| PyTorch BF16 matmul + argmax | 2,968.1 µs | 3,342.9 µs | 340.9 mJ | 28 |
| Two-pass, 4 bits | 876.3 µs | 992.0 µs | 100.7 mJ | 28 |
| Turned axes (corpus fit), 2 of 6 groups | 385.8 µs | 482.5 µs | 44.3 mJ | 28 |

- Against the faster FAISS setting: 3.5× and 5.4× for the 4-bit kernel, 8.0× and 11.1× with turned axes.
- **It is not FAISS's answer.** On 28 queries the BF16 scorer, and so every kernel here, returned a passage whose true
  score (FP64, stored embeddings) is below the best one, by 0.17% on average. FAISS returned a best passage on all
  1,024. A second pass that compares in FP32 would close this; it is not built.
- On 75,200 passages (`faiss-20261229-162705-860d7f`): 46.4 µs against 147.8 µs for FAISS with FP16 storage at batch 1,
  but FAISS is also slower there than the PyTorch matmul (70.2 µs), so that mostly measures FAISS's cost per call.
  The BF16 scorer was below the true best on 95 of 2,048 queries.

**The same comparison on a Modal L40S** (`faiss-20261230-011721-bcda40`, gate passed). This GPU is not at a power cap, so
the watts differ between implementations:

| 1,048,576 passages × 768 | Batch 1 | Batch 16 | GPU watts, batch 1 | GPU energy per call, batch 1 |
|---|---|---|---|---|
| FAISS, FP32 storage | 4,587.8 µs | 5,337.3 µs | 239.1 | 1,096.7 mJ |
| FAISS, FP16 storage | 2,487.8 µs | 2,946.1 µs | 292.4 | 727.4 mJ |
| PyTorch BF16 matmul + argmax | 2,345.9 µs | 2,515.8 µs | 304.0 | 713.2 mJ |
| Two-pass, 4 bits | 644.0 µs | 685.4 µs | 301.0 | 193.8 mJ |
| Turned axes (corpus fit), 2 of 6 groups | 290.7 µs | 351.7 µs | 275.3 | 80.0 mJ |

- Against the faster FAISS setting: 3.9× and 4.3× for the 4-bit kernel, 8.6× and 8.4× with turned axes. The same 28
  queries of 1,024 have a passage below the true best; FAISS has none.
- At 262,144 passages (`faiss-20261230-011442-6fa450`): 182.5 µs two-pass and 81.8 µs turned against 655.8 µs for FAISS
  with FP16 storage at batch 1 (3.6× and 8.0×); 13 of 1,024 queries below the true best.
- The two fits again (`turned-20261230-012012-29a0a9`, CUDA-graph times): corpus fit 266.7 / 325.4 µs at batch 1 / 16,
  query fit 267.5 / 337.7 µs.
- Limits of the comparison: two GPU types, one run each, top-1, no cuVS, no approximate index. FAISS ran with its
  default resources.

## Energy

GPU energy is the mean of NVML's power reading, sampled at 10 Hz, times the length of the timed window. It is the
GPU alone: no CPU, memory, fans or power supply. `python -m tpc.bench.energy report` recomputes the table below from
the recorded runs.

| Setting | Series | Head | GPU watts | J per output token | | J per correct answer | |
|---|---|---|---|---|---|---|---|
| Qwen3-4B, GSM8K, 1,119 questions, laptop | `e2e-20261229-103726-06a727` | vLLM's | 114.8 | 0.2522 | | 71.86 | |
| | | Two-pass | 114.8 | 0.2384 | −5.5% | 67.99 | −5.4% |
| | | Marlin INT4 | 114.8 | 0.2377 | −5.8% | 68.87 | −4.2% |
| | | Marlin INT4, calibrated | 114.8 | 0.2378 | −5.7% | 68.40 | −4.8% |
| With a draft model, 512 questions, laptop | `e2e-20261229-135320-5a282e` | vLLM's | 114.4 | 0.1473 | | 40.95 | |
| | | Two-pass, verification only | 114.5 | 0.1447 | −1.7% | 40.23 | −1.7% |
| | | Two-pass, draft and verification | 114.4 | 0.1403 | −4.7% | 39.23 | −4.2% |
| With a draft model, 512 questions, Modal L40S | `e2e-20261229-221927-13e4c5` | vLLM's | 264.3 | 0.2310 | | 64.27 | |
| | | Two-pass, verification only | 266.0 | 0.2272 | −1.6% | 63.35 | −1.4% |
| | | Two-pass, draft and verification | 265.7 | 0.2190 | −5.2% | 60.78 | −5.4% |

- **The energy saved is the time saved.** The GPU draws the same power with either head (the laptop sits at its
  115 W cap; the L40S drew 0.5% more with the two-pass head), so joules per token fall as time per token does.
- The approximate INT4 heads save as much per token and a little less per correct answer, because they answered
  slightly fewer questions correctly.
- Per query in retrieval, the tables above: 339 mJ for a BF16 scan of 1,048,576 passages, 99 mJ two-pass, 43 mJ with
  turned axes.
- **Where the GPU is not at a power cap, the kernels also draw different power.** On the L40S at 1,048,576 passages
  (`turned-20261230-012012-29a0a9`, batch 1): 311.7 W for the BF16 scan, 313.5 W two-pass, 294.7 W with turned axes,
  so 724, 194 and 79 mJ per call.
- **How far to trust the reading** (`powercheck-20261229-161606-dd994d`, laptop, synthetic load): under load the
  sampled power agreed with the GPU's own energy counter within 0.68% over five 20-second windows, when the counter
  was read once at each end. Read 10 times a second the counter reported 1.41× the sampled power, and at 100 times a
  second 3.50×: on this driver every read adds to it. So the counter is not polled, and nothing here is calibrated
  against a wall meter. On the L40S (`powercheck-20261230-010940-966e05`) the two agreed within 0.43%, and reading the
  counter often did not change it.
- Not measured: energy at a fixed request rate (a served GPU that is not saturated idles more instead of finishing
  sooner), and anything outside the GPU.

## Run it

Needs Linux, Python 3.12, [uv](https://docs.astral.sh/uv/) and one NVIDIA GPU with a driver of the 580 series or
newer (the pinned torch is a CUDA 13 build).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.lock
source .venv/bin/activate
python -m pytest -q                                   # the GPU tests skip without CUDA
```

**Everything, short form** (a few minutes; downloads Qwen3-0.6B once):

```bash
python -m tpc.bench.suite --tier smoke --model Qwen/Qwen3-0.6B --e2e
```

**The numbers above** (Qwen3-4B, about 30 minutes on the laptop GPU):

```bash
python -m tpc.bench.states --model Qwen/Qwen3-4B --out cache/states_qwen3-4b.pt
python -m tpc.bench.head_check --cache cache/states_qwen3-4b.pt        # read the GATE line before any timing
python -m tpc.bench.head_adversarial --cache cache/states_qwen3-4b.pt --out results/head_adversarial.jsonl
python -m tpc.bench.head run --cache cache/states_qwen3-4b.pt          # add --clock 660 for an equal-clock run
python -m tpc.bench.spec run --cache cache/states_qwen3-4b.pt
python -m tpc.bench.indexer run
python -m tpc.bench.indexer_turned run --captures cache/qsa/<name>  # captured indexer tensors (capture: tpc/bench/indexer_capture.py, in .venv-qsa)
python -m tpc.bench.retrieval run
python -m tpc.bench.turned run --cache <states.pt> --fit both      # the turned kernel, axes fitted to queries and to the corpus
python -m tpc.bench.faiss_cmp run --cache <states.pt>              # against FAISS's exact GPU search (needs .venv-faiss, see the file)
python -m tpc.bench.power_check run                                # sampled power against the GPU's energy counter
python -m tpc.bench.energy report                                  # joules per token and per correct answer from recorded runs
python -m tpc.e2e.run run --model Qwen/Qwen3-4B --verify           # the gate reads the head weights from cache/states_qwen3-4b.pt
```

Each benchmark appends to `results/*.jsonl` and has a `report` sub-command that re-prints a recorded run without a
GPU, for example `python -m tpc.bench.head report`.

**In your own code:**

```python
import torch
from tpc.linear import LinearIndex

index = LinearIndex(weights)                   # [N, K] in BF16, FP16 or FP32; builds the INT4 copy and error norms
found = index.search(queries, k=10)            # found.ids [M, 10]: the same ids as index.reference(queries, 10)
print(found.n_exact.float().mean())            # how many candidates still needed a native score
```

### On Modal

```bash
modal run cloud/modal_app.py                   # short suite on an L4 with Qwen3-0.6B
modal run cloud/modal_app.py --e2e             # the same, plus vLLM with and without the two-pass head
```

**Smoke test, 2026-12-28: all 11 steps and every gate passed** on an NVIDIA L4 (driver 620.70.10), with
Qwen3-0.6B and the vLLM step (`suite-20261229-052213-44ab28`, files in `results/cloud/modal-l4-20261228-213218/`).
The steps took 600 s, which is about $0.15 of L4 time at the list price below (an estimate, not read from a bill).

| Check on the L4 | Result | Run |
|---|---|---|
| Tests | 253 passed, 3 skipped | `suite-20261229-052213-44ab28` |
| Head gate, 2,011 captured states | PASS, 0 prune errors | `headcheck-20261229-052419-291925` |
| Head adversarial suite | PASS, 172,611 rows, 0 prune errors, no broken variant survived | `headadv-20261229-052518-30d2bd` |
| Head latency, 151,936 × 1,024, batch 1 and 8 | 370.7 and 402.9 µs against 1,282.2 and 1,308.4 µs for BF16 (3.46× and 3.25×) | `headbench-20261229-052522-12e949` |
| Speculative verification, 3 drafts | 389.7 µs against 1,279.0 µs (3.28×) | `spec-20261229-052615-8e1ece` |
| Retrieval top-1, synthetic, 65,536 rows | 2.48× to 4.95× with a clear best match; 1.21× at batch 1 and **0.65× (slower) at batch 16** without one | `retrieval-20261229-052637-e5edc9` |
| vLLM, 16 requests, one run per arm | TPOT p50 5.249 ms against 6.141 ms (−14.5%); 0 differences in the last saved counters (196 steps, 764 rows; that version did not save final counters, so full coverage is not shown) | `e2e-20261229-052710-406962` |

This is a smoke test: one 2-second round per setting and one server run per arm. It shows that the code builds, runs
and passes its gates on a second GPU and driver. The speed figures are indications, not a benchmark. Its records
carry the git id `7a1c2c5-dirty` because the run was started before the code was committed.

**Rerun on 2026-12-29 after four bug fixes**, with the image now built from `requirements.lock`: all 11 steps and
every gate passed again (`suite-20261229-162227-5423bf`, files in `results/cloud/modal-l4-20261229-083249/`), and
209 of 209 locked packages were installed at the locked version. The verify run compared 1,024 tokens with vLLM's
own head, 0 differed, and the gate passed (`e2egate-20261229-163246-1e7be3`). Modal preempted the first container
during the vLLM step and started the function again; the records are those of the second start. An earlier attempt
(`results/cloud/modal-l4-20261229-081605/`) failed in a new test of mine, and the suite then held back the other ten
steps, as it now should.

The app uploads only `tpc/`, `tests/`, `traces/`, `pyproject.toml` and `requirements.lock`, keeps a Hugging Face download cache in a
Modal Volume, and writes the result files back to `results/cloud/`. A full run on a larger GPU costs real money:

```bash
modal run cloud/modal_app.py --tier full --model Qwen/Qwen3-4B --gpu L40S --e2e --minutes 120
```

### On a rented RTX 4090

Modal offers data-centre GPUs only. For a consumer RTX 4090 in the cloud, `cloud/runpod_bootstrap.sh` sets up a
RunPod pod (or any Ubuntu machine with one NVIDIA GPU) and runs the same suite. **It has not been run yet**: treat
its first use as a test of the script.

List prices seen on third-party trackers in December 2026, per GPU hour; check current prices before a run:

| GPU | Modal | RunPod |
|---|---|---|
| RTX 4090 | Not offered | about $0.34 (community) to $0.89 (secure) |
| L4 | about $0.74 | — |
| L40S | about $1.99 | about $0.79 to $1.09 |
| H100 | about $4.29 | about $2 to $4.40 |

Modal bills per second with nothing to set up or tear down, which suits short runs. A RunPod pod is cheaper per
hour and is billed for as long as it exists.

## Limits

- **One GPU, one model family so far.** All real-data numbers are Qwen3-4B on a laptop RTX 4090. Other heads, other
  GPUs and data-centre memory bandwidth may change the balance.
- **The head kernel is top-1, BF16, greedy.** The PyTorch reference handles top-k and FP32; no kernel does yet.
- **The indexer evidence on real data is one model and three documents**, as work counts and modelled bytes. No
  indexer time has been measured.
- **The retrieval evidence on real data is one corpus** (1,048,576 passages, one embedding model), top-1 in the
  kernel. Against FAISS it was timed once on each of two GPUs, and the kernels return a BF16 scorer's passage, which
  was not the true nearest one on 2.7% of the queries.
- **Energy is the GPU's own power reading**, not a wall meter, and on the laptop the GPU is always at its power cap.
- **The indexer has no kernel and no serving integration.** Its native scorer is an FP64 reference, not the
  arithmetic of a serving backend.
- **The vLLM plugin is tied to vLLM 0.35.0** and refuses any other version.
- **Tail latency** of the two-pass head is wider than the plain head's.
- **Not the same tokens as vLLM.** Exact means the pinned scorer's ids. Against vLLM's matmul head 4 of 292,727
  tokens differed.
- **The head kernel refuses weights that are not a contiguous BF16 matrix.** It does not copy them; pass
  `w.contiguous()`.
- **Accuracy evidence is three runs per head on two datasets, one model** (`worklog.md`, 2026-12-29).
- **Not new.** See [docs/PRIOR_ART.md](docs/PRIOR_ART.md) before citing or building on this.

## Where things are

| Path | Contents |
|---|---|
| `tpc/` | The library: arithmetic, quantization, bounds, selection, the four applications, the Triton head, the vLLM plugin |
| `tpc/bench/`, `tpc/e2e/` | Correctness gates, benchmarks, the end-to-end vLLM run |
| `cloud/` | Modal app and RunPod bootstrap script |
| `tests/` | More than 250 tests: enclosure of every bound, equality with the full scan, ties, masks, non-finite inputs, broken-bound variants |
| `results/` | Append-only records behind every number here ([results/README.md](results/README.md)) |
| `docs/` | [METHOD.md](docs/METHOD.md), [PRIOR_ART.md](docs/PRIOR_ART.md), [ROADMAP.md](docs/ROADMAP.md) |
| `AGENTS.md`, `CLAUDE.md` | Working rules for coding agents |

Licensed under Apache-2.0. The request trace in `traces/` is sampled from GSM8K (MIT licence).
