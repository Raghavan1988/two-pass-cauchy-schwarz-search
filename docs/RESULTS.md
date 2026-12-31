# Results

Every number on this page comes from a record in `results/` and is followed by its run id.
[results/README.md](../results/README.md) describes the files and their fields, and
[how-to-repro.md](../how-to-repro.md) shows how to print any of these runs again without a GPU and how to measure
them again with one.

How to read the tables:

- Captured data comes from a model or a public data set: hidden states of Qwen3-4B on 64 GSM8K questions (14,386
  states; its output head is 151,936 × 2,560), requests served by vLLM, embeddings of BEIR Natural Questions, and
  the queries and keys that the indexers of Qwen4-35B-A3B score. "Real" in a table means captured. Synthetic data is
  random tensors: it checks the code and shows trends, and it is not evidence about any model.
- A speed is quoted only from a run whose correctness gate passed. The gate compares the two-pass result with a full
  native scan before anything is timed.
- "The laptop" is an NVIDIA GeForce RTX 4090 Laptop GPU (16 GB, driver 580.196.07). It runs at its 115 W power cap
  under load, so each implementation settles at its own clock unless a row says the clock was pinned. Cloud runs were
  on Modal GPUs (L4, L40S, H200).
- A rotated first pass is one that scores in a basis fitted to data instead of the stored one. The code and the
  records call this `turned`; the bound for it is in [METHOD.md](METHOD.md), section 9.
- Measured on 28 to 31 December 2026. Most records of sections 1 to 6 carry a commit id that ends in `-dirty`;
  [results/README.md](../results/README.md) says what that does and does not mean. Section 7 repeats the decisive
  runs from committed revisions, after the fixes that an outside review asked for.

| Section | In one line |
|---|---|
| [1. Output head](#1-output-head) | 3.0–3.4× faster as a kernel up to batch 16, level with the BF16 head at batch 64 and slower at 128; −5.6% time per output token inside vLLM, 0.5% behind a calibrated INT4 head that is approximate |
| [2. Speculative decoding](#2-speculative-decoding) | About 3.1× on the verification step, −4.9% and −5.7% time per output token inside vLLM; the draft model's head is the larger share |
| [3. Sparse-attention indexer](#3-sparse-attention-indexer) | Exact, but 4 bits prune poorly on captured tensors; 6 bits halve the modelled bytes; a rotation is a loss. No kernel, no time |
| [4. Embedding search](#4-embedding-search) | 3.4–3.8× over a BF16 matmul and 3.5–5.4× over FAISS on 1,048,576 passages, timed over every query; more with a rotated first pass, which has a longer tail; the answer is a BF16 scorer's, not FAISS's |
| [5. Energy](#5-energy) | −5.5% GPU energy per output token; the watts do not change, the time does |
| [6. The suite on a second GPU](#6-the-suite-on-a-second-gpu) | All steps and gates pass on a Modal L4 from a clean image |
| [7. After an outside review](#7-after-an-outside-review-the-fixes-and-the-measurements-repeated) | Two wrong winners on synthetic inputs fixed, a stricter serving gate, and the head, serving, speculative and retrieval runs repeated from committed revisions. One serving gate failed: 1 token of 292,602 is the kernel's full-scan token and not the tree scorer's |

## 1. Output head

The Triton kernel in `tpc/head/kernel.py` reads an INT4 copy of the head (0.205 GB instead of 0.778 GB), finds the
leading token, and re-scores in BF16 only the blocks of 16 tokens that the bound cannot rule out: on average 11 of
9,496 blocks per row (p99: 159, largest: 4,114).

Correctness (`headcheck-20261228-203950-b1c599`, `headadv-20261228-205029-92a38d`):

- 0 pruning errors and 0 invalid ids on all 14,386 real states, at batch sizes 1 to 16.
- The adversarial suite passed on 186,361 rows: quantization-error vectors as queries, near-ties, inputs scaled from
  2⁻¹⁰⁰ to 2¹⁰⁰, non-finite rows. All 7 deliberately weakened variants of the bound were caught.

Latency of the head alone, in mean microseconds per call over 50 different batches of captured states
(`headbench-20261228-203958-9f3284`, clock not pinned):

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
two-pass, and picks another token than the BF16 head on 17 of 800.

**This table stops at batch 16, and the lead does not last beyond it.** Measured later up to batch 128
([section 7](#the-head-at-batch-1-to-128)): 1.95× at batch 32, 1.00× at 64, 0.56× at 128.

The clock and the tail both qualify this table.

- This GPU runs at its 115 W power cap, so each implementation settles at its own clock. With the clock pinned at
  660 MHz for all of them (`headbench-20261228-210019-e4d831`) two-pass takes 716–799 µs against 1,964–2,057 µs:
  2.5–2.8×.
- Two-pass has a wider tail than the plain head. At batch 16 its p50, p95 and p99 per call are 498, 596 and 638 µs;
  the BF16 head stays within 1,486–1,503 µs.

### Inside vLLM 0.35.0

The plugin in `tpc/head/plugin/` swaps the head of a running vLLM server for the kernel. Series
`e2e-20261228-210622-0b84a9`: Qwen3-4B, 64 requests from the fixed trace, 8 in flight, up to 256 output tokens, two
server runs per arm in alternating order.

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

Latency (series `e2e-20261228-222154-96cd00`): 128 requests, 8 in flight, up to 256 tokens, 3 server runs
per head in rotating order, clock not pinned (1,611 to 1,651 MHz).

| Head | Time per output token, p50 | p95 | Decode step | Tokens per second | KV cache, tokens |
|---|---|---|---|---|---|
| Stock | 17.224 ms | 17.414 ms | 16.973 ms | 443 | 31,744 |
| Two-pass | 16.253 ms | 16.436 ms | 15.992 ms | 470 | 30,208 |
| Marlin INT4 (approximate) | 16.206 ms | 16.365 ms | 15.944 ms | 474 | 30,208 |
| Plain BF16 through the plugin | 17.259 ms | 17.423 ms | 16.984 ms | 442 | 31,744 |

- Two-pass against stock: −5.6% time per output token, the same as on the development trace.
- Two-pass against Marlin INT4: +0.3% (slower). The 13–17% gap of the kernel benchmark is 0.05 ms of a 16 ms
  step in serving.
- The control is level with stock (+0.2%, runs overlap), so the gain comes from the kernel.
- Every generated token came from the head under test; 0 fallback steps.
- The two quantized heads leave 4.8% less memory for the KV cache (30,208 against 31,744 tokens).

Accuracy (series `e2e-20261228-224151-2df282`): all 1,119 questions, up to 512 tokens, one run per head and
a second stock run to show the run-to-run noise. Other jobs ran beside this series, so its timings are not used.

| Head | Correct of 1,119 | Changed against stock run 1 (lost / gained) | Sign test | Tokens that differ from vLLM's own head |
|---|---|---|---|---|
| Stock, run 1 | 1,026 (91.7%) | | | |
| Stock, run 2 | 1,025 (91.6%) | 11 / 10 | p = 1.00 | |
| Two-pass | 1,025 (91.6%) | 9 / 8 | p = 1.00 | 4 of 292,727 (0.0014%) |
| Marlin INT4 | 1,006 (89.9%) | 34 / 14 | p = 0.01 | 4,646 of 292,723 (1.59%) |

- At equal speed, Marlin INT4 lost 20 answers and two-pass stayed inside the noise of two stock runs.
- This table has one run per head, on one dataset and one model, and its INT4 head is not calibrated. The section
  after this one has three runs per head, a second data set and a calibrated INT4 head.
- Two-pass is not token-identical to vLLM's head. The 4 differing tokens were re-scored on the CPU
  (`e2ereplay-20261228-235745-1550d6`, GATE PASS): in all 4 the two-pass head returned the pinned native scorer's
  token. Each is a score within 0.00004 of a BF16 rounding midpoint that vLLM's matmul and the pinned scorer round
  to different sides. In FP64 the two-pass token has the higher score in 3 cases and vLLM's in 1.
- The gate of a verify run is therefore the replay, not a count of zero: every token that differs from vLLM's
  head is re-scored with the pinned scorer, and the run fails if the two-pass head disagrees with it in any case, or
  if more tokens differ than the plugin saved (64 per server). The count against vLLM's head is always reported as a
  number. Marlin INT4 is not gated this way; its count is its result
  ([METHOD.md](METHOD.md), "The serving gate"). The series above was run under the old check, which
  demanded zero and ended with an error; under the new gate it passes (`e2egate-20261229-073759-9708ba`).

### Three runs per head, a second data set, and a calibrated INT4 head

The accuracy table above has one run per head, and its INT4 head is a round-to-nearest copy. Two later series repeat
it with three server runs per head and add an INT4 head calibrated with GPTQ on captured hidden states
(`tpc/bench/int4_gptq.py`, `int4gptq-20261229-090331-b0cc71`). Qwen3-4B, 8 in flight, up to 512 tokens, laptop on
mains, clock not pinned.

| Head | GSM8K held-out: correct of 1,119 | Time per output token, p50, ms | SVAMP: correct of 1,000 | Time per output token, p50, ms |
|---|---|---|---|---|
| Stock | 1,026, 1,016, 1,023 | 17.291, 17.251, 17.281 | 931, 933, 935 | 17.101, 17.165, 17.142 |
| Two-pass | 1,022, 1,020, 1,025 | 16.329, 16.312, 16.334 | 933, 938, 933 | 16.141, 16.195, 16.189 |
| Marlin INT4, round to nearest | 1,005, 1,006, 1,009 | 16.270, 16.241, 16.254 | 934, 932, 934 | 16.095, 16.154, 16.112 |
| Marlin INT4, calibrated | 1,017, 1,018, 1,012 | 16.274, 16.231, 16.290 | 932, 932, 930 | 16.105, 16.119, 16.109 |

GSM8K is series `e2e-20261229-103726-06a727`; a crash cut off its third stock and two-pass runs, which were repeated
as `e2e-20261229-125942-6dd267`. SVAMP is series `e2e-20261229-090746-fc9bd7` (`traces/svamp_1000.jsonl`).

- On GSM8K every round-to-nearest INT4 run is below every stock and two-pass run. The calibrated INT4 runs overlap
  with the stock runs. The accuracy cost in the first table therefore belongs to the uncalibrated copy: against a
  calibrated INT4 head these runs do not show one.
- On SVAMP the four heads cannot be told apart: 930 to 938 correct.
- No test was run over the three rounds together. The sign test the tool prints compares one run with the first
  stock run, and single runs are noisy: on GSM8K the second stock run comes out at p = 0.03, the round-to-nearest
  INT4 runs at p = 0.00, 0.01 and 0.02, and the calibrated ones at p = 0.19, 0.23 and 0.02.
- Speed. Two-pass against stock: −5.5% time per output token on GSM8K and −5.6% on SVAMP. Two-pass against the
  round-to-nearest INT4 head: +0.4% on GSM8K and +0.5% on SVAMP (slower; on SVAMP the runs overlap).
- Tokens that differ from vLLM's own head in the SVAMP verify runs: two-pass 3 of 152,664, all 3 the pinned scorer's
  token (`e2egate-20261229-103722-6fba4e`, GATE PASS); round-to-nearest INT4 2,487 of 153,909 (1.62%); calibrated INT4
  1,037 of 154,182 (0.67%).

### Can the first pass read fewer than 4 bits?

A work study on 1,024 captured states (`tpc/bench/head_bits.py`, `results/head_bits.jsonl`). It counts tokens and
models bytes read; it is an FP32 probe without rounding terms, so it certifies nothing and measures no time.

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
  `headcascade-20261228-234829-103849`). Lower budgets read more than today at batch 8 and above (2 bits on
  average: 1.16× and 1.28×), because the middle level must cover the survivors of every row in the batch.
- The rotation itself is cheap: 4–5 µs per call in blocks of 128, 20–27 µs dense, at a pinned 1,260 MHz
  (`headturn-20261228-233535-3c96aa`).
- Tried with a kernel, and slower. The kernel built for retrieval (`tpc/head/turned.py`: a rotated first pass with
  4 bits for the leading groups and nothing for the rest) was run on this head with captured hidden states
  (`turned-20261229-152145-5f3dcd`, laptop GPU, gate passed in every setting). Its best setting, 14 of 20 groups,
  takes 591 µs at batch 1 and 1,836 µs at batch 16, against 439 and 510 µs for the 4-bit head and 1,467 and 1,483 µs
  for the BF16 head. Leaving 6 of 20 groups unread raises the re-scored blocks from 11 to about 770 per token: hidden
  states concentrate far less than the retrieval queries did. The output head keeps the plain 4-bit first pass.
- A kernel with unequal widths per group, which the 18% above relies on, is not built: the head is about 0.5 ms
  of a 16 ms step, so 18% fewer bytes is at best about 0.6% of the time per token. Rotations and unequal bit budgets
  are prior art ([PRIOR_ART.md](PRIOR_ART.md)).

## 2. Speculative decoding

### The verification step alone

Greedy verification asks the target model's head for n + 1 argmaxes at consecutive positions: exactly the head at
batch n + 1. On captured states (`spec-20261228-205404-89d68c`):

| Draft tokens | BF16 head | Two-pass | Speed-up |
|---|---|---|---|
| 1 | 1,407 µs | 451 µs | 3.12× |
| 3 | 1,420 µs | 452 µs | 3.14× |
| 5 | 1,430 µs | 471 µs | 3.04× |
| 7 | 1,441 µs | 466 µs | 3.09× |

Using the draft token to set the pruning floor was tested and does not help. Vocabulary rows that still need a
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
| Change of the median | | −1.9% | −4.8% |
| Modal L40S (`e2e-20261229-221927-13e4c5`) | 6.572, 6.571, 6.571 ms | 6.430, 6.432, 6.418 ms | 6.197, 6.184, 6.204 ms |
| Change of the median | | −2.2% | −5.7% |
| Correct of 512, laptop | 478, 478, 477 | 480, 478, 477 | 474, 482, 476 |
| Correct of 512, Modal | 477, 477, 478 | 477, 477, 476 | 478, 476, 477 |

- More than half of the gain comes from the draft model's head, which runs three times per step. This table
  cannot show that by itself, because it has no arm with the draft head alone; the series with that arm is in
  [section 7](#speculative-decoding-with-a-draft-only-arm) and confirms it.
- All 18 timed runs are valid, with 0 fallback steps. Time to first token did not change (107–111 ms on the laptop).
- Verify runs, with vLLM's own heads alongside. Laptop: 2 of 156,008 verification tokens and 1 of 119,593 draft
  tokens differ (`e2egate-20261229-143116-d121e5`, GATE PASS: both verification tokens are the pinned scorer's).
  Modal: 5 of 156,560 and 0 of 120,070 (`e2egate-20261229-225215-41ab36`, GATE PASS). With verification only: 1 of
  156,492 and 2 of 155,836, both gates PASS. A draft token is a proposal: a different one can change how many are
  accepted, never the output. The draft-token counts include padded rows of vLLM's CUDA graphs.
- The plugin's acceptance rule disagreed with vLLM's rejection sampler in 0 steps of every verify run. A
  disagreement fails the gate.
- Limits: one model pair, one draft length, greedy only. The draft head serves batches of up to 64 rows.
  Probabilistic drafting or rejection, block and FLy verification, watermarking and adaptive verification stay on
  vLLM's own path.

## 3. Sparse-attention indexer

An indexer scores every past key as `gain · Σ_h w_h · relu(q_h · k)` and attention reads only the top-k keys.
`tpc/indexer/` has a native scorer, three certified bounds (including one that stays sound for negative head weights)
and four search configurations. Every record in `results/indexer_bench.jsonl` (synthetic tensors: shapes, context
lengths, bit widths and configurations) selected exactly the native set, with no fallbacks.

Whether it saves work is a different question. There is no indexer kernel, so the numbers in this section are
the share of keys that still need a native score and a model of bytes read, not latency. The first table is from
synthetic tensors, the second from tensors captured from a model.

| Shape | Native keys | First pass | Keys needing a native score | Bytes read against a native scan |
|---|---|---|---|---|
| 4 heads, top-512 of 32,768 to 524,288 | BF16 | INT4 | 2.4–21% | 0.31–0.52× |
| 4 heads, top-512 of 32,768 to 524,288 | FP8 | INT4 | 2.3–22% | 0.58–0.83× |
| 64 signed heads, top-2,048 of 32,768 to 131,072 | FP8 | INT4 | 78–100% | 1.39–1.61× (a loss) |
| 64 signed heads, top-2,048 of 32,768 to 131,072 | FP8 | INT6 | 4.8–19% | 0.91–1.05× |

(Best configuration per setting; the range is over context lengths, group sizes and three levels of structure in the data.)

On these synthetic tensors five things decide the outcome:

- The native key format sets the ceiling. With its scales and error norms, an INT4 first pass reads
  0.27–0.31× of BF16 keys but 0.54–0.61× of FP8 keys, before any re-scoring.
- The cut-off sits in the crowd. The 512th and 513th scores are nearly equal, so the bound must be very narrow.
- More heads, wider bound. Each head adds its own worst case, and negative head weights stop errors cancelling.
- Longer contexts help. At 4 heads the share of keys needing a native score fell from 22% to 4.1% as the context
  grew from 32,768 to 524,288 keys.
- Fewer than 4 bits is not a general win. At 524,288 keys a 2-bit first pass left 72–100% of the keys needing a
  native score. A 3-bit one was level with or slightly ahead of 4 bits on structured data (0.52–0.58× against
  0.58–0.64× with FP8 keys) and far behind on unstructured data (0.97–1.01× against 0.61–0.65×).

What the two published indexers look like, read from source on 2026-12-28:

| | Qwen's indexer (vLLM 0.35.0) | DeepSeek's indexer (V3.2-Exp reference code) |
|---|---|---|
| Score | `Σ_h relu(q_h · k)`, accumulated in FP32, no head weights | `gain · Σ_h w_h · relu(q_h · k)`; weights from a linear layer, so they can be negative |
| Keys | One per block of tokens; BF16 by default, FP8 optional | One per token; FP8 with one power-of-two scale per key |
| Heads, selection | 4 heads of 128 dimensions, top 512 blocks (the configuration of Qwen4-35B-A3B) | 64 heads of 128 dimensions, top 2,048 |

On synthetic tensors, then, Qwen's indexer in its default BF16 form looked like the promising case and the
DeepSeek-like shape did not. [QWEN_VS_DEEPSEEK.md](QWEN_VS_DEEPSEEK.md) works through why the two differ. Synthetic
tensors do not settle it, and for Qwen's indexer the next section has captured ones.

### On tensors captured from Qwen4-35B-A3B

`tpc/bench/indexer_capture.py` ran Qwen/Qwen4-35B-A3B (transformers 5.27.1, BF16, one Modal H200) over three public
documents of 131,072 tokens each (LongBench v2) and recorded what its ten indexers scored: 4 query heads of 128
dimensions, one key per block of 4 tokens, the top 512 blocks of up to 32,768. The script only observes the model.
Its gate passed in every file: the blocks the model chose are a top-512 of the model's own scores, and the
recorded queries and keys reproduce those scores to within 3.4e-07 relative in the searched files.
`tpc/bench/indexer_turned.py` then searched 1,920 rows (10 layers, 2 documents, 96 positions from 8,192 tokens to the
end); the third document was used only to fit rotations and bit plans. Run `indexerturned-20261229-195955-4bbdbd`.

- Exact everywhere. All 3,420 recorded settings returned the native top-512 on every row, with no fallbacks.
  The FP64 native scan also selected the same blocks as the model itself on all 1,920 rows.
- A 4-bit first pass prunes poorly on real rows. The synthetic tensors above were too easy.

| First pass (plain, stored axes) | Bytes per key (native: 256) | Keys needing a native score, p50 / p95 | Bytes read against a native scan |
|---|---|---|---|
| 4 bits, groups of 32 | 78 | 62.3% / 89.5% | 0.794× |
| 5 bits, groups of 32 | 94 | 24.9% / 53.7% | 0.546× |
| 6 bits, groups of 32 | 110 | 12.6% / 34.7% | 0.520× |
| **6 bits, groups of 64** | 104 | 14.0% / 37.1% | **0.507×** |
| 7 bits, groups of 32 | 126 | 8.9% / 27.5% | 0.556× |
| 8 bits, groups of 32 | 142 | 7.4% / 24.6% | 0.609× |

- Longer contexts prune better. With 6 bits and groups of 64 the share of keys needing a native score was
  24.4% / 40.1% (p50 / p95) below 32,768 tokens, 10.4% / 14.7% from there to 65,536, and 5.4% / 8.4% from there to
  131,072; the bytes read fell from 0.72× with 2,048 to 4,095 visible blocks to 0.45× with 32,768. The first pass
  alone costs 0.41× here, so about 0.4× is the floor of this design with BF16 keys.
- A rotated first pass did not pay. Queries and keys are concentrated: 32 of 128 directions hold 77.1% of the
  queries' squared length and 73.4% of the keys' (an even spread would give 25%). But they are concentrated in
  different directions: the queries' 32 strongest directions hold 28.9% of the keys, and the keys' hold 16.7% of the
  queries. With rotations and bit plans fitted on another document, the best rotated first pass read 0.533× of a
  native scan against 0.510× for the best plain one on the same rows: 1.046× the bytes, a loss (1.016–1.056× in
  each of the ten layers). Before the run, 0.8× or less had been set as a win and 1.0× or more as a loss.
  Repeated on 2026-12-31 from a committed revision, after the selection rule was changed to score each seed once
  (`indexerturned-20261231-020257-7ac8fc`): the same 0.510×, 0.533× and 1.046×, exact on all 1,920 rows. An outside
  review had found that the seed's score was read twice while the count said once, which would have made the
  modelled 0.507× a 0.553×; with one read the count is what the code does. Fitted on
  the searched document itself, which no deployment could do, it was still 1.010×. With the honest fit and the
  bytes of the rotation matrix left out of the count it was 1.001×.

So on a real indexer the method stays exact, a 4-bit copy is not enough, a 6-bit copy roughly halves the bytes of
the scoring scan at long contexts, and a rotation adds nothing there. Whether a ceiling of about 2×
on bytes is worth an indexer kernel is open ([ROADMAP.md](ROADMAP.md)). Limits of this evidence: one
model, three documents, bytes not time, and an FP64 reference scorer rather than a serving backend's arithmetic.

## 4. Embedding search

The same search over stored embeddings (`tpc/retrieval.py`), on a synthetic corpus of 262,144 × 384 unit vectors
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

### Captured embeddings: 1,048,576 passages

BEIR Natural Questions passages embedded with all-mpnet-base-v2 (768 dimensions, half precision), on a Modal L40S.
Everything below passed its gate against the full native scan.

Work (`retrieval-20261229-210423-9ec623`, 256 questions, exact in all 12 settings, no fallbacks). Share of
passages that still need a native score with the leaders scored first, mean (p95):

| First pass | Top-1 | Top-10 | Top-100 |
|---|---|---|---|
| 4 bits | 0.001% (0.003%) | 0.010% (0.031%) | 0.121% (0.329%) |
| 3 bits | 0.008% (0.032%) | 0.127% (0.466%) | 1.402% (4.301%) |

Kernel time, top-1 against `F.linear` + `argmax` on the BF16 corpus (`retrieval-20261229-210839-7a8d40`):
620.2 µs against 2,322.5 µs at batch 1 (3.74×) and 658.6 against 2,488.5 at batch 16 (3.78×).

The kernel times in the rest of this section replayed 20 random batches per size, which at batch 1 is 20 of the
1,024 queries. [Section 7](#retrieval-over-every-query) times every query: the means of the settings below held,
except for the one-group setting at batch 1, which is 1.6 times slower over all queries than its sample.

A rotated first pass (`tpc/head/turned.py`, `turned-20261229-220921-66300d`). The rotation is fitted to 2,428
questions (their principal directions, then a fixed random mix inside each group of 128); the other 1,024 questions
are searched. The first pass stores 4 bits for the first groups only and nothing for the rest; what the
unread groups could add is bounded per passage ([METHOD.md](METHOD.md), section 9). Median of 3 rounds:

| First pass | Bytes read | Batch 1 | Batch 16 | 16-row blocks re-scored per query, of 65,536 |
|---|---|---|---|---|
| BF16 matmul + argmax | | 2,322.4 µs | 2,485.3 µs | |
| Two-pass, 4 bits, stored axes | 1.00× | 620.0 µs | 658.9 µs | 13.8 |
| Rotated, 4 of 6 groups | 0.69× | 452.9 µs | 490.5 µs | 16.8 |
| Rotated, 3 of 6 groups | 0.54× | 360.2 µs | 399.1 µs | 24.7 |
| Rotated, 2 of 6 groups | 0.38× | 267.4 µs | 338.3 µs | 95.7 |
| Rotated, 1 of 6 groups | 0.23× | 194.0 µs | **2,828.4 µs** | 6,007.9 |

- With 2 groups the kernel is 2.3× faster than the 4-bit kernel at batch 1 and 1.95× at batch 16, and 8.7× and 7.3×
  faster than the BF16 matmul. Fewer bytes became less time here.
- With 1 group, batch 16 is slower than the plain BF16 matmul (0.88×): about 6,000 blocks per query are re-scored.
- At 262,144 passages the picture is the same (`turned-20261229-220503-52cd23`): 56.5 µs with 2 groups against 137.1
  µs and 593.3 µs at batch 1.
- Without the mix inside the groups, 2 groups left 137.3 blocks instead of 95.7; the time was the same within 1%.
- An earlier study in PyTorch with unequal bit widths per group (`rotation-20261229-210936-9df705`) counted work
  only: 2 bits on average left 10.5 passages against 14.6 for 4 bits everywhere, and a rotation without unequal
  bits gained nothing (104.1 against 105.0 at 3 bits).
- Limits: one dataset, one embedding model, one run per GPU type, top-1. Rotations, unequal bit budgets and exact
  searches built on them are prior art ([PRIOR_ART.md](PRIOR_ART.md)); nothing here is claimed as new.

### The same corpus on the laptop GPU: energy, the fit, and FAISS

The Modal result holds on a second GPU (`turned-20261229-160612-8c934b`, RTX 4090 Laptop, on mains, gate passed in all
17 settings). Energy is the GPU's sampled power times the time per call; the GPU sat at its 115 W cap throughout.

| First pass | Bytes read | Batch 1 | Batch 16 | GPU energy per call, batch 1 | Blocks re-scored |
|---|---|---|---|---|---|
| BF16 matmul + argmax | | 2,950.2 µs | 3,267.8 µs | 339.0 mJ | |
| Two-pass, 4 bits, stored axes | 1.00× | 862.2 µs | 987.5 µs | 99.1 mJ | 13.8 |
| Rotated, fitted to queries, 3 of 6 groups | 0.54× | 499.2 µs | 579.4 µs | 57.4 mJ | 24.7 |
| Rotated, fitted to queries, 2 of 6 groups | 0.38× | 373.8 µs | 483.8 µs | 43.0 mJ | 95.7 |
| Rotated, fitted to the corpus, 2 of 6 groups | 0.38× | 373.8 µs | 469.6 µs | 43.0 mJ | 70.6 |
| Rotated, fitted to queries, 1 of 6 groups | 0.23× | 307.5 µs | **3,530.5 µs** | 35.3 mJ | 6,008.0 |

- With 2 groups: 2.3× faster than the 4-bit kernel at batch 1 and 2.0× at batch 16, as on the L40S.
- Fitting the rotation to queries is not what makes it work. One fitted to 65,536 passages left fewer blocks than
  one fitted to 2,428 questions in every setting (70.6 against 95.7 with 2 groups, 20.9 against 24.7 with 3) and were
  as fast or faster. The two samples differ in size, so this does not show that queries are the worse source.
- On a small corpus the rotated kernel is slower than the plain 4-bit kernel (`turned-20261229-160004-41563e`,
  75,200 passages × 384, real embeddings): 42.6 µs at best against 33.6 µs at batch 1, and 53.2 against 41.3 at batch 16.
  Rotating the query costs more than the bytes saved.

Against FAISS (`faiss-20261229-162405-4a6156`; FAISS 1.16.1 `GpuIndexFlatIP`, in its own process). FAISS cannot be
replayed in a CUDA graph, so every row is a blocking call with host memory in and out (`tpc/bench/faiss_cmp.py`):

| 1,048,576 passages × 768 | Batch 1 | Batch 16 | GPU energy per call, batch 1 | Passage below the true best |
|---|---|---|---|---|
| FAISS, FP32 storage | 5,924.6 µs | 7,156.4 µs | 680.8 mJ | 0 of 1,024 queries |
| FAISS, FP16 storage | 3,096.7 µs | 5,334.4 µs | 355.9 mJ | 0 |
| PyTorch BF16 matmul + argmax | 2,968.1 µs | 3,342.9 µs | 340.9 mJ | 28 |
| Two-pass, 4 bits | 876.3 µs | 992.0 µs | 100.7 mJ | 28 |
| Rotated (corpus fit), 2 of 6 groups | 385.8 µs | 482.5 µs | 44.3 mJ | 28 |

- Against the faster FAISS setting: 3.5× and 5.4× for the 4-bit kernel, 8.0× and 11.1× with the rotated first pass.
- It is not FAISS's answer. On 28 queries the BF16 scorer, and so every kernel here, returned a passage whose true
  score (FP64, stored embeddings) is below the best one, by 0.17% on average and 0.36% at most. FAISS returned a best
  passage on all 1,024. A second pass that compares in FP32 would close this; it is not built.
- What "stored" means here. The file of this corpus holds the embeddings already rounded to BF16 (`stored_dtype:
  bfloat16` in the record), and FAISS searched those values widened to FP32. The 28 queries are therefore the cost of
  rounding the score to BF16. The cost of rounding the embeddings themselves is not in that count.
- On 75,200 passages, stored in FP32 (`faiss-20261229-162705-860d7f`), both costs are counted. The BF16 scorer was
  below the true best on 95 of 2,048 queries, and an exact scan of the BF16 copies on 7, so rounding the score
  accounts for most of it. FAISS with FP16 storage was below the best on 1 query. Speed there: 46.4 µs against
  147.8 µs for FAISS with FP16 storage at batch 1, but FAISS is also slower than the PyTorch matmul (70.2 µs) on this
  corpus, so that mostly measures FAISS's cost per call.

The same comparison on a Modal L40S (`faiss-20261230-011721-bcda40`, gate passed). This GPU is not at a power cap, so
the watts differ between implementations:

| 1,048,576 passages × 768 | Batch 1 | Batch 16 | GPU watts, batch 1 | GPU energy per call, batch 1 |
|---|---|---|---|---|
| FAISS, FP32 storage | 4,587.8 µs | 5,337.3 µs | 239.1 | 1,096.7 mJ |
| FAISS, FP16 storage | 2,487.8 µs | 2,946.1 µs | 292.4 | 727.4 mJ |
| PyTorch BF16 matmul + argmax | 2,345.9 µs | 2,515.8 µs | 304.0 | 713.2 mJ |
| Two-pass, 4 bits | 644.0 µs | 685.4 µs | 301.0 | 193.8 mJ |
| Rotated (corpus fit), 2 of 6 groups | 290.7 µs | 351.7 µs | 275.3 | 80.0 mJ |

- Against the faster FAISS setting: 3.9× and 4.3× for the 4-bit kernel, 8.6× and 8.4× with the rotated first pass. The same 28
  queries of 1,024 have a passage below the true best; FAISS has none.
- At 262,144 passages (`faiss-20261230-011442-6fa450`): 182.5 µs two-pass and 81.8 µs rotated against 655.8 µs for FAISS
  with FP16 storage at batch 1 (3.6× and 8.0×); 13 of 1,024 queries below the true best.
- The two fits again (`turned-20261230-012012-29a0a9`, CUDA-graph times): corpus fit 266.7 / 325.4 µs at batch 1 / 16,
  query fit 267.5 / 337.7 µs.
- Limits of the comparison: two GPU types, one run each, top-1, no cuVS, no approximate index. FAISS ran with its
  default resources.

## 5. Energy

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

- The energy saved is the time saved. The GPU draws the same power with either head (the laptop sits at its
  115 W cap; the L40S drew 0.5% more with the two-pass head), so joules per token fall as time per token does.
- The approximate INT4 heads save as much per token and a little less per correct answer, because they answered
  slightly fewer questions correctly.
- Per query in retrieval, from the tables above: 339 mJ for a BF16 scan of 1,048,576 passages, 99 mJ two-pass, 43 mJ
  with the rotated first pass.
- Where the GPU is not at a power cap, the kernels also draw different power. On the L40S at 1,048,576 passages
  (`turned-20261230-012012-29a0a9`, batch 1): 311.7 W for the BF16 scan, 313.5 W two-pass, 294.7 W with the rotated
  first pass, so 724, 194 and 79 mJ per call.
- How far to trust the reading (`powercheck-20261229-161606-dd994d`, laptop, synthetic load): under load the
  sampled power agreed with the GPU's own energy counter within 0.68% over five 20-second windows, when the counter
  was read once at each end. Read 10 times a second the counter reported 1.41× the sampled power, and at 100 times a
  second 3.50×: on this driver every read adds to it. So the counter is not polled, and nothing here is calibrated
  against a wall meter. On the L40S (`powercheck-20261230-010940-966e05`) the two agreed within 0.43%, and reading the
  counter often did not change it.
- Not measured: energy at a fixed request rate (a served GPU that is not saturated idles more instead of finishing
  sooner), and anything outside the GPU.

## 6. The suite on a second GPU

`cloud/modal_app.py` runs the suite of `tpc/bench/suite.py` in a container built from `requirements.lock`.

Smoke test of 2026-12-28: all 11 steps and every gate passed on an NVIDIA L4 (driver 620.70.10), with Qwen3-0.6B
and the vLLM step (`suite-20261229-052213-44ab28`, files in `results/cloud/modal-l4-20261228-213218/`).
The steps took 600 s.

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

Rerun on 2026-12-29 after four bug fixes, with the image now built from `requirements.lock`: all 11 steps and
every gate passed again (`suite-20261229-162227-5423bf`, files in `results/cloud/modal-l4-20261229-083249/`), and
209 of 209 locked packages were installed at the locked version. The verify run compared 1,024 tokens with vLLM's
own head, 0 differed, and the gate passed (`e2egate-20261229-163246-1e7be3`). Modal preempted the first container
during the vLLM step and started the function again; the records are those of the second start. An earlier attempt
(`results/cloud/modal-l4-20261229-081605/`) failed in a new test, and the suite then held back the other ten steps,
as it now should.

## 7. After an outside review: the fixes, and the measurements repeated

An outside review of 2026-12-30 found two inputs on which the search returned a wrong winner, weaknesses in the
serving gate, and a sampling error in the retrieval timings. It disputed no recorded number, and its own rerun of
the head on the 14,386 captured states found 0 pruning errors. This section has what was changed and what was
measured again. Every run here is from a committed revision (`d9f7d4e` or `0504c1d`, no `-dirty`), on mains, with
its gate first. [METHOD.md](METHOD.md), "Where the bounds hold" and "Four questions, four comparisons", has the
reasoning.

### The two wrong winners

| Input | What went wrong | Fix | Test |
|---|---|---|---|
| Head rows of about 2⁻⁷⁶ with a query of 2⁶⁰ | The kernel computed the error norms of the rows in FP32, where they underflowed to zero. With no error to allow for, every block was ruled out and id 0 came back | Norms in FP64 and rounded up; a head whose largest row norm is below 2⁻⁴⁰ is refused; a row whose squared norm is outside 2⁻⁴⁰ to 2¹⁰⁰ takes the full scan and is counted; the block of the first pass's leader is always re-scored | `tests/test_numeric_domain.py`, and a new family in the adversarial suite |
| Any index used inside `torch.autocast` | The first-pass matmul ran in BF16, so its rounding error was larger than the bound assumed. All four PyTorch searches dropped the winner | The bound arithmetic switches autocast off | The same file: four indexes, built and searched inside and outside autocast, on the CPU and the GPU |

`ROUND`, `SLACK` and `BOUND_UP` were not changed. Both inputs are synthetic; the review states that they do not
show that a recorded model run was wrong.

After the fix, on the laptop:

- The gate on captured states (`headcheck-20261230-225714-95c209`): 14,386 rows, 0 pruning errors, 0 invalid ids,
  11.0 of 9,496 blocks re-scored on average (p50 2, p99 159, largest 4,114). The counts are those of before.
- The adversarial suite (`headadv-20261230-225835-0b938a`): 191,161 rows, each one also run unpruned (the earlier
  suite ran 124,052 of its 186,361 rows unpruned), 0 pruning errors, 0 invalid ids, 0 violations of the bound, all 7
  weakened variants caught. A surviving variant now fails the suite. The new family scales weights and queries
  together over 34 heads: 15 accepted and 19 refused, none refused inside the stated range, 4,800 rows with 0
  errors, 4,115 of them sent to the full scan.
- 98,304 rows of that suite put the leader at a BF16 rounding midpoint. The kernel's pruned and unpruned results
  agree on all of them, and a cuBLAS matmul picks another token on 10,369. That is the difference between two
  orders of summation, and the reason the serving gate below has three checks.

### The serving gate

A verify run now makes three comparisons, and the timed runs start only after it has passed:

| Check | Compares | A failure means |
|---|---|---|
| A | Every token against vLLM's own head | Nothing: it is a reported count |
| B | Every token that differed in A, re-scored on the CPU with the tree of `tpc/arith.py` | Until 2026-12-31: the gate failed. Since then nothing: a reported count |
| C | Every row against the same kernel without pruning, inside the server, for the target and the draft head | Pruning changed the kernel's answer: the gate fails |

The gate is not run, which is never a pass, when a run compared no rows or fewer rows than its head scored, and
it fails when the head weights of the replay are not the ones the server scored with. A report says whether a
series was gated and withholds the comparison of a series whose gate failed. Series recorded before 2026-12-31
have checks A and B only; their reports say so.

### The head at batch 1 to 128

`headbench-20261230-225836-459f29` (laptop, captured Qwen3-4B states, clock not pinned; the gate of each batch size
passed first). Median of the rounds, microseconds per call:

| Batch | BF16 head | Two-pass | Against BF16 | Marlin FP8 | Marlin INT4 | Two-pass p50 / p95 / p99 | INT4: same token as BF16 |
|---|---|---|---|---|---|---|---|
| 1 | 1,466 | 433 | 3.39× | 717 | 385 | 426 / 471 / 488 | 50 of 50 |
| 4 | 1,419 | 449 | 3.16× | 730 | 397 | 441 / 492 / 586 | 197 of 200 |
| 8 | 1,438 | 480 | 3.00× | 745 | 410 | 467 / 554 / 605 | 395 of 400 |
| 16 | 1,481 | 498 | 2.98× | 779 | 454 | 489 / 579 / 617 | 783 of 800 |
| 17 | 1,932 | 911 | 2.12× | 793 | 613 | 870 / 1,140 / 1,303 | 838 of 850 |
| 32 | 1,982 | 1,016 | 1.95× | 843 | 660 | 986 / 1,215 / 1,352 | 1,569 of 1,600 |
| 33 | 1,976 | 1,433 | 1.38× | 943 | 823 | 1,406 / 1,569 / 1,900 | 1,629 of 1,650 |
| 48 | 2,024 | 1,561 | 1.30× | 991 | 870 | 1,474 / 1,755 / 1,952 | 2,370 of 2,400 |
| 49 | 2,031 | 2,009 | 1.01× | 1,172 | 1,039 | 1,895 / 2,152 / 2,492 | 2,417 of 2,450 |
| 64 | 2,079 | 2,084 | 1.00× | 1,216 | 1,091 | 2,044 / 2,303 / 2,390 | 3,151 of 3,200 |
| 128 | 2,332 | 4,168 | **0.56×** | 2,487 | 2,242 | 4,095 / 4,630 / 4,815 | 6,314 of 6,400 |

- **The lead is gone between batch 49 and 64, and at batch 128 the two-pass head is 1.8 times slower than the BF16
  head.** Up to batch 16 it is 3.0–3.4× faster, up to 32 about 2×, up to 48 about 1.3×.
- The cause is the first pass, not the survivors. The kernel loads its INT4 copy once per 16 rows, and the time
  steps up by 414, 418 and 448 µs at 17, 33 and 49 rows. A row re-scored 7.9 to 14.8 blocks on average at every
  batch size.
- From batch 17 on, both Marlin heads are faster than the two-pass head. They are approximate: the INT4 head picked
  another token on 49 of 3,200 rows at batch 64.
- This is one GPU and one model. A first pass that reads its copy once for more than 16 rows is not built
  ([ROADMAP.md](ROADMAP.md), section 1).

### Inside vLLM, held-out prompts, with the calibrated INT4 head

The latency series of section 1 again: 128 held-out requests, 8 in flight, up to 256 tokens, three server runs per
head in rotating order, clock not pinned (`e2e-20261230-233921-78cee4`). The verify run came first: 0 of 28,922
tokens differ from vLLM's head, and pruning changed 0 of 28,922 kernel rows (`e2egate-20261230-234114-97374f`,
GATE PASS). The INT4 head is the calibrated one this time.

| Head | Time per output token, p50, three runs | Median against stock | KV cache, tokens |
|---|---|---|---|
| Stock | 17.043, 17.036, 17.037 ms | | 31,744 |
| Two-pass | 16.083, 16.077, 16.071 ms | −5.6% | 30,208 |
| Marlin INT4, calibrated (approximate) | 16.000, 16.001, 16.001 ms | −6.1% | 30,208 |
| Plain BF16 through the plugin | 17.047, 17.047, 17.053 ms | +0.1% | 31,744 |

- The −5.6% of the first series repeats.
- **The calibrated INT4 head is 0.5% faster than the two-pass head** (16.001 against 16.077 ms; the runs do not
  overlap). What the two-pass head offers against it is the BF16 head's token, not speed.
- Both quantized heads leave 4.8% less memory for the KV cache. A workload limited by that memory was not measured.
- Answers with identical text, of 384 pairs: stock against two-pass 250, stock against stock 243, stock against
  the calibrated INT4 head 106. Batches form differently from run to run, so two runs of the same head differ too.

### The accuracy series stopped at its gate: one token of 292,602 is not the tree scorer's

The third serving series was to repeat the accuracy table of section 1 with three runs per head: all 1,119
held-out questions, up to 512 tokens, stock, two-pass and the calibrated INT4 head (`e2e-20261231-004912-7cd35f`).
Its verify runs come first, and **the gate of the two-pass head failed** (`e2egate-20261231-011439-46b961`), so no
timed run was started and this series has no latency and no three-run accuracy. The series was run again after the
gate was redefined (last points below); the result is in the next part.

| Check, two-pass head, 292,602 rows | Result |
|---|---|
| A: tokens that differ from vLLM's own head | 3 |
| B: of those, the token of the pinned tree scorer (`tpc/arith.py`) | 2 of 3: **GATE FAIL** |
| C: rows where pruning changed the kernel's own answer | 0 of 292,602 |

The failing row, from the gate's record:

| | Two-pass head (token 44364) | vLLM's head (token 6865) |
|---|---|---|
| Score in FP64 | 39.12500378 | 38.88720763 |
| Tree sum in FP32, before the rounding to BF16 | 39.125 | 38.88720703 |
| Pinned tree score, BF16 | 39.0 | 39.0 |
| vLLM's logit | 39.0 | 39.0 |

- BF16 values are 0.25 apart here, and 39.125 is the midpoint between 39.0 and 39.25. The true score is just above
  it. The tree's FP32 sum lands on the midpoint exactly and rounds to even, 39.0, which ties with the other token,
  and the lower id wins. The kernel sums the same products in another order, stays just above the midpoint and
  rounds to 39.25. In FP64 the kernel's token has the higher score.
- So pruning did nothing wrong: the kernel returned what its own full scan returns, on every row. What failed is
  the claim that the kernel returns the tree scorer's token. The outside review had predicted this from constructed
  rows (159 of 2,048 rows placed at a midpoint); this is the first one seen on served text.
- The check understates how often it happens. Check B replays only the tokens that differ from vLLM's head. A row
  on which the kernel agrees with vLLM and the tree does not is never replayed.
- What stands: every earlier serving gate passed under the same rule, on its own rows. What does not stand without
  a decision: "the pinned scorer's token" as the description of the served head. The head kernel is exact against
  its own full scan (BF16 products, FP32 sums in the kernel's order, one rounding to BF16, lower id on a tie); the
  tree of `tpc/arith.py` is the reference of the PyTorch searches.
- **Decided on 2026-12-31: the serving gate is check C**, the comparison with the kernel's own full scan on every
  row, and the tree replay is a reported count. Under that rule this verify run passes
  (`e2egate-20261231-064731-4cb7bf`); the failed gate stays in the record. Every serving gate before this one was
  decided by the tree replay and passed under it.
- From the two verify runs, one run each: the two-pass head answered 1,026 of 1,119 correctly and the calibrated
  INT4 head 1,018. The calibrated INT4 head differs from vLLM's head on 1,745 of 293,778 tokens (0.59%).

### The accuracy series, run again: three runs per head

The same series after that decision, from commit `9fddae2` (`e2e-20261231-114218-ac6f10`): all 1,119 held-out GSM8K
questions, Qwen3-4B, up to 512 tokens, 8 in flight, laptop on mains, driver 580.196.11, clock not pinned. The verify
runs came first and the gate passed (`e2egate-20261231-120901-752df7`): pruning changed 0 of 292,727 rows.

| Head | Correct of 1,119, three runs | Sum of 3,357 | Time per output token, p50, ms | Against stock |
|---|---|---|---|---|
| Stock | 1,027, 1,019, 1,027 | 3,073 | 17.282, 17.326, 17.299 | |
| Two-pass | 1,024, 1,023, 1,026 | 3,073 | 16.305, 16.303, 16.332 | −5.7% |
| Marlin INT4, calibrated | 1,015, 1,014, 1,025 | 3,054 | 16.250, 16.242, 16.252 | −6.1% |

- Two-pass is faster than stock, and its accuracy cannot be told apart from stock's.
- Calibrated INT4 is 0.4% faster than two-pass, and faster in every run. What two-pass offers against it is the full
  scan's token, not speed.
- Calibrated INT4 has 19 fewer correct answers in total, but its runs overlap the stock runs. Against the first stock
  run the sign test gives p = 0.06, 0.04 and 0.86. No test was run over the three rounds together. This series does
  not show an accuracy cost for calibrated INT4, and does not rule one out.
- Tokens that differ from vLLM's own head in the verify runs: two-pass 4 of 292,727, all 4 the tree scorer's token;
  calibrated INT4 1,745 of 293,778 (0.59%).
- It agrees with the series of section 1 (`e2e-20261229-103726-06a727`), where two-pass was 5.5% faster than stock.
- A first attempt the same morning (`e2e-20261231-064746-4aa9fd`) has only its two-pass verify run, whose gate passed
  (`e2egate-20261231-070159-66ecff`). The NVIDIA driver was upgraded while it ran, which probably ended it.

### Speculative decoding with a draft-only arm

The series of section 2 with a fourth arm, `two-pass-draft`: the two-pass head on the draft model only, vLLM's own
head on the target. 512 held-out requests, up to 512 tokens, 8 in flight, three server runs per arm.

| Time per output token, p50, three runs | Stock | Target head only | Draft head only | Both heads |
|---|---|---|---|---|
| Laptop (`e2e-20261230-235913-f18b4e`) | 9.690, 9.683, 9.691 ms | 9.503, 9.537, 9.536 ms | 9.388, 9.384, 9.386 ms | 9.203, 9.244, 9.214 ms |
| Change of the median | | −1.6% | −3.1% | −4.9% |
| Modal L40S (`e2e-20261231-065642-5d3d49`) | 6.578, 6.564, 6.574 ms | 6.434, 6.432, 6.430 ms | 6.324, 6.330, 6.337 ms | 6.200, 6.209, 6.201 ms |
| Change of the median | | −2.2% | −3.7% | −5.7% |
| Correct of 512, laptop | 476, 473, 481 | 478, 481, 479 | 478, 478, 480 | 480, 481, 478 |
| Correct of 512, Modal | 476, 478, 479 | 477, 477, 477 | 476, 477, 477 | 476, 477, 476 |

- The draft head is the larger share on its own, and the two effects nearly add up: −1.6% and −3.1% against −4.9%
  together on the laptop, −2.2% and −3.7% against −5.7% on the L40S.
- Gates, all PASS. Laptop: 1 of 156,492 verification tokens differs from vLLM's head with both heads and 1 of
  155,904 with the target head only, each the pinned scorer's token; 0 of 119,989 draft tokens differ; pruning
  changed 0 kernel rows on either head (`e2egate-20261231-000858-3308c4`, `e2egate-20261231-000901-93df4c`). Modal:
  2 of 156,084 and 2 of 155,660, 0 of 119,625 draft tokens, 0 kernel rows (`e2egate-20261231-070515-5e0d2e`,
  `e2egate-20261231-070517-f8b80e`).
- On the laptop 2.40 of 3 draft tokens were accepted per verification, the same in all six runs that count it
  (2.403 to 2.406). The Modal job ran the revision before that counter.

**An approximate head on the draft model.** A draft token is only a proposal and the target checks every one, so
the draft head does not need the exact token. The arm `marlin-int4-draft` puts vLLM's INT4 kernel (round to
nearest) on the draft model's head and leaves the target's alone. Laptop, same setting, three runs per arm
(`e2e-20261231-012911-468eaf`):

| | Stock | Two-pass on the draft head | Marlin INT4 on the draft head |
|---|---|---|---|
| Time per output token, p50 | 9.656, 9.678, 9.684 ms | 9.367, 9.372, 9.381 ms | 9.376, 9.367, 9.400 ms |
| Change of the median | | −3.2% | −3.1% |
| Draft tokens accepted per verification, of 3 | | 2.404, 2.409, 2.401 | 2.391, 2.387, 2.386 |
| Correct of 512 | 478, 478, 481 | 477, 476, 474 | 480, 479, 479 |

- **The two draft heads cannot be told apart in time**: their runs overlap. The rule set before the run asked for
  a lower time with runs that do not overlap, so the approximate head is not a win here, and it is not a loss.
- The INT4 head proposed another token than vLLM's draft head on 3,924 of 119,832 draft rows (3.3%) in its verify
  run; the two-pass head on 0 of 119,989. Acceptance fell from 2.40 to 2.39 draft tokens per verification. The
  kernel time the INT4 head saves is cancelled by the proposals it loses.
- So on this pair of models the exact head on the draft model costs nothing against the approximate one. It also
  gains nothing in time; what it gives is a draft stream that equals vLLM's.

### Retrieval over every query

The earlier timings replayed 20 random batches per size, so at batch 1 they timed 20 of the 1,024 queries. For the
rotated first pass with two groups those 20 queries re-scored 24.6 blocks on average against 95.7 over all queries
(the review's count). Every timing below is a full pass over all 1,024 queries in a shuffled order, and each batch
is also timed alone. The corpus is no longer rounded down to a multiple of the block size.

Laptop, 1,048,576 passages × 768 (`turned-20261230-232626-b43bc3`, `retrieval-20261230-233737-3712c1`):

| First pass | Batch 1, mean | p50 / p95 / p99 / slowest | Batch 16, mean | p50 / p95 / p99 / slowest | Blocks re-scored |
|---|---|---|---|---|---|
| BF16 matmul + argmax | 2,950.1 µs | 2,960 / 2,964 / 2,968 / 2,989 | 3,265.4 µs | 3,264 / 3,271 / 3,301 / 3,302 | |
| Two-pass, 4 bits | 858.7 µs | 857 / 862 / 866 / 888 | 931.9 µs | 916 / 923 / 928 / 966 | 13.8 |
| Rotated, query fit, 3 of 6 groups | 496.3 µs | 496 / 500 / 509 / 529 | 572.5 µs | 558 / 574 / 583 / 585 | 24.7 |
| Rotated, query fit, 2 of 6 groups | 372.8 µs | 369 / 380 / 430 / 977 | 482.3 µs | 441 / 608 / 1,062 / 1,069 | 95.7 |
| Rotated, corpus fit, 2 of 6 groups | 371.4 µs | 369 / 377 / 417 / 682 | 466.1 µs | 442 / 569 / 764 / 770 | 70.6 |
| Rotated, query fit, 1 of 6 groups | 502.2 µs | 254 / 2,400 / 3,092 / 3,098 | **2,921.5 µs** | 3,324 / 4,367 / 4,538 / 4,557 | 6,008.0 |

- The means of the settings that mattered hardly moved: 372.8 µs against 373.8 µs before for two groups, 858.7
  against 862.2 for the 4-bit kernel. The speed-ups stand: 3.44× and 3.50× over the BF16 scan for the 4-bit kernel,
  7.9× and 7.0× with two rotated groups.
- **The one-group setting was badly understated at batch 1**: 502 µs over all queries against 307.5 µs in the
  20-query sample. Its median query takes 254 µs and its slowest twentieth 2,400 µs or more.
- The tail is new information. With two groups the slowest query takes 2.6 times the mean (977 µs), and at batch
  16 the p99 batch takes 1,062 µs against a mean of 482. The corpus fit has the shorter tail.

Against FAISS, blocking calls (`faiss-20261230-232029-2c7bfc` on the laptop, `faiss-20261231-070249-2b94e9` on a
Modal L40S; both gates passed):

| 1,048,576 passages × 768 | Laptop, batch 1 | Laptop, batch 16 | L40S, batch 1 | L40S, batch 16 |
|---|---|---|---|---|
| FAISS, FP32 storage | 5,919.1 µs | 6,638.6 µs | 4,594.5 µs | 5,344.2 µs |
| FAISS, FP16 storage | 3,085.9 µs | 5,074.8 µs | 2,489.2 µs | 2,940.0 µs |
| PyTorch BF16 matmul + argmax | 2,965.5 µs | 3,286.3 µs | 2,348.0 µs | 2,518.3 µs |
| Two-pass, 4 bits | 872.4 µs | 937.2 µs | 645.6 µs | 687.8 µs |
| Rotated (corpus fit), 2 of 6 groups | 385.1 µs | 480.8 µs | 293.4 µs | 353.9 µs |
| Two-pass against the faster FAISS | 3.54× | 5.41× | 3.86× | 4.27× |
| Rotated against the faster FAISS | 8.01× | 10.56× | 8.49× | 8.31× |
| Slowest call, rotated / FAISS FP16 | 701 / 3,128 µs | 826 / 6,247 µs | 540 / 2,585 µs | 1,650 / 2,969 µs |

- The ratios against FAISS are those of the sampled runs within a few percent (3.5× and 5.4×, 8.0× and 11.1× on
  the laptop before).
- The answer is still not FAISS's: on 28 of the 1,024 queries the kernels return a passage below the true best,
  by 0.172% on average and 0.359% at most, and FAISS on none.
- On the L40S the rotated kernel over all queries (`turned-20261231-070621-bf9fdd`) takes 268.2 µs at batch 1 and
  325.7 µs at batch 16 with the corpus fit, against 619.3 and 657.6 µs for the 4-bit kernel. At 262,144 passages
  (`faiss-20261231-070005-321573`): 184.0 µs two-pass and 83.9 µs rotated against 663.6 µs for FAISS with FP16
  storage (3.61× and 7.91×).
- A new order of the queries in every round, and the cost of building
  (`turned-20261231-012129-a3d4b7`, `faiss-20261231-012526-3d0421`, laptop). The three rounds, each with its own
  shuffle, agree within 0.2% at batch 1 and within 0.6% at batch 16 (two-pass 927.8, 928.9 and 933.6 µs; rotated
  with the corpus fit 465.6, 466.0 and 465.9 µs), so which queries share a batch matters little. Against FAISS:
  3.54× and 5.39× for the 4-bit kernel, 8.02× and 10.52× rotated.

| Index, 1,048,576 passages (1,611 MB of BF16 rows) | Fit | Build | Extra storage | Paid back against FAISS FP16, batch 1 |
|---|---|---|---|---|
| FAISS, FP32 or FP16 storage | | 0.80 s, 0.86 s | none: the rows are the index | |
| Two-pass, 4 bits | | 0.77 s | 448.8 MB (0.28×) | after 347 queries |
| Rotated (corpus fit), 2 of 6 groups | 0.19 s | 6.74 s | 176.7 MB (0.11×) | after 2,563 queries |
| Rotated (corpus fit), 3 of 6 groups | 0.19 s | 6.87 s | 245.9 MB (0.15×) | after 2,738 queries |

  Builds were timed once. The kernels keep the BF16 rows and add their first-pass copy; FAISS keeps FP32 or FP16
  rows and nothing else. The rotated index takes about 7 s to build, nine times the plain one.
- One slip of the rerun: the first laptop run of the rotated kernel (`turned-20261230-231339-53ad57`) ended with an
  out-of-memory error while it timed each query alone, after its gates and means were recorded. The per-call
  timing now uses one CUDA graph; `turned-20261230-232626-b43bc3` is the complete run.

## Terms

| Term | Meaning |
|---|---|
| First pass, or screen | The scan over the low-bit copy. The code calls it the screen |
| Second pass, or re-score | Native scores for the candidates the bound could not rule out |
| Pinned native scorer | The reference a result is exact against: `tpc/arith.py` (exact products, a fixed pairwise tree sum, one rounding, the lower id on a tie) and, for the Triton head, the kernel's own full scan |
| Gate | The check a benchmark makes before it times anything: its two-pass result against the full native scan. It prints `GATE PASS` or `GATE FAIL`, and a failed gate yields no speed number |
| Fallback | A row that cannot be certified takes the full native scan. Fallbacks are counted and reported |
| Group | The dimensions that share one scale and one error norm: 128 in the head kernel |
| Block | 16 neighbouring candidates, which the head kernel re-scores together |
| Rotated first pass | The first pass scores in a basis fitted to data, with more of the bits in the leading groups. The code and the records say `turned`, because the bound needs no property of the matrix ([METHOD.md](METHOD.md), section 9) |
| Work study | A run that counts candidates and models bytes read. No kernel, no time |
| Verify run | A vLLM run in which vLLM's own head is computed next to the two-pass head and every token is compared. It is never timed |
| Arm | One way of serving in an end-to-end run: `stock` (vLLM's own head), `two-pass`, `two-pass-target` (two-pass on the target model only, when a draft model is used), `marlin-int4`, `marlin-int4-gptq` (calibrated), `bf16-direct` (a control) |
| TTFT, TPOT | Time to first token, and time per output token after the first |
| Captured, synthetic | Captured tensors come from a model or a public data set. Synthetic ones are random: they check the code and show trends |
| Marlin | vLLM's quantized matmul kernels, used here as approximate INT4 and FP8 heads to compare with |

## Limits

- One model family and two GPU types. The serving numbers are Qwen3-4B, with Qwen3-0.6B as the draft model, on a
  laptop RTX 4090 and an L40S. Other heads, GPUs and memory bandwidths may change the balance.
- The head kernel is top-1, BF16 and greedy. Sampling, logprobs, penalties and grammars take vLLM's own path. The
  PyTorch reference handles top-k and FP32; no kernel does.
- The vLLM plugin patches internal methods of vLLM 0.35.0 and refuses to start on any other version.
- The head kernel takes a contiguous BF16 matrix and refuses anything else.
- Retrieval was measured on one corpus with one embedding model, top-1 in the kernel, and timed against FAISS once
  on each of two GPUs.
- The indexer evidence is one model and three documents, as work counts and modelled bytes. Its native scorer is an
  FP64 reference, not the arithmetic of a serving backend.
- Accuracy was measured with three runs per head on two data sets and one model.
- The head kernel's guarantee holds inside a stated numeric range ([METHOD.md](METHOD.md), "Where the bounds
  hold"). Outside it a row takes the full scan, and a head that is too small in scale is refused.
- Above batch 48 the head kernel is not faster than the BF16 head on the laptop GPU, and at batch 128 it is slower.
- Energy is the GPU's own power reading, not a wall meter, and on the laptop the GPU is always at its power cap.
- Nothing here is claimed as new. Read [PRIOR_ART.md](PRIOR_ART.md) before citing or building on it.
