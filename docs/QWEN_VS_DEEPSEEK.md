# Qwen's and DeepSeek's indexers as targets

Two sparse-attention indexers are public: the one in Qwen4 and the one in DeepSeek V3.2-Exp. This note says why they
are not equally good targets for a two-pass search, what synthetic tensors suggested, and what tensors captured from
Qwen4-35B-A3B then showed. Nothing has been measured on a DeepSeek model.

## The two indexers

Read from source on 2026-12-28 (vLLM 0.35.0 for Qwen, the V3.2-Exp reference code for DeepSeek). The capture of
Qwen4-35B-A3B later confirmed the Qwen column: 4 query heads of 128 dimensions, one key per block of 4 tokens, the
top 512 blocks.

| | Qwen | DeepSeek |
|---|---|---|
| Score of key i | `Σ_h relu(q_h · k_i)` | `g_i · Σ_h w_h · relu(q_h · k_i)` |
| Head weights | None | From a linear layer, so they can be negative |
| Query heads | 4 of 128 dimensions | 64 of 128 dimensions |
| Keys | One per block of 4 tokens; BF16 by default, FP8 optional | One per token; FP8 with a power-of-two scale per key |
| Kept | The top 512 | The top 2,048 |
| At 131,072 tokens | 32,768 keys, 8 MiB of BF16 key data | 131,072 keys, 16 MiB of FP8 key data |

Both keep the same share at that length (1.56%). They differ in three things that matter to a two-pass search: the
bytes of a native key, the number of heads, and the signs of the head weights.

## Bytes: what a first pass can save

For one key of 128 dimensions with groups of 32, the low-bit copy holds the codes, an FP16 scale and a one-byte
error norm per group, and two one-byte norms: 78 bytes at 4 bits and 110 bytes at 6 bits. The bytes read per key,
against a native scan, are then

```
first-pass bytes / native bytes  +  share of keys that still need a native score
```

| | BF16 keys (256 bytes) | FP8 keys (128 bytes) |
|---|---|---|
| 4-bit first pass alone | 0.30× | 0.61× |
| Share of keys that may be re-scored before the scan is no cheaper | 69.5% | 39.1% |
| 6-bit first pass alone | 0.43× | 0.86× |
| Share of keys that may be re-scored before the scan is no cheaper | 57.0% | 14.1% |

This is arithmetic on the layout in `tpc/quantize.py`, not a measurement. It leaves out everything a kernel adds:
alignment, selection, the second read of the seeds. It says that FP8 keys have already taken most of what a low-bit
copy can give. With FP8 keys a 6-bit first pass loses as soon as one key in seven needs a native score.

## The score: why DeepSeek's bound is wider

All heads read the same key, so they share one error vector. Three things follow
([METHOD.md](METHOD.md), section 6).

- Each head adds its own worst case. With the simplest bound the error of the score is `Σ_h |w_h| · ρ_h`, so at
  equal weights 64 heads carry sixteen times the allowance of 4.
- Negative weights cancel in the score, not in the bound. Take four heads with relu values 10, 8, 7 and 6, each
  known to ±1. Without weights the score is 31 and lies in [27, 35]. With weights +1, −1, +1, −1 it is 3 and lies in
  [−1, 7]. The interval is as wide as before and the score it must separate from its neighbours is about ten times
  smaller.
- A joint bound helps Qwen cheaply. For non-negative weights the sum of relus equals the largest sum over subsets of
  heads, so Cauchy–Schwarz can be applied to the summed query of each subset. Four heads have 16 subsets. Sixty-four
  heads have 2⁶⁴, and with signed weights the identity does not hold at all. `joint_active` in
  `tpc/indexer/certificates.py` is the bound for that case: heads that are surely active are bounded together, the
  rest one by one.

## What synthetic tensors suggested

Run `indexer-20261228-205238-e754ec`: 32,768 random keys, 16 query rows, groups of 32, the seeded search with the
joint bound (`joint+rescore`). "Structure" is how strongly queries and keys share planted directions. All settings
returned the native set.

| Preset | First pass | Keys needing a native score (mean) at structure 0 / 0.5 / 0.8 | Bytes read against a native scan |
|---|---|---|---|
| Qwen-like, BF16 keys | 4 bits | 21.32% / 8.26% / 9.90% | 0.39–0.52× |
| Qwen-like, FP8 keys | 4 bits | 22.18% / 7.87% / 10.32% | 0.69–0.83× |
| DeepSeek-like | 4 bits | 99.77% / 96.63% / 88.15% | 1.49–1.61× (a loss) |
| DeepSeek-like | 6 bits | 17.32% / 15.99% / 18.63% | 1.02–1.05× (a loss) |

- The two Qwen-like rows prune alike. The BF16 one reads fewer bytes because each avoided native key is twice as
  large.
- The DeepSeek-like preset loses twice: 4 bits rule out almost nothing, and 6 bits prune well but cost too much of
  an FP8 key.
- The presets differ in several things at once. The DeepSeek-like one has 64 signed heads and keeps 2,048 of the
  same 32,768 keys, which is 6.25% against 1.56%. The table cannot say which difference causes the gap.

## What captured tensors showed for Qwen

Run `indexerturned-20261229-195955-4bbdbd`: queries and keys captured from Qwen4-35B-A3B, 1,920 rows, BF16 keys. The
search returned the native top 512 on every row. [RESULTS.md](RESULTS.md), section 3, has the full table.

| First pass | Keys needing a native score, p50 / p95 | Bytes read against a native scan |
|---|---|---|
| 4 bits, groups of 32 | 62.3% / 89.5% | 0.794× |
| 6 bits, groups of 64 | 14.0% / 37.1% | 0.507× |

The synthetic tensors were too easy. At this number of keys they put a 4-bit first pass at 8% to 21% of the keys;
the model's own rows need 62.3% at the median. With 6 bits the scan reads about half the bytes, and at the longest contexts 0.45×, close
to the floor of 0.41× that the first pass alone costs. So the better of the two targets ends at roughly a factor of
two in bytes, with no kernel and no time measured.

## What this means for DeepSeek's indexer

- The byte arithmetic does not depend on the data. FP8 keys leave a 4-bit first pass 39.1% of the keys to re-score
  and a 6-bit one 14.1%.
- The synthetic numbers are not evidence about the model, in either direction. They were several times too
  optimistic for Qwen.
- Untested ideas that could change the balance: reading the FP8 key itself in two parts instead of keeping a second
  copy, smaller groups, and skipping heads for keys that are far from the cut-off, the approach of DoSA
  ([PRIOR_ART.md](PRIOR_ART.md)).

The open question in [ROADMAP.md](ROADMAP.md) comes first: whether a factor of two on Qwen's indexer is worth a
kernel. A DeepSeek indexer needs captured tensors before anything else is worth saying about it.
