# Qwen vs DeepSeek sparse attention

The fundamental reason is that **Qwen's sparse attention indexer gives us more memory bandwidth to save and a simpler scoring function to bound tightly.** DeepSeek's indexer is already heavily optimized for low-precision storage and has a more difficult mathematical structure.

There are five reasons.

## 1. Qwen starts at 16 bits, DeepSeek starts at 8 bits

Our algorithm benefits from the difference between the screening precision and the original precision.

For a 128-dimensional index key, using the current proposed packed representation:

| Component | Qwen QSA | DeepSeek DSA |
|---|---:|---:|
| Original precision | BF16 (default) | FP8 |
| Original key payload | 256 bytes | 128 bytes |
| INT4 screening values | 64 bytes | 64 bytes |
| Scales and error metadata | 14 bytes | 14 bytes |
| Total screening payload | 78 bytes | 78 bytes |
| Maximum payload saving | **69.5%** | **39.1%** |
| Ideal payload speedup before rescoring | **3.28×** | **1.64×** |

DeepSeek has already captured much of the benefit we are trying to achieve through quantization.

### What happens when we rescore candidates?

Assuming we retain the original keys and fetch them for the second pass:

| Candidates rescored | Qwen ideal traffic speedup | DeepSeek ideal traffic speedup |
|---:|---:|---:|
| 0% | 3.28× | 1.64× |
| 5% | 2.82× | 1.52× |
| 10% | 2.47× | 1.41× |
| 20% | 1.98× | 1.24× |
| 30% | 1.65× | 1.10× |
| 40% | 1.42× | **0.99×** |
| 60% | 1.11× | 0.83× |
| 80% | 0.91× | 0.71× |

These are idealized memory-traffic ratios, excluding computation, cache effects, alignment and selection overhead.

**Qwen can afford to rescore approximately 69% of candidates before losing its theoretical bandwidth advantage. DeepSeek can afford only 39%.**

## 2. Qwen's scoring function is simpler

The scoring functions implemented in our research prototype are different.

### Qwen sparse attention

\[
S_i=\sum_{h=1}^{H}\max(0,q_h^\top k_i)
\]

Each query head contributes a nonnegative score.

### DeepSeek sparse attention

\[
S_i=g_i\sum_{h=1}^{H}w_h\max(0,q_h^\top k_i)
\]

Here, the head weights \(w_h\) can be positive or negative, and \(g_i\) represents the key's scaling factor.

Consider this illustrative example.

| Head | ReLU score | Qwen contribution | DeepSeek weight | DeepSeek contribution |
|---|---:|---:|---:|---:|
| 1 | 10 | 10 | +1 | 10 |
| 2 | 8 | 8 | −1 | −8 |
| 3 | 7 | 7 | +1 | 7 |
| 4 | 6 | 6 | −1 | −6 |
| **Total** | | **31** | | **3** |

Suppose each head's score has a certified error of ±1.

An independent conservative bound gives:

- Qwen score interval: **[27, 35]**
- DeepSeek score interval: **[−1, 7]**

The absolute uncertainty is the same, but the DeepSeek score is much smaller because of cancellation.

This can make it harder to distinguish competing candidates. A joint bound can exploit some of that cancellation, which is why our `joint_active` method is worth investigating.

## 3. DeepSeek has many more query heads

Our current experimental configurations use:

| Property | Qwen QSA preset | DeepSeek DSA preset |
|---|---:|---:|
| Query heads | 4 | 64 |
| Dimensions per head | 128 | 128 |
| Head weights | Uniform | Learned, signed |
| Top-k | 512 | 2,048 |

The four-head Qwen configuration is still a research preset that needs confirmation against a specific checkpoint.

Our Cauchy–Schwarz bound for each head is approximately:

\[
\rho_h =
\sum_g
\|q_{h,g}\|_2
\|k_g-\hat{k}_g\|_2
\]

When we combine independent bounds, the total uncertainty becomes:

\[
\rho_{\text{total}}
=
\sum_h |w_h|\rho_h
\]

Every additional head can contribute uncertainty.

The key difficulty is that all heads share the **same quantization error vector**, while the independent bound allows each head to experience its own worst-case error simultaneously.

That makes the independent bound unnecessarily pessimistic.

### Why our joint bound is especially attractive for Qwen

For nonnegative weights, we can express the ReLU sum using a maximum over subsets of heads.

\[
\sum_h\max(0,x_h)
=
\max_{A\subseteq\{1,\dots,H\}}
\sum_{h\in A}x_h
\]

This lets us apply Cauchy–Schwarz to the combined query vector:

\[
\left\|\sum_{h\in A}q_h\right\|_2
\|k-\hat{k}\|_2
\]

This is potentially much tighter.

However, the number of subsets grows exponentially.

| Heads | Possible subsets |
|---:|---:|
| 4 | 16 |
| 8 | 256 |
| 16 | 65,536 |
| 32 | 4.29 billion |
| 64 | 18.45 quintillion |

For four heads, subset enumeration is practical to investigate. For 64 heads, it is computationally prohibitive, and the signed weights also invalidate this particular formulation.

DeepSeek therefore needs a different strategy, such as the activation-aware joint bound in the current implementation.

## 4. Our current experiments demonstrate the difference

This is the most important evidence we have so far.

Using 32,768 synthetic keys with an INT4 first pass and joint seeded rescoring:

| Data structure | Qwen BF16 keys rescored | DeepSeek FP8 keys rescored |
|---|---:|---:|
| Random | 21.32% | 99.77% |
| Moderately structured | 8.26% | 96.63% |
| Highly structured | 9.90% | 88.15% |

### Percentage of native scoring avoided

```text
Random data

Qwen       ████████████████░░░░  78.68%
DeepSeek   ░░░░░░░░░░░░░░░░░░░░   0.23%

Moderately structured data

Qwen       ██████████████████░░  91.74%
DeepSeek   █░░░░░░░░░░░░░░░░░░░   3.37%

Highly structured data

Qwen       ██████████████████░░  90.10%
DeepSeek   ██░░░░░░░░░░░░░░░░░░  11.85%
```

Source: [indexer benchmark results](../results/indexer_bench.jsonl), run `indexer-20261228-205238-e754ec`.

These results are synthetic. They demonstrate a problem with the current technique under those configurations. They do not establish that real DeepSeek tensors will behave identically.

## 5. Qwen compresses historical tokens into blocks

Under the four-token compression configuration being considered, Qwen's indexer operates over compressed blocks, while DeepSeek's operates over individual token keys.

For a 128K-token context:

| Property | Qwen QSA | DeepSeek DSA |
|---|---:|---:|
| Historical tokens | 131,072 | 131,072 |
| Index keys | 32,768 | 131,072 |
| Selected keys | 512 | 2,048 |
| Selection fraction | 1.56% | 1.56% |
| Native key payload | 8 MiB | 16 MiB |

There is an important nuance here.

DeepSeek actually has **more absolute memory traffic available to optimize** at equivalent context length. Its larger top-k alone does not make the problem harder because the selection fractions can be identical.

That is one reason I would keep DeepSeek on the research roadmap. We need matched-context experiments that isolate head count, precision and signed weights before attributing the observed differences to any single factor.

---

## Could we make DeepSeek work?

Yes. I would investigate several alternatives.

| Research direction | Potential benefit | Difficulty |
|---|---|---|
| INT6 screening instead of INT4 | Tighter error bounds | Low |
| Activation-aware joint bounds | Exploit cancellation across active heads | Medium |
| Smaller quantization groups | Reduce quantization error | Medium |
| Query-aware residual projections | Tighter directional error estimates | High |
| Progressive FP8 bit-plane storage | Avoid maintaining a complete additional key copy | High |
| Adaptive precision per candidate | Refine only ambiguous candidates | High |
| Partial-head evaluation | Avoid computing every head for easy candidates | High |

Our existing INT6 experiments are particularly revealing.

| DeepSeek screening precision | Native rescoring required | Modeled traffic relative to native |
|---|---:|---:|
| INT4 | 78–100% | 1.39–1.61× |
| INT6 | 4.8–19% | 0.91–1.05× |

INT6 dramatically improves pruning, but the additional screening bytes consume almost all the savings.

**This is the fundamental DeepSeek challenge: fewer bits produce insufficiently tight bounds, while more bits leave insufficient bandwidth savings.**

## My recommendation

I would pursue the applications in the following order.

1. **Qwen BF16 sparse attention** — establish whether the technique transfers successfully to a real learned indexer.
2. **Qwen FP8 sparse attention** — isolate the effect of reduced native precision while keeping the scoring architecture similar.
3. **DeepSeek FP8 sparse attention** — investigate stronger certificates and alternative storage layouts.

The second experiment is especially valuable scientifically because it helps separate the influence of numerical precision from architectural complexity.

Ultimately, I would treat DeepSeek as the harder research problem and Qwen as the more achievable next demonstration. Successfully solving DeepSeek could be a substantially more interesting research contribution, provided we can overcome both its mathematical and hardware constraints.

---

## Appendix — Expanded research plan

## Where two-pass search has room to win

**Start with Qwen's BF16 indexer. Use Qwen FP8 to isolate the cost of lower native precision. For DeepSeek, investigate tighter error bounds and cheaper refinement before building a dedicated kernel.**

The challenge is to select exactly the same top-k keys as a specified native scorer while reading fewer bytes and reducing total selection time. A first pass scores every key using a compressed copy. A Cauchy–Schwarz bound rules out keys that cannot win. The second pass reads the original values for candidates still in contention.

Two factors determine how much this can save. The original key format sets the available byte budget. The score distribution and the tightness of the bound determine how many original keys must be read again.

## What the experiments show

The following results come from [indexer-20261228-205238-e754ec](../results/indexer_bench.jsonl), using the seeded joint bound (`joint+rescore`), 32,768 synthetic keys, 16 query rows, 128 dimensions per key and groups of 32. The structure parameter controls how strongly queries and keys share synthetic topic directions.

| Indexer preset | First pass | Keys rescored at structure 0 | At 0.5 | At 0.8 | Modeled key bytes relative to native |
|---|---|---:|---:|---:|---:|
| Qwen BF16 | INT4 | 21.32% | 8.26% | 9.90% | 0.39–0.52× |
| Qwen FP8 | INT4 | 22.18% | 7.87% | 10.32% | 0.69–0.83× |
| DeepSeek scaled FP8 | INT4 | 99.77% | 96.63% | 88.15% | 1.49–1.61× |
| DeepSeek scaled FP8 | INT6 | 17.32% | 15.99% | 18.63% | 1.02–1.05× |

**Qwen's two formats prune similar fractions of keys.** The BF16 version saves more bytes because each avoided read is twice as large. DeepSeek faces a second problem. INT4 leaves almost every key in contention. INT6 greatly reduces that fraction, yet its larger first pass consumes the savings in all three cases above.

These experiments measure distinct keys scored against a fixed arithmetic reference. The byte counts assume a packed representation. Neither real-model pruning nor GPU selector latency has been established. The presets change several variables together, so the table cannot identify a single cause of the pruning gap.

## The bandwidth limit

For a 128-dimensional key, the proposed INT4 layout needs 64 bytes of codes, 8 bytes of scales, 4 bytes of residual radii and 2 bytes of norm metadata. That totals 78 bytes. Retaining the original key for refinement increases resident storage by the same amount.

If the original key payload is B bytes and the fraction rescored is f, the idealized traffic ratio is **78/B + f**. A ratio below one means fewer key bytes read.

| Quantity | Qwen BF16 | Qwen FP8 or DeepSeek FP8 |
|---|---:|---:|
| Original payload | 256 bytes | 128 bytes |
| First pass alone | 30.5% | 60.9% |
| Traffic with 20% rescored | 50.5% | 80.9% |
| Break-even fraction rescored | 69.5% | 39.1% |
| Extra index-key residency with a separate proxy | 30.5% | 60.9% |

INT6 increases the first pass to 110 bytes under the same assumptions. On FP8, break-even drops to **14.1% rescored**. This explains why a seemingly good 16% refinement rate can still lose.

These estimates exclude per-key gains, alignment, cache effects, repeated seed reads, page lookups, temporary buffers, selection and cache maintenance. Physical traffic and elapsed time must be measured separately.

## Why the mathematical problem differs

The [scoring presets](../tpc/indexer/reference.py) use these forms, where each query head shares the same index key.

- **Qwen** uses $S_i = \sum_h \max(0, q_h^\top k_i)$.
- **DeepSeek** uses $S_i = g_i \sum_h w_h \max(0, q_h^\top k_i)$, with signed head weights and a positive key scale.

If the original key differs from its low-bit copy by a residual vector, every head sees that same residual. Bounding each head separately allows incompatible worst cases to occur simultaneously. A joint bound can exploit the shared direction.

For Qwen's unweighted sum, the sum of positive parts equals the maximum sum over all subsets of heads. With the experimental four-head preset, that gives 16 subsets. Computing the norm of each combined query can produce tighter bounds than summing the individual norms. Verify the actual checkpoint's head count before choosing this implementation.

DeepSeek's 64-head preset makes exhaustive enumeration impractical. Signed weights also invalidate the simple maximum-over-subsets identity. Positive and negative contributions can cancel in the score while their independent error allowances add. Cancellation can also help if a group of heads is known to be active and their signed query vectors are combined before bounding. The relevant measurement is uncertainty near the top-k cutoff, especially the gap between ranks k and k+1.

**Compare equal token contexts as well as equal key counts.** Assuming four tokens per Qwen block, a 131,072-token context yields 32,768 Qwen keys and 131,072 DeepSeek keys. Selecting 512 blocks and 2,048 tokens respectively keeps the same 1.56% fraction. DeepSeek then has twice the original key payload of Qwen BF16, so a successful method could save more absolute bytes. The equal-key experiment above gives DeepSeek a four-times-larger selection fraction.

## Recommended research directions

| Priority | Direction | Experiment and decision |
|---|---|---|
| 1 | Real Qwen BF16 and FP8 captures | Capture the same layers and prompts at 32K and 128K tokens, covering prefill and decode. Compare each format against its own native scorer. Establish whether the synthetic pruning advantage survives. |
| 2 | Isolate the DeepSeek pruning gap | Hold key count and k/N fixed. Vary head count, weight signs, query correlations and precision one at a time. Measure the cutoff gap, interval width and fraction of heads whose activation is uncertain. Use the largest measured effect to choose the next optimization. |
| 3 | Compare refinement schedules | Use seeded joint rescoring as the baseline. Compare independent bounds, joint checks only on undecided keys, one-shot membership certification and a few rounds of boundary refinement. Count repeated evaluations, threshold computations and synchronization. |
| 4 | Tighten DeepSeek's signed bounds | Combine definitely active heads using their signed query vectors. Bound uncertain heads separately. Compare smaller residual groups and a few stored residual projections. Charge all metadata and arithmetic against the keys saved. |
| 5 | Read precision progressively | Compare separate INT4 and INT6 copies with a split FP8 layout that reads trailing bits only for ambiguous keys. Require exact reconstruction of original FP8 codes, conservative prefix bounds and measured cache-update cost. |
| 6 | Skip head computations | Test whether a partial set of heads plus a conservative bound on the rest can reject a key early. Measure whether skipped dot products outweigh divergent execution and extra bookkeeping. |
| 7 | Choose the path by workload | Learn a dispatch threshold from context length, batch size, key format and observed refinement history. Freeze it before held-out evaluation. Include the cost of any screen already executed before falling back. |

## When to proceed

Proposed decision criteria for each indexer and precision separately:

1. **Correctness.** Reproduce the pinned native selection with deterministic tie handling, visibility masks, forced blocks and incomplete blocks. Check ordering if downstream attention depends on it. Fall back whenever the bound cannot certify the result.
2. **Feasibility.** Target at most 20% native refinement at both median and p95 on representative captures. Apply the tighter byte budget when necessary, especially for INT6 over FP8.
3. **Performance.** Target at least 1.2× complete selector speedup over the optimized native implementation, including selection, compaction and refinement. Measure memory residency, cache updates and short-context regressions.
4. **Serving impact.** Confirm that the gain survives full inference at a fixed memory budget and comparable concurrency.

The most informative next experiment is the paired Qwen BF16/FP8 capture. If both prune well but only BF16 wins on time, focus on storage and bandwidth. If DeepSeek still prunes poorly after matching the selection fraction, prioritize signed joint bounds and partial-head evaluation.
