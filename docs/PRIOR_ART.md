# Prior art

**The method in this repository is not new.** Screening with a cheap, low-precision score, bounding its error, and
re-scoring only the survivors at full precision is an established technique. It appears in database top-k processing,
inner-product search, attention acceleration, and several recent output-head implementations for language models.

This repository's aim is narrower: one small, tested code base that applies the technique to several places in
model inference, states exactly what is guaranteed, and measures latency honestly, including where it does not help.

How to read this page:

- The lists come from a literature review dated 2026-12-28.
- Descriptions and numbers are **the authors' own claims**. Nothing listed here was run or re-verified for this
  repository.
- Preprints change and repositories move. Check the source again before citing any of it.
- Before claiming anything here as a contribution, search again. An empty search result is not proof of novelty.

## Foundations

| Work | What it established | Limit for our purpose |
|---|---|---|
| [Fagin, Lotem, Naor: Optimal Aggregation Algorithms for Middleware](https://arxiv.org/abs/cs/0204046) (PODS 2001) | Exact top-k from lower and upper score bounds, without computing every score. The source of the interval rule in `tpc/select.py`. | Database setting; no low-bit model weights |
| [Interval-Based Pruning for Top-k Processing over Compressed Lists](https://www.microsoft.com/en-us/research/publication/interval-based-pruning-for-top-k-processing-over-compressed-lists/) | Interval pruning in classical information retrieval | Not specific to language models |
| [FEXIPRO](https://doi.org/10.1145/3035918.3064009) (SIGMOD 2017) | Exact inner-product retrieval with integer approximation and conservative bounds: a direct precedent for quantized screening followed by exact evaluation | Recommender retrieval, CPU |
| [Learning to Screen for Fast Softmax Inference](https://arxiv.org/abs/1810.12406) (ICLR 2019) | Screening a large-vocabulary output layer | Approximate, not certified |
| [SpAtten](https://arxiv.org/abs/2012.09852) (HPCA 2021) | Progressive precision in attention: fetch high bits first, more when needed | A confidence rule, not exact membership |

## Output heads: the same idea, already implemented by others

| Work | Relation |
|---|---|
| [LightHead](https://github.com/englishnoob999/LightHead) | A vLLM plugin with a screened language-model head: a low-bit pass over the whole vocabulary, error bounds, survivors recomputed from the 16-bit weights, the full head when a check fails. Its README (re-read 2026-12-29) calls its correctness "empirical, not a universal floating-point proof" and reports end-to-end gains with EAGLE-3 speculative decoding. Whether the draft head is screened too is not clear from the README |
| [CertINT4](https://github.com/liushiyi1994/certint4) and [vLLM RFC #76755](https://github.com/vllm-project/vllm/issues/76755) | INT4 screen with groups of 128, a conservative residual norm and an exact BF16 re-score: very close to the head in `tpc/head/` |
| [tintero, pull request #202](https://github.com/GodGMN/tintero/pull/202) | A bit-plane head with a Cauchy–Schwarz residual bound and exact re-scoring |
| [vLLM pull request #60566](https://github.com/vllm-project/vllm/pull/60566) | A screened head for GPUs proposed for vLLM |
| [vLLM pull request #64246](https://github.com/vllm-project/vllm/pull/64246) | A screened head for CPUs proposed for vLLM |
| [vLLM pull request #59973](https://github.com/vllm-project/vllm/pull/59973) (merged 2026-10-15) | A quantized private copy of the DRAFT model's head for speculative decoding; the target still verifies with its own BF16 head. Calls the head "the largest kernel in a draft step" and reports +18% decode speed at concurrency 1 |
| [vLLM pull request #62708](https://github.com/vllm-project/vllm/pull/62708) (merged 2026-11-16) | Load-time INT4 quantization of the head only. Reports GSM8K 89.76% against 89.08% (1,319 questions) and top-1 agreement with BF16 of 94.58%, against 98.14% for a BF16 rerun |
| [knlp, certified LM-head decode](https://github.com/mcgrof/knlp/blob/main/docs/lm-head-decode.md) | A basis fitted by PCA to decode hidden states, an int8 copy of the head in that basis, a residual norm per row and a Cauchy–Schwarz ceiling, in a Triton kernel, scored against the FP32 argmax. Its correction of November 2026: "Hidden states are not low-rank enough for a rank-1280 basis to transfer"; on held-out text the reduced basis reads more than the dense head |
| [FR-Spec](https://arxiv.org/abs/2502.14856) and later vocabulary-pruning work | The draft model's head is a large share of drafting time; they shrink its vocabulary. Approximate, and harmless because the target verifies. As reported by the search of 2026-12-29, not re-read |

**Search of 2026-12-29** (about 30 web searches and 25 pages by a search agent; the vLLM pull requests, knlp and LightHead's
README were then read a second time). What it changes for the claims of this repository:

- **Speculative decoding.** Screening the target's verification rows and speeding up the draft model's head are both
  public (the three vLLM pull requests above, LightHead). That the draft head is the larger part is established. This
  repository's split under greedy verification (`e2e-20261229-135320-5a282e`) agrees with it and is not a discovery.
- **Near-ties.** vLLM pull request #60566 reports "12 greedy argmax flips, all sub-ulp ties on a BF16 rounding midpoint"
  in 1.36 million greedy rows, and knlp writes "A bf16 dense head is therefore not an exact reference". The rate
  measured here and the replay gate are this repository's own measurements of a known effect.
- **Exact against approximate INT4 at equal speed.** Head-only INT4 on GSM8K exists (#62708). The search did not find the
  same comparison at equal speed with both a plain and a calibrated INT4 head on two data sets. Not finding it proves
  nothing.
- **The draft token as a seed.** An earlier version of this page said this was covered by the earlier work. The search
  could not confirm that: the heads it read seed from their own first pass. Here it brought no gain; it is not claimed
  either way.
- **A rotation fitted to hidden states.** knlp and #60566 ("A rank-256 SVD bound rules out almost nothing (flat
  spectrum)") report the same negative result as `turned-20261229-152145-5f3dcd`.
- Not checked: Google Scholar, Semantic Scholar, OpenReview; one reference cited by CertINT4 could not be located.

The Triton head in `tpc/head/kernel.py` was written independently in an earlier project and carried over. It makes no
claim to be the first or the fastest of these.

## Sparse-attention indexers

These are the closest works for `tpc/indexer/`.

| Work | What its authors report | How it differs from an exact two-pass indexer |
|---|---|---|
| [DoSA](https://arxiv.org/abs/2610.13990) | Certified pruning for attention indexers: seed keys set a safe threshold, joint residual bounds across query heads, activation-aware handling of negative head weights, exact scores for survivors | **Closest overlap.** The joint bounds in `tpc/indexer/certificates.py` are the same family of idea. DoSA mainly avoids evaluating all heads; this repository looks at key precision |
| [LIGER](https://arxiv.org/abs/2612.17562) | Low-bit grouped candidate generation with native refinement, and large selector speed-ups | Approximate: a winner missing from the candidate pool cannot be recovered |
| [Twindex](https://arxiv.org/abs/2611.25078) | A compressed index cache with native re-ranking, evaluated on Qwen, GLM and DeepSeek models | Approximate oversampling, not a guarantee |
| [Penumbra](https://arxiv.org/abs/2612.23910) | 4-bit shadow keys with conservative error norms and deterministic score intervals | Certifies retained attention mass, not the identity of the top-k |
| [Fathom](https://arxiv.org/abs/2609.17652) | Bit-plane key cache with query-adaptive read depth. Its authors report no speed-up when the index already sits in GPU memory | Approximate. A warning that fewer bits read is not automatically less time |
| [CertK](https://arxiv.org/abs/2612.31652) | Certified distributed top-k over a screened pool. Its authors report that low-dimensional PCA bounds ruled out none of 128K keys | Exact only within the screened pool. A warning that loose bounds can rule out nothing |
| [Guess-Verify-Refine](https://arxiv.org/abs/2604.22312) | Exact top-k selection by refining a score boundary | Speeds up selection over scores that were already computed |
| [Canopy](https://arxiv.org/abs/2612.21620) | Coarse-to-fine sketches that bound retained attention mass; the conservative mode needed most query-key pairs | Another warning about loose intervals |

Also relevant: [SparQ Attention](https://proceedings.mlr.press/v235/ribar24a.html) (ICML 2024),
[RocketKV](https://proceedings.mlr.press/v267/behnam25a.html) (ICML 2025),
[HISA](https://arxiv.org/abs/2603.28458), [Louver](https://arxiv.org/abs/2605.06763) and
[Sample-Guided Exact Top-K](https://arxiv.org/abs/2609.08450).

## Rotations and unequal bit budgets

Found by a short search on 2026-12-28, while testing whether the head's first pass could use fewer than 4 bits
(`tpc/bench/head_bits.py`, sub-commands `dims`, `rotate` and `cascade`). Abstracts and search summaries were read, not
the full papers.

| Work | What it does | Difference from the probe |
|---|---|---|
| FEXIPRO (listed under Foundations) | Exact inner-product search with a lossless SVD rotation of the item matrix, so that the leading dimensions carry most of the score, plus integer approximation and pruning from partial products | The rotation is fitted to the items. The `dims` probe did the same with the head's weights and ruled out almost nothing |
| Huang and Schultheiss, Block Quantization of Correlated Gaussian Random Variables (1963), and transform coding since | Turn the data onto its principal axes and give each axis its own number of bits | Compression with an average distortion; no search |
| Ge, He, Ke, Sun: Optimized Product Quantization (CVPR 2013) | A learned rotation before product quantization | Approximate search |
| [SAQ](https://arxiv.org/abs/2509.12086) | PCA, then segments of dimensions with a bit allocation found by dynamic programming | Approximate nearest-neighbour search |
| [KV Cache Transform Coding for Compact Storage in LLM Inference](https://arxiv.org/abs/2511.01815) | PCA on KV caches with a bit budget spread over the components, fitted on a calibration set | Compression, not an exact search |
| [TurboQuant](https://arxiv.org/abs/2504.19874) (ICLR 2026) | A random rotation that makes every coordinate alike, then one scalar quantizer for all coordinates, and a second stage for unbiased inner products | The opposite use of a rotation: it evens the energy out instead of concentrating it. Its guarantee is on the average error, not a bound per candidate |
| [RaBitQ](https://arxiv.org/abs/2405.12497) | One bit per dimension after a random rotation, with an error bound on the distance estimate | Approximate search |

**Search of 2026-12-29 for the turned kernel** (`tpc/head/turned.py`; about 45 searches and page reads by a search agent).
The question: does exact search already exist with (a) a rotation fitted to queries, (b) leading directions at 4 bits
and the rest unread but bounded per candidate, (c) a GPU kernel that is faster for it? "Re-read" means the page was
read a second time for this file; everything else is the search agent's reading.

| Work | What it does | Covers |
|---|---|---|
| [knlp](https://github.com/mcgrof/knlp/blob/main/docs/lm-head-decode.md) (re-read) | See the output-head table: PCA of the queries (hidden states), int8 or nothing, one residual term, Triton kernel | (a), (b) in a simpler form, (c), exact against FP32; for the output head, with a negative held-out result |
| Kurz, [Cert4](https://doi.org/10.5281/zenodo.25538545) (Zenodo, 2026-12-22; abstract re-read) | "a 4-bit orthogonal-residual certified screening engine" on one H100, exact Euclidean search on BIGANN-1B ("10,000/10,000 exact recall"), Lean proofs. The search reports from the paper: a rotation of the stored vectors, leading dimensions as 4-bit codes, the last ones unencoded and bounded by stored tail norms; the abstract names truncated-PCA screening as the baseline whose "survivor collapse" it removes | (b), (c), exact. Not (a) |
| Zhao, [CertEx](https://arxiv.org/abs/2610.21325) (abstract re-read) and [Zarc](https://arxiv.org/abs/2611.29252) | "an exact kNN method for GPUs" that "stores a lower-bounding projection of each vector in half precision" and "folds a rounding certificate into the same tensor-core dot product"; 7.1× to 18.0× the fastest cuVS search on an H100. The search reports: leading principal coordinates of a corpus sample plus one residual norm per row; Zarc adds inner product | (b) with FP16 instead of 4 bits, (c), exact. Not (a) |
| Vecchiato, Iša, Lenhardt, [Venice](https://arxiv.org/abs/2612.43859) (2026-12-27; method sections re-read) | Minimises the inner-product error averaged over queries, `eᵀHe` with `H = E[qqᵀ]`; rotates into the eigenvectors of `H`; reverse water-filling gives each direction 0, 1, 2, 4 or 8 bits and zero-bit directions are left unencoded; a random Hadamard rotation inside each tier; then any quantizer. `H` is estimated from the corpus; "estimating H from live query logs" is future work | The geometry of (a) and the unequal bits of (b). Approximate (recall), no bound per candidate, no GPU kernel in the part read |
| FEXIPRO (listed under Foundations) | SVD of the items, partial products on the leading dimensions plus the lengths of the remainders, integer copies | (b) in substance, exact, CPU. Not (a), not (c) |
| Ferhatosmanoglu et al., VA+-file (CIKM 2000) | KLT of the data, unequal bits per dimension, the VA-file's exact bound-then-refine search | Rotation, unequal bits and exactness, on disk, in 2000. Not (a), not (c). Abstract only |
| Ramani et al., [Panorama](https://arxiv.org/abs/2510.00566) | A learned orthogonal transform fitted to data, stored tail energies per level, Cauchy–Schwarz bounds, exact refinement | (b) without quantization, exact, CPU |
| Tepper et al., [LeanVec-OOD](https://arxiv.org/abs/2312.16335), [LeanVec-Sphering](https://arxiv.org/abs/2410.22347); Guo et al., QUIPS (AISTATS 2016) | Projections or a quantization metric fitted to a sample of queries | (a), approximately: dropped dimensions are unbounded |

The search found no work that does (a), (b) and exactness together **for embedding retrieval**. It found each pair of
them. And the measurement in this repository removes (a) as a contribution: with axes fitted to a sample of the corpus
the same kernel is as fast or faster (`turned-20261229-160612-8c934b`, `turned-20261229-160004-41563e`). Not checked: a
systematic code search, the full papers of Cert4, CertEx and Zarc beyond what the search agent read, FAISS-GPU and cuVS
documentation, and a dozen smaller works the search listed by name only.

## What follows for this repository

1. The generic certificate, the interval rule, the INT4 output head, its use on the draft and the target of
   speculative decoding, and the observation of BF16 near-ties are prior art. They are used here, not claimed.
2. Joint bounds across indexer heads overlap with DoSA. Comparing only against the per-head bound would overstate what
   `tpc/indexer/` adds. Read DoSA's method section before proposing a new certificate.
3. Several authors report that conservative bounds ruled out little or nothing on real indexer data. The synthetic
   study in this repository shows the same risk. Real captured queries and keys decide the question, not synthetic
   tensors.
4. Rotating before quantizing, giving directions unequal numbers of bits, bounding the unread directions per
   candidate, and doing so in an exact GPU search are all prior art (search of 2026-12-29 above). Fitting the rotation
   to queries is prior art for the output head (knlp) and, as theory, for retrieval (Venice); measured here, it is no
   better than fitting to the corpus. The turned kernel is an implementation of known ideas with its rounding
   accounted for, not a new method.
5. This repository makes no claim of novelty. Any such claim needs a fresh literature and code search first.
