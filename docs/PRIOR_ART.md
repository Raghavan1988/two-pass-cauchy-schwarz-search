# Prior art

**The method in this repository is not new.** Screening with a cheap, low-precision score, bounding its error, and
re-scoring only the survivors at full precision is an established technique. It appears in database top-k processing,
inner-product search, attention acceleration, and several recent output-head implementations for language models.

This repository's aim is narrower: one small, tested code base that applies the technique to several places in
model inference, states exactly what is guaranteed, and reports its measurements, including where the technique does
not help.

How to read this page:

- The lists come from a literature review dated 2026-12-28 and two searches on 2026-12-29, described below.
- Descriptions and numbers are the authors' own claims. Nothing listed here was run or re-verified for this
  repository.
- On 2026-12-30 every link was opened and every statement compared with the linked page. Where a statement rests on
  the full paper and not on the abstract page behind the link, the row says so. Three publisher pages refused
  automated requests (FEXIPRO and the VA+-file at ACM, Huang and Schultheiss at IEEE); those entries were checked
  against the DOI record and another copy of the text: an author-hosted copy, a technical report, or the indexed
  abstract.
- Preprints change and repositories move. Check the source again before citing any of it.
- Before claiming anything here as a contribution, search again. An empty search result is not proof of novelty.

## Foundations

| Work | What it established | Limit for our purpose |
|---|---|---|
| [Fagin, Lotem, Naor: Optimal Aggregation Algorithms for Middleware](https://arxiv.org/abs/cs/0204046) (full version; a preliminary version appeared at PODS 2001) | Exact top-k from lower and upper score bounds, without computing every score (the NRA algorithm, Section 8 of the full version). The source of the interval rule in `tpc/select.py` | Database setting; no low-bit model weights |
| [Interval-Based Pruning for Top-k Processing over Compressed Lists](https://www.microsoft.com/en-us/research/publication/interval-based-pruning-for-top-k-processing-over-compressed-lists/) (Chakrabarti, Chaudhuri, Ganti; ICDE 2011) | Pruning by bounds over stretches ("intervals") of compressed lists in keyword search | Not specific to language models |
| [FEXIPRO](https://doi.org/10.1145/3035918.3064009) (SIGMOD 2017) | Exact inner-product retrieval with integer approximation and conservative bounds: a direct precedent for quantized screening followed by exact evaluation | Recommender retrieval, CPU |
| [Learning to Screen for Fast Softmax Inference on Large Vocabulary Neural Networks](https://arxiv.org/abs/1810.12406) (ICLR 2019) | Screening a large-vocabulary output layer | Approximate, not certified |
| [SpAtten](https://arxiv.org/abs/2012.09852) (HPCA 2021) | Progressive precision in attention: fetch high bits first, more when needed | A confidence rule, not exact membership |

## Output heads: the same idea, already implemented by others

| Work | Relation |
|---|---|
| [LightHead](https://github.com/englishnoob999/LightHead) | A vLLM plugin with a screened language-model head: a low-bit pass over the whole vocabulary, error bounds, survivors recomputed from the 16-bit weights, the full head when a check fails. Its README (re-read 2026-12-30) says of its correctness checks "These tests are empirical, not a universal floating-point proof", while pointing to a technical report for "the algorithm and mathematical proof", and reports end-to-end gains with EAGLE-3 speculative decoding. The README does not say whether the draft head is screened too; its `docs/BENCHMARKS.md` does: "EAGLE3 accelerates both target and draft" |
| [CertINT4](https://github.com/liushiyi1994/certint4) and [vLLM RFC #76755](https://github.com/vllm-project/vllm/issues/76755) | INT4 screen with groups of 128, a conservative residual norm and an exact BF16 re-score: very close to the head in `tpc/head/` |
| [tintero, pull request #202](https://github.com/GodGMN/tintero/pull/202) | A bit-plane head with a Cauchy–Schwarz residual bound and exact re-scoring |
| [vLLM pull request #60566](https://github.com/vllm-project/vllm/pull/60566) | A screened head for GPUs proposed for vLLM |
| [vLLM pull request #64246](https://github.com/vllm-project/vllm/pull/64246) | A screened head for CPUs proposed for vLLM |
| [vLLM pull request #59973](https://github.com/vllm-project/vllm/pull/59973) (merged 2026-10-15) | A quantized private copy of the draft model's head for speculative decoding; the target still verifies with its own BF16 head. Calls the head "the largest kernel in a draft step" and reports +18% decode speed at concurrency 1 |
| [vLLM pull request #62708](https://github.com/vllm-project/vllm/pull/62708) (merged 2026-11-16) | Load-time INT4 quantization of the head only. Reports GSM8K strict-match of 89.08% with the INT4 head against 89.76% unquantized (1,319 questions) and, on WikiText-2 with a fake-quantized head, top-1 agreement with BF16 of 94.58%, against 98.14% for a BF16 rerun |
| [knlp, certified LM-head decode](https://github.com/mcgrof/knlp/blob/main/docs/lm-head-decode.md) | A basis fitted by PCA to decode hidden states, an int8 copy of the head in that basis, a residual norm per row and a Cauchy–Schwarz ceiling, in a Triton kernel, scored against the FP32 argmax. Its correction of November 2026: "Hidden states are not low-rank enough for a rank-1280 basis to transfer"; on held-out text the basis at the published rank reads more than the dense head, and the saving returns only near full rank (51% to 56% of the dense head at full rank) |
| [FR-Spec](https://arxiv.org/abs/2502.14856) and [VocabTrim](https://arxiv.org/abs/2506.22694) | FR-Spec measures the head at 49% of the time of the drafting process (full text, Section 3.1) and restricts the draft to the most frequent tokens; VocabTrim rebuilds the drafter's head over the tokens the target samples most often. Approximate in the draft only, and harmless because the target verifies |

**Search of 2026-12-29** (about 30 web searches and 25 pages; the vLLM pull requests, knlp and LightHead's README
were then read a second time). What it changes for the claims of this repository:

- **Speculative decoding.** Screening the target's verification rows and speeding up the draft model's head are both
  public: vLLM pull request #60566 "covers spec-decode verify widths", #59973 gives the drafter a quantized copy of
  the head, and LightHead's benchmark notes say "EAGLE3 accelerates both target and draft". #59973 reports +18%
  decode speed at concurrency 1 from the draft head alone; #60566 reports +3.9% and +3.1% for its screen in a like
  setting. No page gives the split within one run. This repository's split under greedy verification
  (`e2e-20261229-135320-5a282e`) is consistent with those figures and is not a discovery.
- **Near-ties.** vLLM pull request #60566 reports "12 greedy argmax flips, all sub-ulp ties on a BF16 rounding
  midpoint" in 1.36 million greedy rows, and knlp writes "A bf16 dense head is therefore not an exact reference". The
  rate measured here and the replay gate are this repository's own measurements of a known effect.
- **Exact against approximate INT4 at equal speed.** Head-only INT4 on GSM8K exists (#62708). The search did not find
  the same comparison at equal speed with both a plain and a calibrated INT4 head on two data sets. Not finding it
  proves nothing.
- **The draft token as a seed.** An earlier version of this page said this was covered by the earlier work. The
  search could not confirm that: the heads that say where their floor comes from take it from their own first pass.
  Here it brought no gain; it is not claimed either way.
- **A low-rank basis.** knlp (a PCA basis fitted to hidden states: "Hidden states are not low-rank enough for a
  rank-1280 basis to transfer") and #60566 ("A rank-256 SVD bound rules out almost nothing (flat spectrum)"; the page
  does not say what the SVD was taken of) report negative results of the same kind as
  `turned-20261229-152145-5f3dcd`.
- Not checked: Google Scholar, Semantic Scholar, OpenReview. One reference cited by CertINT4 (Samuel Mausberg, "The
  Work a Verifier Needs", October 2026, cited without a link) could not be located.

The Triton head in `tpc/head/kernel.py` was written independently, before this repository existed, and carried over.
It makes no claim to be the first or the fastest of these.

## Sparse-attention indexers

These are the closest works for `tpc/indexer/`.

| Work | What its authors report | How it differs from an exact two-pass indexer |
|---|---|---|
| [DoSA](https://arxiv.org/abs/2610.13990) | Certified pruning for attention indexers: seed keys set a safe threshold, joint residual bounds across indexer heads, activation-aware handling of negative heads, exact scores for survivors | The closest overlap. The joint bounds in `tpc/indexer/certificates.py` are the same family of idea. DoSA mainly avoids evaluating all heads; this repository looks at key precision |
| [LIGER](https://arxiv.org/abs/2612.17562) | Low-bit grouped candidate generation with native refinement, and large selector speed-ups | Approximate: a winner missing from the candidate pool cannot be recovered |
| [Twindex](https://arxiv.org/abs/2611.25078) | A compressed index cache with native re-ranking, evaluated on Qwen, GLM and DeepSeek models | Approximate oversampling, not a guarantee |
| [Penumbra](https://arxiv.org/abs/2612.23910) | 4-bit shadow keys with stored error norms (rounded up) and a deterministic score interval per key | Certifies retained attention mass, not the identity of the top-k |
| [Fathom](https://arxiv.org/abs/2609.17652) | Bit-plane key cache with query-adaptive read depth. Its author reports no speed-up when the index already sits in GPU memory | Approximate. A warning that fewer bits read is not automatically less time |
| [CertK](https://arxiv.org/abs/2612.31652) | Certified distributed top-k over a screened pool. Its author reports (Section 2.3) that PCA bounds from 8, 16 or 32 of 128 dimensions ruled out none of 128K keys in six DeepSeek-V3.2 layers, and 7.7% on average at 64 dimensions | Exact only within the screened pool. A warning that loose bounds can rule out nothing |
| [Guess-Verify-Refine](https://arxiv.org/abs/2604.22312) | Exact top-k selection by refining a score boundary | Speeds up selection over scores that were already computed |
| [Canopy](https://arxiv.org/abs/2612.21620) | Coarse-to-fine sketches that bound retained attention mass; its certified mode needed 94% of query–key pairs | Another warning about loose intervals |

Also relevant: [SparQ Attention](https://proceedings.mlr.press/v235/ribar24a.html) (ICML 2024),
[RocketKV](https://proceedings.mlr.press/v267/behnam25a.html) (ICML 2025),
[HISA](https://arxiv.org/abs/2603.28458), [Louver](https://arxiv.org/abs/2605.06763) and
[Sample-Guided Exact Top-K](https://arxiv.org/abs/2609.08450).

## Rotations and unequal bit budgets

Found by a short search on 2026-12-28, while testing whether the head's first pass could use fewer than 4 bits
(`tpc/bench/head_bits.py`, sub-commands `dims`, `rotate` and `cascade`).

| Work | What it does | Difference from the probe |
|---|---|---|
| FEXIPRO (listed under Foundations) | Exact inner-product search with a lossless SVD transformation of the item matrix, so that the leading dimensions carry most of the score, plus integer approximation and pruning from partial products | The transformation is fitted to the items. The `dims` probe did the same with the head's weights and ruled out almost nothing |
| Huang and Schultheiss, [Block Quantization of Correlated Gaussian Random Variables](https://doi.org/10.1109/TCOM.1963.1088759) (1963), and transform coding since | Turn the data onto its principal axes and give each axis its own number of bits | Compression with an average distortion; no search |
| Ge, He, Ke, Sun: [Optimized Product Quantization](https://openaccess.thecvf.com/content_cvpr_2013/html/Ge_Optimized_Product_Quantization_2013_CVPR_paper.html) (CVPR 2013) | A learned rotation before product quantization | Approximate search |
| [SAQ](https://arxiv.org/abs/2509.12086) | PCA, then segments of dimensions with a bit allocation found by dynamic programming | Approximate nearest-neighbour search |
| [KV Cache Transform Coding for Compact Storage in LLM Inference](https://arxiv.org/abs/2511.01815) | PCA on KV caches, a number of bits per component chosen by dynamic programming, then entropy coding; the PCA basis is fitted once on a calibration set | Compression, not an exact search |
| [TurboQuant](https://arxiv.org/abs/2504.19874) ([ICLR 2026](https://iclr.cc/virtual/2026/poster/10006985)) | A random rotation that gives every coordinate the same distribution, then an optimal scalar quantizer per coordinate, and a second stage for unbiased inner products | The opposite use of a rotation: it evens the energy out instead of concentrating it. Its guarantee is on the average error, not a bound per candidate |
| [RaBitQ](https://arxiv.org/abs/2405.12497) | One bit per dimension after a random rotation, with an error bound on the distance estimate | Approximate search |

**Search of 2026-12-29 for the turned kernel** (`tpc/head/turned.py`; about 45 searches and page reads). The question:
does exact search already exist with (a) a rotation fitted to queries, (b) leading directions at 4 bits and the rest
unread but bounded per candidate, (c) a GPU kernel that is faster for it? "Re-read" means the page was read a second
time for this file. Where a row says "from the paper", the statement is in the full text and not on the linked page.

| Work | What it does | Covers |
|---|---|---|
| [knlp](https://github.com/mcgrof/knlp/blob/main/docs/lm-head-decode.md) (re-read) | See the output-head table: PCA of the queries (hidden states), int8 or nothing, one residual term, Triton kernel | (a), (b) in a simpler form, (c), exact against FP32; for the output head, with a negative held-out result at reduced rank |
| Kurz, [Cert4](https://doi.org/10.5281/zenodo.25538545) (Zenodo, 2026-12-22; abstract re-read) | "a 4-bit orthogonal-residual certified screening engine" on one H100, exact Euclidean search on BIGANN-1B ("10,000/10,000 exact recall"), Lean proofs. From the paper (Section 5.1): a PCA rotation of the stored vectors, the leading 64 + 48 dimensions as 4-bit codes, the last 16 unencoded and bounded by a stored tail norm. For LLM decoding the abstract reports that encoding all 128 dimensions "eliminates a 47x-97x survivor collapse of truncated-PCA screening"; in the paper that truncated-PCA design is the author's own first prototype | (b), exact, on a GPU. Not (a). The abstract gives throughput for the vector search, not a comparison with another search |
| Zhao, [CertEx](https://arxiv.org/abs/2610.21325) (abstract re-read) and [Zarc](https://arxiv.org/abs/2611.29252) | CertEx is "an exact kNN method for GPUs" that "stores a lower-bounding projection of each vector in half precision" and "folds a rounding certificate into the same tensor-core dot product"; 7.1× to 18.0× the throughput of the fastest cuVS search on one H100. From the paper: leading principal coordinates of a corpus sample plus one norm for the rest of each row. Zarc keeps only these short rows on the GPU, fetches full vectors from host memory, and adds cosine, inner-product and filtered queries | (b) with FP16 instead of 4 bits, (c), exact. Not (a) |
| Vecchiato, Iša, Lenhardt, [Venice](https://arxiv.org/abs/2612.43859) (2026-12-27; method sections re-read) | From the paper: minimises the inner-product error averaged over queries, `eᵀHe` with `H = E[qqᵀ]`; rotates into the eigenvectors of `H`; reverse water-filling gives each direction 0, 1, 2, 4 or 8 bits and zero-bit directions are left unencoded; a random Hadamard rotation inside each tier; then any quantizer. `H` is estimated from the corpus; the conclusion lists "estimating H from live query logs" among the directions the work opens | The geometry of (a) and the unequal bits of (b). Approximate (recall), no bound per candidate, no GPU kernel |
| FEXIPRO (listed under Foundations) | SVD of the items, partial products on the leading dimensions plus the lengths of the remainders, integer copies | (b) in substance, exact, CPU. Not (a), not (c) |
| Ferhatosmanoglu et al., [VA+-file](https://doi.org/10.1145/354756.354820) (CIKM 2000) | KLT of the data, a non-uniform bit allocation over the KLT dimensions, the VA-file's exact bound-then-refine search | Rotation, unequal bits and exactness, on disk, in 2000. Not (a), not (c). Read in the tech-report version ([UCSB TR 2000-10](https://www.cs.ucsb.edu/research/tech-reports/2000-10)); the abstract names neither the KLT nor the bit allocation |
| Ramani et al., [Panorama](https://arxiv.org/abs/2510.00566) | PCA of the data (versions 1 to 3 of the preprint: a learned orthogonal transform), stored tail energies per level, Cauchy–Schwarz lower bounds, exact refinement in its strict mode | (b) in substance, exact in strict mode, CPU. Version 4 adds a relaxed mode and a variance-shaping step for product-quantized indexes |
| Tepper et al., [LeanVec-OOD](https://arxiv.org/abs/2312.16335) and LeanVec-Sphering (in the [GleanVec paper](https://arxiv.org/abs/2410.22347)); Guo et al., [QUIP](https://proceedings.mlr.press/v51/guo16a.html) (AISTATS 2016) | Projections or a quantization metric fitted to a sample of queries | (a), approximately: dropped dimensions are unbounded |

The search found no work that does (a), (b) and exactness together for embedding retrieval. It found each pair of
them. And the measurement in this repository removes (a) as a contribution: with axes fitted to a sample of the corpus
the same kernel is as fast or faster (`turned-20261229-160612-8c934b`, `turned-20261229-160004-41563e`). Not checked: a
systematic code search, the full papers of Cert4, CertEx and Zarc beyond the sections quoted above, FAISS-GPU and cuVS
documentation, and a dozen smaller works that the search turned up by name only.

## What follows for this repository

1. The generic certificate, the interval rule, the INT4 output head, its use on the draft and the target of
   speculative decoding, and the observation of BF16 near-ties are prior art. They are used here, not claimed.
2. Joint bounds across indexer heads overlap with DoSA. Comparing only against the per-head bound would overstate what
   `tpc/indexer/` adds. Read DoSA's method section before proposing a new certificate.
3. Several works report that conservative bounds ruled out little or nothing on captured model tensors: CertK for PCA
   bounds on the keys of six DeepSeek-V3.2 layers, Canopy and Penumbra for bounds on attention mass, Cert4 for
   truncated-PCA screening of attention keys. The synthetic study in this repository shows the same risk. Captured
   queries and keys decide the question, not synthetic tensors.
4. Rotating before quantizing, giving directions unequal numbers of bits, bounding the unread directions per
   candidate, and doing so in an exact GPU search are all prior art (search of 2026-12-29 above). Fitting the rotation
   to queries is prior art for the output head (knlp) and, as theory, for retrieval (Venice); approximate retrieval
   already fits projections and codebooks to a sample of queries (LeanVec-OOD, LeanVec-Sphering, QUIP). Measured
   here, it is no better than fitting to the corpus. The turned kernel is an implementation of known ideas with its
   rounding accounted for, not a new method.
5. This repository makes no claim of novelty. Any such claim needs a fresh literature and code search first.
