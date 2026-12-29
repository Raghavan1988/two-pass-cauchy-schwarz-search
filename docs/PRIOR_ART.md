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
| [LightHead](https://github.com/englishnoob999/LightHead) | A screened, exact language-model head, including speculative verification paths |
| [CertINT4](https://github.com/liushiyi1994/certint4) and [vLLM RFC #76755](https://github.com/vllm-project/vllm/issues/76755) | INT4 screen with groups of 128, a conservative residual norm and an exact BF16 re-score: very close to the head in `tpc/head/` |
| [tintero, pull request #202](https://github.com/GodGMN/tintero/pull/202) | A bit-plane head with a Cauchy–Schwarz residual bound and exact re-scoring |
| [vLLM pull request #60566](https://github.com/vllm-project/vllm/pull/60566) | A screened head for GPUs proposed for vLLM |
| [vLLM pull request #64246](https://github.com/vllm-project/vllm/pull/64246) | A screened head for CPUs proposed for vLLM |

The Triton head in `tpc/head/kernel.py` was written independently in an earlier project and carried over. It makes no
claim to be the first or the fastest of these. Using a draft token as a seed in speculative verification is also
covered by this earlier work.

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

## What follows for this repository

1. The generic certificate, the interval rule, the INT4 output head and the draft-token seed are prior art. They are
   used here, not claimed.
2. Joint bounds across indexer heads overlap with DoSA. Comparing only against the per-head bound would overstate what
   `tpc/indexer/` adds. Read DoSA's method section before proposing a new certificate.
3. Several authors report that conservative bounds ruled out little or nothing on real indexer data. The synthetic
   study in this repository shows the same risk. Real captured queries and keys decide the question, not synthetic
   tensors.
4. This repository makes no claim of novelty. Any such claim needs a fresh literature and code search first.
