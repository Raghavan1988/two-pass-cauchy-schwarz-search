# Method

How the two-pass search works, why its answer is exact, and what "exact" is allowed to mean here.
Code references are to `tpc/`. Nothing in this document is claimed as new: see [PRIOR_ART.md](PRIOR_ART.md).

## 1. The problem

Many steps in model inference compute a score for every one of N candidates and then keep only the best k:

| Where | Candidates | Kept | Score |
|---|---|---|---|
| Output head, greedy decoding | Vocabulary rows | 1 | `x · w_i` |
| Speculative decoding, greedy verification | Vocabulary rows, for several positions at once | 1 per position | `x · w_i` |
| Sparse-attention indexer | Past index keys | 512 to 2,048 | `gain_i · Σ_h w_h · relu(q_h · k_i)` |
| Embedding search | Stored vectors | k | `q · c_i` |

Only the ids of the winners are used afterwards. The scores of the losers are computed and thrown away.
The two-pass search avoids most of that work without changing which ids win.

## 2. Two passes

**Preparation, once.** Store a low-bit copy `ŵ_i` of every candidate (4 to 8 bits per value, one scale per group of
values) and, per candidate and group `g`, the norm of what the copy lost: `r_ig = ‖w_ig − ŵ_ig‖`, rounded up.

**Pass 1, every query.** Compute the cheap score `a_i = x · ŵ_i` for every candidate. By the Cauchy–Schwarz
inequality, applied group by group,

```
|x · w_i − a_i|  =  |Σ_g x_g · (w_ig − ŵ_ig)|  ≤  Σ_g ‖x_g‖ · r_ig  =:  ρ_i
```

so the true score lies in the interval `[a_i − ρ_i, a_i + ρ_i]`. Computing `ρ_i` costs one small extra dot product per
candidate: the group norms of the query against the stored error norms.

**Pass 2, only where needed.** Compute the native score for the candidates the intervals cannot decide, and rank them.

## 3. Two ways to decide

`tpc/select.py` has both. `lo_i` and `hi_i` are the ends of candidate i's interval.

### Seeded

1. Take the k candidates with the highest cheap scores (the seeds) and score them natively.
2. Let `F` be the k-th largest of those native scores.
3. Rule out every candidate with `hi_i < F`. Score the rest natively and rank them.

*Why it is exact.* A ruled-out candidate j has native score `s_j ≤ hi_j < F`. At least k seeds have native scores of at
least `F`, so at least k candidates score strictly higher than j. Candidate j cannot be in the top k under any tie rule.
Every other candidate is ranked by its native score, as in a full scan.

Extra seeds (for example a draft token in speculative decoding) can only raise `F`. A wrong seed lowers the amount of
pruning, never the correctness.

### Interval

Let `τ_L` be the k-th largest lower end and `τ_U` the (k+1)-th largest upper end.

| Condition | Verdict | Native score needed |
|---|---|---|
| `hi_i < τ_L` | Out | No |
| `lo_i > τ_U` | In | No |
| Otherwise | Undecided | Yes, then classify again |

*Why it is exact.* If `hi_j < τ_L`, the k candidates whose lower ends are at least `τ_L` all score strictly above j, so
j is out. If `lo_j > τ_U`, at most k candidates have an upper end above `τ_U`, and j is one of them, so at most k − 1
other candidates can reach or tie j's score: j is in. This rule goes back to threshold algorithms for top-k
queries in databases (Fagin, Lotem and Naor, 2001).

The interval rule can accept winners without ever computing their native score, which the seeded rule cannot.
The seeded rule usually gets a higher floor from few native scores. Which one needs less work depends on the data;
`tpc/bench/indexer.py` and `tpc/bench/retrieval.py` report both.

### Ties

Both rules use strict comparisons. A bound never settles a tie: tied candidates are scored natively and the lower id
wins, the same rule the full scan uses (`tpc/arith.py: rank`).

### Masks and bounds that are not finite

A row may be allowed only some of the candidates (a mask). Two rules keep that sound:

- **Masked candidates are excluded by id**, at every step: they cannot be seeds, survivors, accepted or rejected
  candidates. They are not marked with a score of −∞, because a valid candidate whose score or bound is also −∞
  would tie them, and a strict comparison never breaks a tie.
- **A bound that is not a finite number certifies nothing.** The check is made after the last conversion: an
  interval that is finite in FP64 can become infinite when it is rounded to FP32. A row with any such end on a valid
  candidate takes the full native scan of its valid candidates and is counted as a fallback.

Both rules come from one failing case (query 10¹⁰, head weight −10³⁰, key 0 masked): an earlier version returned the
masked key and reported −1 rejected candidates. The case is now a test.

## 4. What "exact" means here

"Exact" always means: **the same ids as one pinned native scorer with one pinned tie rule.** It is worth keeping five
different claims apart.

| Claim | Meaning | Made here? |
|---|---|---|
| Exact selected set | Same ids as the pinned native scorer and tie rule | Yes, tested |
| Exact ranking of the selected ids | The ids come back best first, by native score and tie rule | Optional (`ordered=True`). No score tensor is returned |
| Bitwise model equivalence | Every later number in the model is identical | No. That also needs the same order, accumulation and sampling downstream |
| Quality preserved | Task scores or recall stay close | Not the claim. This method does not approximate |
| Recovers lost precision | Better than the model's own FP8 or BF16 values | No. The native values are the reference, whatever precision they have |

Two scorers of the same formula that add in a different order can round a near-tie differently. So the native
scorer has to be pinned, down to its arithmetic.

**What the last row of the table costs in retrieval.** For BF16 inputs the pinned scorer rounds the score to BF16, as
a language-model head does. A BF16 value has 8 significant bits, so two passages whose scores differ by less than
one BF16 step (0.4% to 0.8% of the score) can round to the same value, and then the lower id wins. That is the
model's own arithmetic for an output head. For embeddings it is a choice of this repository, and a search in FP32
chooses differently.

- On 1,048,576 captured passages the pinned scorer's passage had a true score below the best one on 28 of 1,024
  queries, by 0.17% on average and 0.36% at most (`faiss-20261229-162405-4a6156`). The true score is an FP64 scan of
  the stored embeddings, and that file stores them in BF16, so the 28 count the rounding of the score only.
- On 75,200 passages stored in FP32 it was 95 of 2,048 queries. An exact scan of their BF16 copies was below the
  best on 7 (`faiss-20261229-162705-860d7f`).

The certificate is not at fault: every kernel returned the pinned scorer's id on every query. The reference is
coarser than the one a reader of a retrieval result expects. A scorer that compares the FP32 tree sums without the
final rounding would be the finer reference; it is a different native scorer and needs its own bound terms and tests
before any kernel uses it.

| Path | Native scorer |
|---|---|
| `tpc/linear.py`, `tpc/indexer/` | Products are exact in a wider type (FP32 for BF16 and FP16 inputs, FP64 for FP32 inputs), summed in a fixed pairwise tree, rounded once. A score has the same bits in a full scan, in a re-score of five candidates, on CPU and on GPU (`tpc/arith.py`, tested in `tests/test_gpu.py`). |
| `tpc/head/kernel.py` | The kernel's own full scan, `head(x, prune=False)`: the same arithmetic as its second pass, applied to every block. |

The Triton head and PyTorch's `F.linear(...).argmax()` are two scorers of the same formula. Agreement between them
is counted, not guaranteed, and it is not complete (next section). The indexer's native scorer here is an FP64
reference, not the arithmetic of any serving backend: matching a backend bit for bit means pinning that backend's
data type, order and tie rule first.

### Four questions, four comparisons

A result is only as good as the comparison behind it, and the comparisons answer different questions. Every ranking
below takes the higher score first and the lower id on a tie.

| Question | The comparison that decides it | Where it is run |
|---|---|---|
| Did pruning change the kernel's result? | Same state, same weights, same batch: the pruned call against `head(x, prune=False)`, which re-scores every block with the same arithmetic | `head_check`, the adversarial suite (every row), and every row of a verify run in vLLM |
| Did a PyTorch search change its result? | The full fixed-tree scan of `tpc/arith.py` or `tpc/indexer/reference.py` | The tests and every work study |
| Does the head agree with stock vLLM? | The same state through vLLM's own head. A count, with its replay | Check A and Check B below |
| Did the user get the same text or quality? | Generated texts and task scores, against repeated stock runs | The serving reports: identical texts, and answers scored |

The first two rows are what "exact" means in this repository. The kernel's reference and the PyTorch reference are
two scorers of the same formula and can themselves disagree at a rounding midpoint: on 2,048 rows built to sit on
one, they chose different ids on 159, while pruned and unpruned kernel agreed on all of them (an outside review of
2026-12-30 measured this; the construction is `at_midpoint` in `tpc/bench/head_adversarial.py`). So "the kernel
equals its own full scan" is the kernel's guarantee, and "the kernel equals the tree scorer" is a count.

### The serving gate

Inside vLLM a verify run computes two more heads next to the two-pass head on every step: vLLM's own, and the
two-pass kernel with pruning switched off. Three checks follow, and they are not of the same kind.

| | What it is | What it decides |
|---|---|---|
| **Check A** | The number of compared tokens that differ from vLLM's own head | Nothing. It is printed and recorded for every verify arm |
| **Check B** | Every differing token is scored again on the CPU with `tpc/arith.py`: exact products, the fixed tree sum, one rounding to BF16, lower id on a tie. The cases in which the head did not return that scorer's token are counted | Nothing, since 2026-12-31. Until then it was the gate, and records of that time keep its verdict |
| **Check C** | On every row of every step, the pruned token against the unpruned kernel's (`prune=False`), for the target's head and for a draft model's head | `GATE PASS` or `GATE FAIL`, and the exit code. One differing row is `GATE FAIL` |

**Why Check A cannot be the gate.** vLLM's head is a BF16 matmul that adds the same products in another order. A
sum that lands next to a midpoint between two BF16 values can round up in one order and down in the other. Scores
near 32 are 0.25 apart in BF16, so two candidates that are 0.14 apart before rounding can change places or tie.
Measured: 4 of 292,727 tokens differed (`e2e-two-pass-verify-20261228-230439-9a0033`), each with one score within
0.00004 of a rounding midpoint, and in all 4 the two-pass head returned the pinned scorer's token
(`e2egate-20261229-073759-9708ba`). In FP64 the two-pass token had the higher score in 3 of them and vLLM's in 1:
neither head is "the right one", they are two roundings of the same formula. Demanding zero differences would
demand vLLM's summation order, which the method never promised and a different BLAS build would break again.

**What Check B does and does not show.**

- It checks the claim of this section at exactly the places where the two heads disagree: the selected id is the
  pinned scorer's. A candidate that was ruled out wrongly would show up here as a FAIL.
- It is silent about tokens on which the two heads agree: a pruning error whose wrong token happens to equal
  vLLM's would pass it. Check C closes that: it compares every row with the kernel's own full scan, in the server,
  on the states the server saw. Check B also uses another reference than the kernel's (the tree scorer), so at a
  rounding midpoint it can fail a correct pruning decision. It stayed the gate until that happened.
- **It has failed once on served text.** In the verify run of `e2e-20261231-004912-7cd35f`, 3 of 292,602 tokens
  differed from vLLM's head, and in one of them the two-pass head did not return the tree scorer's token
  (`e2egate-20261231-011439-46b961`, GATE FAIL). The true score, 39.12500378, lies just above the midpoint of 39.0
  and 39.25. The tree's FP32 sum is 39.125 exactly and rounds to even, 39.0, a tie that the lower id wins; the
  kernel's FP32 sum in its own order stays above the midpoint and rounds to 39.25. Check C passed on every row of
  that run, so pruning was not involved. The series stopped there, as the rule above says. Check B sees only rows on
  which the head and vLLM differ, so it does not measure how often the kernel's full scan and the tree scorer
  disagree.
- **The decision of 2026-12-31: Check C is the gate.** The kernel's pinned scorer is its own full scan, as the
  table of section 4 says, and that is now what the serving gate demands, on every row. The tree replay is kept and
  reported as a count next to Check A. This changes which scorer the served head is exact against in the gate's
  words; it changes no bound and no kernel. Under the new rule the same verify run passes
  (`e2egate-20261231-064731-4cb7bf`: 0 of 292,602 rows changed by pruning; the tree's token in 2 of 3 replayed
  cases). Its failed gate stays in the record. What the new rule does not check is the tree: a served token can be
  the kernel's and not the tree's: 1 of 292,602 rows in that run, as far as the replay sees.
- **Coverage is part of the verdict.** The gate is `NOT RUN`, never a pass, if no row was compared, if the compared
  rows are not all the rows the head produced, if the full-kernel rows are not the compared rows, or if the plugin's
  counters are missing.
- **The weights are fingerprinted.** The plugin records sums over the bit patterns of the served head, and the
  replay refuses weights with another fingerprint. A model name is not enough: a re-upload under the same name
  would replay against other numbers. From 2026-12-31 the record also carries the model's revision.
- **The replay is a count now, and says when it is partial.** The plugin saves at most 64 differing cases per
  server; with more differing tokens than saved cases the count covers a part and says so. Without the served
  model's head weights, or with weights of another fingerprint, the replay is not made and the output says that.
  For records made before Check C existed, more differing tokens than saved cases is still `GATE FAIL` and missing
  weights `GATE NOT RUN`.
- It applies only to arms that promise the pinned scorer's token (two-pass). Marlin INT4 is approximate and the
  plain BF16 control is vLLM's own arithmetic: for both, the count of Check A is the result.
- **The gate comes before the timing.** The verify runs are made first and their gate runs on the CPU while no
  server is up. If it does not pass, no timed run is started. A timed run never computes a second head and never
  saves a case.
- **Reports name the gate.** `tpc.e2e.run report` and `tpc.bench.energy report` print whether a series has a
  passing gate of its own. After a failed gate they print no comparison for the gated arms. A series without a
  verify run is marked as measurements without a gate; several recorded series are of that kind, and their head was
  checked in another series.

## 5. Numeric care

A bound that holds in real arithmetic can fail by one rounding step in floating point. The intervals in `tpc/bounds.py`
are built so that they hold for the numbers the machine actually computed.

| Term | Covers |
|---|---|
| `Σ_g ‖x_g‖ · r_ig` | What the low-bit copy lost. Norms are computed in FP64 and rounded up. |
| `(⌈log2 K⌉ + 1) · u · ‖x‖ · ‖w_i‖` | Rounding inside the native tree sum (`u` is the unit round-off of the accumulator). |
| `1.01 · K · 2⁻²⁴ · ‖x‖ · ‖ŵ_i‖` | Rounding inside the first pass: an FP32 dot product of K terms in any order. |
| `K · 2⁻¹⁴⁸` | Products that underflow. |
| Widen by `1 + 2⁻³⁰`, then move both ends outwards one FP64 step | Rounding in forming the bound itself. |

Further rules:

- **Rounding to the output type is monotone**, so an interval that encloses the score before rounding still encloses
  it after both are rounded.
- **TF32 is refused** for the first pass in the PyTorch path. It drops mantissa bits that the terms above do not cover.
- **Rows that cannot be certified fall back** to a full native scan: non-finite queries, or values near overflow.
  Fallbacks are counted and reported, never hidden.
- **Weights that cannot be certified are refused when the index is built**: NaN, infinity, or values too large for
  an FP16 scale.

### Where the bounds hold

The terms above are statements about IEEE FP32 and FP64 values that neither overflow nor underflow, computed by the
operations the code names. Two inputs once left that range without being noticed, and each returned a wrong winner
(an outside review of 2026-12-30 found both; `tests/test_numeric_domain.py` keeps them).

| Case | What went wrong | What holds now |
|---|---|---|
| A search inside `torch.autocast` | The first pass is a matrix product of FP32 tensors. Autocast runs it in BF16, where the result is off by up to 2⁻⁹ of itself; the bound allows for 2⁻²⁴. All four PyTorch searches dropped the winner, with either selection rule | Every function that builds a low-bit copy, a bound or a native score switches autocast off for its own arithmetic (`tpc.arith.ieee`). The rotated kernel's query transform does the same |
| Head weights near 2⁻⁷⁶ with a query near 2⁶⁰ | `pack()` computed row norms in FP32, where such squares are zero. The stored norm was zero, the last bound term vanished, and the kernel pruned every block and returned id 0 | Norms are computed in FP64 and each stored code is checked against the FP64 value. A head whose largest row norm is below 2⁻⁴⁰ is refused. A row with ‖x‖² outside 2⁻⁴⁰ to 2¹⁰⁰ is scored by the full rescore and counted (`full_scans`). The block of the first pass's winner is always rescored, so the result is never a made-up id |

Neither fix loosens a bound: the first removes an arithmetic the bound never covered, the second makes a stored
norm larger and sends more rows to the full scan. Neither case was found in a recorded run: the captured states
and the serving runs had ordinary magnitudes and no autocast region.

What is proved and what is measured are different things:

- **Proved, given IEEE arithmetic:** the PyTorch reference. Its products are exact in the wider type, its sums are
  in a fixed order, and every rounding has a term.
- **Argued, then tested on one GPU and compiler:** the Triton kernel. Its first pass and its bound run on tensor
  cores, whose accumulation order, rounding and treatment of subnormal values NVIDIA does not specify. `ROUND` and
  `BOUND_UP` are derived for any order and for truncation or rounding, and the supported range keeps every operand
  a normal number; that the hardware stays inside those assumptions is checked by the gate and the adversarial
  suite on an RTX 4090 Laptop GPU, an L4 and an L40S, not proved for other hardware.
- **Not handled as a full scan in the kernel:** rows with NaN or infinite values get a valid id and do not disturb
  other rows; the PyTorch reference sends such rows to a counted full native scan.

An index keeps the caller's native weights next to a low-bit copy made once. Editing the weights in place afterwards
makes the copy stale: the PyTorch indexes refuse to search then (`tpc.arith.unchanged`), and the vLLM plugin switches
the head off when vLLM replaces the weights. The Triton head itself does not watch its weights.

The Triton head has its own, separately derived allowances (`ROUND`, `SLACK`, `BOUND_UP` in `tpc/head/kernel.py`). They
must not be loosened to improve pruning. `tpc/bench/head_adversarial.py` attacks them: quantization-error vectors as
queries, near-ties, scaled inputs from 2⁻¹⁰⁰ to 2¹⁰⁰, weights and queries scaled together from 2⁻¹²⁰ to 2⁹⁹,
non-finite rows, and seven deliberately broken variants of the bound that the suite must catch. Every row is also
run unpruned, and a broken variant that survives fails the suite.

## 6. Indexer scores

For an indexer, `score = gain · Σ_h w_h · relu(x_h)` with `x_h = q_h · k`. All heads read the same key, so they share one
error vector `e = k − k̂`. With the first-pass dots `a_h` and per-head radii `ρ_h`, three bounds follow
(`tpc/indexer/certificates.py`). All are safe. They differ in width and cost.

| Bound | Idea | Works for |
|---|---|---|
| `independent` | Each head at its own worst case: `relu(a_h + ρ_h)` and `relu(a_h − ρ_h)`. Negative weights use the two ends the other way round. | Any number of heads, any signs |
| `joint_subsets` | For non-negative weights, `Σ_h w_h relu(x_h) = max over subsets S of Σ_{h∈S} w_h x_h`. The error of a subset is `(Σ_{h∈S} w_h q_h) · e`, bounded by the norm of the summed query. Upper end `max_S (a_S + ρ_S)`, lower end `max_S (a_S − ρ_S)`. | Up to 8 heads, non-negative weights |
| `joint_active` | A head with `a_h ≥ ρ_h` is surely active, so its relu is the identity. All such heads are bounded together through the norm of their summed query, where opposite signs cancel. A head with `a_h ≤ −ρ_h` is surely off. The rest are bounded one by one. | Many heads, signed weights |

Because `‖Σ w_h q_h‖ ≤ Σ ‖w_h q_h‖`, the joint bounds are never wider than the independent one. A test checks this.

Each radius `ρ_h` has a rounding part `ε_h = 1.01 · d · 2⁻²⁴ · ‖q_h‖ · ‖k̂‖ + d · 2⁻¹⁴⁸` for the FP32 first-pass dot (any
order of summation, and products that underflow). The joint bounds add `Σ w_h ε_h` over the heads they combine. Until
2026-12-29 the underflow allowance `d · 2⁻¹⁴⁸` was added to `ρ_h` only and was missing from the joint bounds; it is now
part of `ε_h`. The gap could only matter for products near 10⁻⁴⁵, and no failing case was found, but it was not covered.

The native scorer rounds too. Its products `q_h · k` are exact in FP64, so to first order it loses one unit of FP64
round-off per level of the tree over the d dimensions, one in each product with `w_h`, and one per level of the tree
over the H heads: `⌈log2 d⌉ + ⌈log2 H⌉ + 1` units. `native_error` in `tpc/indexer/reference.py` allows 5 more for the
higher-order terms, and `finish` adds the result to both ends of every interval.

Two facts about the published indexers shaped this, both read from source on 2026-12-28:

- **DeepSeek's head weights can be negative.** They come from a plain linear layer. A bound that assumes non-negative
  weights is unsound there, which is why `joint_active` exists.
- **Qwen's indexer sums `relu(q_h · k)` over heads without weights**, accumulated in FP32, and its keys are BF16 by
  default with FP8 as an option (the Triton kernel in vLLM 0.35.0, `models/qwen4_exp/nvidia/ops/qsa_indexer.py`).
  The preset in `tpc/indexer/reference.py` has that form. Its 4 heads of 128 dimensions and its top 512 were
  confirmed on the tensors captured from Qwen4-35B-A3B. The native scorer here still sums in its own fixed order,
  not in that kernel's order.

## 7. Why it sometimes prunes little

Cauchy–Schwarz is a worst-case bound: it assumes the error vector points exactly along the query. For random
directions in d dimensions the real error is about `√d` times smaller than the bound, roughly 11 times for d = 128.
Pruning works when the gap between the k-th and (k+1)-th score is large compared with the bound's width.

| Situation | Gap against width | What to expect |
|---|---|---|
| Output head, greedy | The winning token is usually far ahead | Almost everything ruled out |
| Embedding search with clear neighbours | Large for small k | Almost everything ruled out |
| Indexer, top-512 of tens of thousands | The boundary sits in the dense middle of the scores | Depends heavily on bits and data |
| Random data, no structure | No gap | Little is ruled out; can be slower than a plain scan |

## 8. When two passes pay

A rough model of memory traffic per query:

```
bytes read  =  first-pass bytes per candidate  +  (share needing a native score) × native bytes per candidate
```

A BF16 output head stores 2 bytes per value and an INT4 copy half a byte, so the first pass reads about a quarter.
That is where the head's speed-up comes from. If the native values are already FP8 (1 byte per value), an INT4 first
pass can save at most half, and an INT8 first pass saves nothing. Fewer bytes read is also not the same as less
time: a kernel has to turn it into latency, which is why [RESULTS.md](RESULTS.md) separates measured kernel time
from modelled traffic.

## 9. Turned axes with unequal bits

`tpc/rotated.py` runs the first pass in other axes than the ones the data is stored in, and gives each group of
turned dimensions its own number of bits (0, or 2 to 8). The native scorer and the second pass do not change:
survivors are scored with the original `x` and `w` by `tpc/arith.py`. So "exact" keeps its meaning from section 4.

A word on names. The README and [RESULTS.md](RESULTS.md) call this a rotated first pass, because the matrix that
is used in practice is a rotation fitted to data. The code and the records say `turned`, because the bound below
holds for any matrix and never uses that it is a rotation.

**Why turn.** The bound of section 2 is a sum over groups of `‖x_g‖ · r_g`. In the stored axes a query is spread
over all groups alike, so every group needs the same precision. In axes fitted to queries (the eigenvectors of their
uncentred second moment, strongest first) a few groups carry most of each query's length. Those groups get more
bits; the others get few or none. A group with 0 bits is not stored, and its whole length is its error.

**The identity.** Let `V` be any K × K matrix and `u` any vector. In real arithmetic

```
x · w  =  (Vᵀx) · u  +  x · (w − V u)
```

Nothing is assumed about `V`: it need not be a rotation, orthogonal or invertible. `u` is defined as the FP64 numbers
that were computed and stored when the index was built (the computed `w V`), so no claim is made about how accurately
they were computed either. Whatever `V u` misses of `w` is measured and paid for in the last term. A poor `V`, a poor
`u` or a poor bit plan makes the interval wider. None of them can make it wrong.

**The bound.** With `z = Vᵀx`, `û` the low-bit copy of `u`, `z̃` the FP32 numbers the first pass really uses for `z`,
and `a` the computed first-pass score `z̃ · û`:

| Term | Covers |
|---|---|
| `Σ_g ‖z̃_g‖ · ‖u_g − û_g‖` | What the low-bit copy lost: Cauchy–Schwarz per group of turned dimensions. For a group with 0 bits the second factor is `‖u_g‖`. |
| `‖z − z̃‖ · ‖u‖` | Turning the query in floating point. `‖z − z̃‖` is bounded per query from `1.01 · K · 2⁻⁵³ · (|x|ᵀ|V|)_j` for the FP64 product, plus `2⁻²⁴ · |z̃_j|` and `2⁻¹⁴⁹` for rounding it to FP32. |
| `‖x‖ · ‖w − V u‖` | `V u` is not exactly `w`. The residual is computed in FP64 per row, and `1.01 · (K + 1) · 2⁻⁵³ · (|w| + |u|ᵀ|V|ᵀ)` is added to each entry for the rounding of that computation. |
| `(⌈log2 K⌉ + 1) · u_acc · ‖x‖ · ‖w‖` | Rounding inside the native tree sum, as in section 5. |
| `1.01 · K · 2⁻²⁴ · ‖z̃‖ · ‖û‖` | Rounding inside the first pass: an FP32 dot product in any order. |
| `K · 2⁻¹⁴⁸`, widening by `1 + 2⁻³⁰`, one FP64 step outwards | As in section 5. |

All norms are rounded up. `K` is limited to 4,096, which the `1.01` factors assume.

**What it costs.** One K × K matrix read per batch (8 K² bytes in FP64 here), K² multiply-adds per query to turn it,
and per row three FP32 slack values next to the codes. The fit needs queries: the axes and the bit plan must come
from other queries than the ones a study searches.

**Tests** (`tests/test_rotated.py`): the interval encloses the native score for fitted axes, block-wise axes, a
random non-orthogonal matrix, an ill-conditioned one, a matrix stored in single precision and the zero matrix, for
FP32 and BF16 data and for bit plans from "nothing stored" to 8 bits; on queries built from the copy's own error
vectors; at input scales from 2⁻⁶⁰ to 2⁶⁰. The search equals the full scan for k = 1, 5, N and above N, with ties
and non-finite queries. Removing the copy-error term or the residual term is caught.

`tpc/rotated.py` is a PyTorch reference that counts work. It supports no claim about time. The kernel below does.

### The turned kernel

`tpc/head/turned.py` is the top-1 kernel of `tpc/head/kernel.py` with the first pass in turned axes. It stores 4 bits
for the first `stored` groups of 128 turned dimensions and nothing for the other groups, so the first pass reads
`stored / G` of the codes. Only the preparation of the query is new code. The screen, the seed, the rescore and the
pick are the kernels of `tpc/head/kernel.py`, called unchanged, and the native scorer is the rescore kernel on the
original `x` and `w`. "Exact" therefore means: the same id as `TwoPassHead(w)(x, prune=False)`.

`V` is any finite K × K FP32 matrix. `u = w V` is defined as the FP64 numbers computed at build time. `Q` is the 4-bit
copy of `u` in the stored groups and zero in the others. `z = Vᵀx` in real arithmetic, `z̃` is what the FP32 matrix
product returns for it, and `z16` is the FP16 copy of `z̃` that the screen reads. In real arithmetic

```
x · w  =  z16 · Q  +  z16 · (u − Q)  +  (z − z16) · u  +  x · (w − V u)
```

| Term | Bound | Why |
|---|---|---|
| computed screen − `z16 · Q` | `Σ_stored ROUND · scale_g · ‖z16_g‖ + SLACK · ‖z16‖ · ‖Q‖` | The screen is the same code as before, applied to `z16` and `Q`: `ROUND` per group as derived in `kernel.py`, and the FP32 sum of at most 32 group terms, which `SLACK = 3 K · 2⁻²⁴` covers |
| `z16 · (u − Q)` | `Σ_stored ‖z16_g‖ · ‖u_g − Q_g‖ + Σ_unread ‖z16_g‖ · ‖u_g‖` | Cauchy–Schwarz per group. In an unread group `Q_g = 0`, so the whole group is the error |
| `(z − z16) · u` | `(‖z − z̃‖ + ‖z̃ − z16‖) · ‖u‖` | `‖z̃ − z16‖` is computed per query. For `‖z − z̃‖`: an FP32 dot product of K terms, summed in any order, with or without fused multiply-add, is within `K u / (1 − K u) · Σ|x_i V_ij|` of the real one, `u = 2⁻²⁴`; `1.01 · K · 2⁻²⁴` covers that for K ≤ 4,096, and `K · 2⁻¹⁴⁹` covers products that underflow. The sum `|x|ᵀ|V|` is itself computed in FP32 and can be `K u` short, hence a factor 1.001 |
| `x · (w − V u)` | `‖x‖ · ‖w − V u‖` | The residual per row, in FP64 with the rounding of computing it added, as in the table above |
| native − `x · w` | `SLACK · ‖x‖ · ‖w‖` | The FP32 sum of the exact score, as in `kernel.py` |

The kernel's bound is a dot product of 32 numbers per query with 32 `uint8` numbers per row. The G group columns
carry the first two rows of the table. Three more columns carry `SLACK ‖x‖ × ‖w‖`,
`(‖z − z̃‖ + ‖z̃ − z16‖ + SLACK ‖z16‖) × (‖u‖ + ‖u − Q‖)` and `‖x‖ × ‖w − V u‖`. The factor `‖u‖ + ‖u − Q‖` is at
least `‖u‖` and at least `‖Q‖`, so one column serves both uses. The seed kernel reads the `‖w‖` column for its floor,
as before. Per-group norms are rounded up by 1.0001, norms over all K dimensions by 1.001 or 1.01, the `uint8`
values are rounded up, and `BOUND_UP` covers the TF32 dot of the 32 columns, as in `kernel.py`. The FP32 product
must not run in TF32: the kernel refuses to run with `torch.backends.cuda.matmul.allow_tf32` set.

**Tests** (`tests/test_turned.py`). On the CPU: the packed bound encloses the native score for fitted axes, fitted
axes with the dimensions inside each group mixed, the identity, the zero matrix, a random matrix that is not a
rotation and a matrix scaled by 300; for 1, 2 and 3 stored groups; at input scales 2⁻³⁰, 1 and 2²⁰; and for queries
aimed along the copy's own error and into the unread groups. Removing the column of the unread groups, of a stored
group, or of the residual is caught. On a GPU: the kernel returns the id of the full rescore for all of those
matrices at batch sizes 1 to 17, exact duplicates go to the lower id, and a kernel whose error columns are zeroed
returns wrong ids.

### Turned axes for indexer scores

`tpc/indexer/turned.py` puts the first pass of section 9 under the bounds of section 6. The native scorer and the
second pass are those of the indexer: survivors are scored with the original queries and keys.

**Per head.** With `V` any `d × d` matrix, `u` the stored FP64 numbers `k V`, `û` their low-bit copy, `z_h = Vᵀq_h` and
`z̃_h` the FP32 numbers the first pass uses for it, the identity of section 9 gives for every head

```
q_h · k  =  z̃_h · û  +  z̃_h · (u − û)  +  (z_h − z̃_h) · u  +  q_h · (k − V u)
```

So the computed first-pass dot `a_h` is within `ρ_h = Σ_g ‖z̃_hg‖ · ‖u_g − û_g‖ + ε_h` of `q_h · k`, with

```
ε_h  =  1.01 · d · 2⁻²⁴ · ‖z̃_h‖ · ‖û‖  +  ‖z_h − z̃_h‖ · ‖u‖  +  ‖q_h‖ · ‖k − V u‖  +  d · 2⁻¹⁴⁸
```

The four parts are the FP32 dot in any order, turning the query in floating point, the residual of `V u` against `k`
(each bounded as in the table of section 9), and products that underflow. That is the form section 6 starts from:
a radius per group and a remainder per head. The `independent` bound follows as before.

**Jointly.** Turning is linear, so for a set `S` of heads with weights `w_h ≥ 0`

```
Σ_S w_h (q_h · k)  =  Σ_S w_h (z̃_h · û)  +  (Σ_S w_h z̃_h) · (u − û)  +  Σ_S w_h [(z_h − z̃_h) · u + q_h · (k − V u)]
```

| Term | Bound |
|---|---|
| `Σ_S w_h (z̃_h · û)` against `Σ_S w_h a_h` | `Σ_S w_h` times the first and last part of `ε_h` |
| `(Σ_S w_h z̃_h) · (u − û)` | `Σ_g ‖(Σ_S w_h z̃_h)_g‖ · ‖u_g − û_g‖`: Cauchy–Schwarz per group on the summed turned query, where heads that point apart cancel |
| the bracket | `Σ_S w_h` times the second and third part of `ε_h` (triangle inequality: these terms are rounding-sized, so nothing is gained by bounding them jointly) |

Together: `|Σ_S w_h (q_h · k) − a_S| ≤ Σ_g ‖z̃_Sg‖ · ‖u_g − û_g‖ + Σ_S w_h ε_h`, which is exactly what `joint_subsets`
computes when it is given the turned queries, the turned radii and `ε_h`. `joint_active` uses the same three inputs
(the Gram matrix of the turned heads per group, the radii, and `ε_h` for the surely-active heads) and holds for the
same reason. `finish` adds the rounding of the native sum from the original norms, as before. The three bound
functions of `tpc/indexer/certificates.py` are used as they are: `TurnedIndexerIndex.screen` fills the same `Screen`.

Nothing is assumed about `V`, and a group with 0 bits has its whole length `‖u_g‖` as radius. Keys with a gain are
not supported in turned axes.

**Bytes.** Counted like the plain copy (`tpc/quantize.py`): codes, an FP16 scale per stored group, one byte per
radius for every group, and one byte for each of the four norms a key carries (`‖k‖`, `‖û‖`, `‖u‖`, `‖k − V u‖`; the
plain copy has two). The matrix is read once per query: `4 d²` bytes with FP32 entries, `2 d` for a reordering.

**Tests** (`tests/test_indexer_turned.py`): the interval encloses the native score under all three bounds for axes
fitted to queries, to keys and to both, for reordered dimensions, the identity, a random matrix that is not a
rotation, an ill-conditioned one, one stored in single precision, the zero matrix and a matrix scaled by 300; for
bit plans from "nothing stored" to 8 bits; for 12 heads with signed weights; for heads that point along the copy's
own error and heads that live entirely in groups that are not stored; at query scales from 2⁻⁶⁰ to 2⁶⁰. The search
returns the native top-k for k = 1, 5, 32, N and above N in all four configurations, with exact copies going to
the lower id, with masks and short prefixes, and with queries that cannot be certified. Removing the radius of the
groups that are not stored, of the stored groups, or the residual is caught.

**Measured** on queries and keys captured from Qwen4-35B-A3B (`indexerturned-20261229-195955-4bbdbd`, 1,920 rows):
the same blocks as the native scan on every row in every setting, and 1.046× the bytes of the best plain first pass.
The bound is sound and, on this indexer, of no use. [RESULTS.md](RESULTS.md), section 3, has the table.

## 10. A middle level for the output head

The Triton head (`tpc/head/kernel.py`) has two levels: INT4 for every token, BF16 rows for the blocks the INT4 bound
leaves. On text where many tokens score close to the best one, that is hundreds or thousands of blocks per row, and
their BF16 rows become most of the time. `tpc/head/ladder.py` puts one level between the two. It changes what is read,
not what is returned: the native scorer, the floor, the tie rule and the rule "skip only on a certified `ub < floor`" are
those of section 5, and `head(x, prune=False)` is the same full scan.

**The code.** For token `i` and group `g` of 128 dimensions let `Q_ig` be the INT4 copy as stored (codes times the FP16
scale `s_ig`). The middle level stores `R_ig = c · t_ig`: codes `c = round((W − Q) / t)` in [−8, 7] and an FP16 scale
`t_ig`, chosen per group among `s / 16` and a few fractions of the largest residual by squared error. It also stores the
norm `||W_ig − Q_ig − R_ig||`, computed in FP64 from the stored codes and scales and rounded up into one byte.

**The score.** The first pass keeps its score `a_i` of every token. For a block that the first pass left, the middle level
computes

    mid_i = a_i + Σ_g t_ig · (x16_g · c_ig)

in FP32, where `x16` is the FP16 copy of the hidden state that the first pass also reads.

**The bound.** With `u = 2⁻²⁴`:

    |x · W_i − mid_i| ≤ [ Σ_g (||W_ig − Q_ig − R_ig|| + MID_S · s_ig + MID_T · t_ig) · ||x16_g||
                          + (SLACK · ||x|| + ||x − x16||) · ||W_i|| ] · BOUND_UP

Term by term:

1. *Quantization.* `x16 · W_i − x16 · (Q_i + R_i) = Σ_g x16_g · (W − Q − R)_ig`, at most `Σ_g ||x16_g|| · ||W_ig − Q_ig − R_ig||`
   by Cauchy–Schwarz per group. The norm is measured, so a group whose residual does not fit 4 bits (the INT4 copy clipped
   an outlier) makes the bound of that token wide and never wrong.
2. *The kept score.* `a_i` differs from `x16 · Q_i` by at most `ROUND · Σ_g s_ig ||x16_g||`: that is the first pass's own
   allowance (`ROUND` = 0.005, derived in `tpc/head/kernel.py`), and the stored value is the one that allowance is about.
3. *The residual dot.* A product of an FP16 value (11 significant bits) and a code of magnitude at most 8 is exact in FP32.
   A sum of 128 such products in any order is off by at most `127 u · Σ|x c| ≤ 127 u · 8 · √128 · ||x16_g||` = 6.9·10⁻⁴
   `||x16_g||`. The product with `t_ig` adds one rounding, `u · 8 √128 · t_ig ||x16_g||`.
4. *Adding the terms up.* `mid_i` is formed by `G ≤ 31` additions. Each is off by at most `u` times its partial sum, and a
   partial sum is at most `|a_i| + Σ_g |term_g| ≤ Σ_g 7 √128 · s_ig ||x16_g|| + Σ_g 8 √128 · t_ig ||x16_g||` plus the
   errors already counted. That is `31 · 79.2 u` = 1.5·10⁻⁴ per `s_ig ||x16_g||` and `31 · 90.5 u` = 1.7·10⁻⁴ per
   `t_ig ||x16_g||`. The last addition, of the bound to the score, is one more of the same kind.
5. So the rounding is within `(0.005 + 1.5·10⁻⁴ + 5·10⁻⁶) · s_ig ||x16_g||` and `(6.9 + 0.05 + 1.7 + 0.05)·10⁻⁴ · t_ig ||x16_g||`.
   `MID_S` = 0.0055 and `MID_T` = 0.002 cover both, with room for the second-order terms.
6. *The last column* is unchanged: `x − x16` is what the FP16 copy lost, and `SLACK` covers the FP32 sum of the native score
   that the comparison is finally about.
7. *`BOUND_UP`.* The bound is a plain FP32 sum of 32 non-negative products, with one more product per term that converts
   the row's norms to the unit of this level's error bytes (a ratio rounded up when the copy is built). About 70 roundings
   of relative size `u` can make it too small by 4·10⁻⁶ of its value. The first pass's factor of 1.003 is kept.

A block's upper bound becomes the smaller of what it was and `max_i (mid_i + bound_i)` over its 16 tokens. The comparison
that picks the smaller is false for a NaN, so a NaN leaves the first bound in place. Rows outside the supported range of
section 5 have an infinite bound in both levels and are scanned whole. Values that underflow in the products above are
below 2⁻¹⁴⁹ each, far under the smallest value the last column can take inside the supported range (about 10⁻²⁴).

**What it does not do.** It does not raise the floor from lower bounds, and it does not settle a winner without a BF16
row: the seed already costs one, and the work study found that step worth little for a greedy head
(`headladder-20270101-191609-e826a8`). It stores 4 bits or nothing, as the first pass does.

**Cost.** `N · K / 2` bytes of codes, `N · (2 G + 32)` bytes of scales and error norms, and 4 bytes per token and batch row
for the kept scores. A block costs the level about a quarter of the bytes of its BF16 rows.

**Checks.** `tests/test_ladder.py` (the bound in FP64 on the CPU, including a variant without error norms that must be
caught), `python -m tpc.bench.ladder run` (gate on every captured row against the full scan and against the two-pass
head, then work and time) and `python -m tpc.bench.head_adversarial --impl tpc.head.ladder` (the suite of the two-pass
head, inputs built from this level's own rounding error, the upper bounds after the level against FP64, and five broken
variants of the level).
