# Roadmap

Ordered by what would change a decision soonest. A box is ticked only when its result is in `results/` and noted in
`worklog.md`. [RESULTS.md](RESULTS.md) has what is already measured.

## 1. Output head

- [x] Port the Triton head, its correctness gate and its adversarial suite. Gate passes on Qwen3-4B states.
- [x] Latency against the BF16 head and vLLM's Marlin FP8 and INT4 heads, per call and at the tail.
- [x] vLLM 0.35.0 plugin, with TTFT, TPOT and in-server step timing.
- [x] Held-out prompts, Marlin INT4 and a plain BF16 control inside vLLM; answer accuracy on 1,119 questions.
- [x] A first pass below 4 bits (fewer bits, fewer dimensions, fitted and random rotations, block-wise rotations,
      a 4-bit middle level). Result: about 18% fewer modelled bytes at best; not worth a kernel on this head.
- [x] The verify check of `tpc.e2e.run`: the count against vLLM's head is reported, the gate is the replay of every
      differing token against the pinned scorer (`docs/METHOD.md`, "The serving gate").
- [ ] The saved cases of a verify run (`mismatches.pt`) are git-ignored, so a gate cannot be re-run from a clone.
      Store them in a small text form if that matters.
- [x] Accuracy with three runs per head, a second data set (SVAMP) and a calibrated INT4 head
      (`e2e-20261229-103726-06a727`, `e2e-20261229-090746-fc9bd7`). The round-to-nearest INT4 head lost answers on
      GSM8K, the calibrated one did not clearly, and on SVAMP no head stood out. GSM8K repeated from a committed
      revision with stock, two-pass and calibrated INT4 (`e2e-20261231-114218-ac6f10`): the same picture.
- [x] The head at batch 17 to 128 (`headbench-20261230-225836-459f29`): 1.95× over the BF16 head at batch 32, 1.30× at
      48, 1.00× at 64, 0.56× at 128. The first pass is loaded once per 16 rows, and the time steps up at 17, 33 and 49.
- [ ] A first pass that reads its INT4 copy once for more than 16 rows. Until it exists the head is a win up to batch
      48 on the laptop GPU and a loss at 128. A kernel change: its own gate and a passing adversarial suite before any
      timing, and `ROUND`, `SLACK` and `BOUND_UP` stay as they are (`backlog.md`, entry 1, step C).
- [x] Two wrong winners that an outside review of 2026-12-30 found, on synthetic inputs: tiny head rows whose FP32
      norms underflowed, and a search run inside `torch.autocast`. Fixed, with the supported numeric range stated in
      `docs/METHOD.md` ("Where the bounds hold"), tests in `tests/test_numeric_domain.py` and a new family in the
      adversarial suite (`headadv-20261230-225835-0b938a`: 191,161 rows, every one also unpruned, 0 errors).
- [x] The serving gate compares every row of a verify run with the unpruned kernel (check C), refuses a run without
      complete comparisons, checks the fingerprint of the head weights, and runs before any timed arm.
- [x] What the serving gate demands. In `e2e-20261231-004912-7cd35f` one token of 292,602 was the kernel's full-scan
      token and not the token of the tree scorer in `tpc/arith.py`, and the gate failed
      (`e2egate-20261231-011439-46b961`); pruning changed 0 rows. Decided on 2026-12-31: the gate is the comparison
      with the kernel's own full scan on every row, and the tree comparison is a reported count
      (`docs/METHOD.md`, "The serving gate"). The alternative, a second pass that sums in the tree's order, was not
      taken.
- [ ] The rate at which the tree scorer and the kernel's full scan pick different tokens on captured states. The
      gate replays only tokens that differ from vLLM's head, so it sees a part of them.
- [ ] A matched comparison with another screened head (the prior-art list has two public ones) under the same
      weights, batches, reference, tie rule, GPU and memory budget. The BF16 head and Marlin answer other questions.
- [ ] A workload limited by KV-cache memory, at a fixed arrival rate. The INT4 copy costs 4.8% of the KV cache
      (30,208 against 31,744 tokens), which could reverse the result there.
- [ ] A second and third model family (the head width and vocabulary change the balance): Qwen3-8B, a Llama, a Gemma.
- [ ] Data-centre GPUs (L4, L40S, H100) through `cloud/modal_app.py --tier full`. Memory bandwidth differs a lot from
      a laptop GPU, and so may the gain.
- [ ] Top-k and top-p sampling: the same first pass can certify a top-k set (`tpc/linear.py` already does, in
      PyTorch). A kernel needs the k-th score as the floor, not the best.
- [ ] Tail latency: the slowest calls re-score thousands of blocks. Bound the worst case or dispatch to the plain
      head when the first pass sees no clear leader.

## 2. Sparse-attention indexer

- [x] Native scorer, three bounds, four configurations, exactness tests. Synthetic pruning study.
- [x] Capture real queries and keys from a model with a learned indexer (2026-12-29): Qwen/Qwen4-35B-A3B on
      three documents of 131,072 tokens, all ten indexed layers, with `tpc/bench/indexer_capture.py` on a Modal H200
      (job `modal-qsa-h200-20261229-195337`, capture gate PASS). Studied with `tpc/bench/indexer_turned.py`
      (`indexerturned-20261229-195955-4bbdbd`): exact on all 1,920 rows in all 3,420 settings, no fallbacks.
- [x] A first pass in fitted axes with unequal bits (`tpc/indexer/turned.py`, bound in `docs/METHOD.md` §9):
      1.046× the bytes of the best plain first pass on captured rows, 1.016–1.056× per layer. A loss by the
      thresholds set before the run (0.8× a win, 1.0× a loss). Stopped. Queries and keys are each concentrated, but
      in different directions.
- [x] Check the assumed score formula for Qwen's indexer against its scoring kernel: a plain sum of `relu(q_h · k)`
      over heads in FP32, BF16 keys by default (vLLM 0.35.0).
- [ ] Pin one serving backend's arithmetic and tie rule as the native scorer. Known so far: the model's
      configuration gives 4 heads of 128 dimensions, one key per 4 tokens and the top 512 blocks, and the FP64
      reference scan selected the same blocks as the model's own FP32 scorer in transformers 5.27.1 on 1,920 of
      1,920 captured rows. vLLM's scoring kernel has not been compared on real rows.
- [x] The bar set before the capture: an indexer kernel is worth writing only if about 80% of the visible keys
      avoid a native score on real rows, at p50 and at p95. Measured (`indexerturned-20261229-195955-4bbdbd`): not
      with 4 bits (37.7% of the keys avoided at p50, 10.5% at p95). With 6 bits only from 32,768 tokens upward:
      89.6% / 85.3% avoided (p50 / p95) between 32,768 and 65,536 tokens and 94.6% / 91.6% above, but 75.6% / 59.9%
      below 32,768 tokens. Bytes read against a BF16 scan: 0.507× over all rows, 0.45× at the longest contexts, with
      a floor of 0.41×.
- [ ] Open decision: a kernel would need a 6-bit first pass and could at most about halve the bytes of the scan.
      Whether that ceiling is worth a kernel has not been decided, and no kernel has been started.
- [ ] With FP8 native keys an INT4 first pass can save at most half the bytes. Decide whether that ceiling is worth a
      kernel before writing one.
- [ ] Masks that serving really applies: the open block, forced local keys, per-request prefixes in a batch.

## 3. Speculative verification

- [x] Verification step timing with the existing head on consecutive positions. Seed study.
- [x] Finding: a draft token as seed adds nothing over the first pass's own leader, and a wrong draft as the only
      seed can force a full scan. Keep the leader search.
- [x] The vLLM plugin handles steps with draft tokens and the draft model's head. Time per output token −4.8% on the
      laptop and −5.7% on a Modal L40S (`e2e-20261229-135320-5a282e`, `e2e-20261229-221927-13e4c5`), gates passed.
- [x] An arm with the two-pass head on the draft model only (`e2e-20261230-235913-f18b4e` on the laptop,
      `e2e-20261231-065642-5d3d49` on an L40S): −3.1% and −3.7% alone, against −1.6% and −2.2% for the target head
      alone and −4.9% and −5.7% for both. The plugin counts accepted draft tokens: 2.40 of 3 per verification.
- [x] An approximate head on the draft model only (`e2e-20261231-012911-468eaf`): Marlin INT4 there is as fast as the
      two-pass head (−3.1% against −3.2%, runs overlap) and loses a little acceptance (2.39 against 2.40 of 3 draft
      tokens; 3.3% of its draft tokens differ from vLLM's). No reason to prefer either on this pair of models.
- [ ] Other draft lengths, a larger target model, and draft heads above 64 rows per step.
- [ ] Sampling-based verification needs probabilities, not an argmax. Out of scope until top-k sampling works.

## 4. Retrieval

- [x] Exact top-k in PyTorch for FP32 and BF16 corpora. Top-1 latency with the head kernel on a synthetic corpus.
- [x] A public embedding set with real queries: BEIR Natural Questions, 1,048,576 passages
      (`retrieval-20261229-210423-9ec623`).
- [x] A kernel with the first pass in fitted axes (`tpc/head/turned.py`): 2.3× over the 4-bit kernel at batch 1 with
      0.38× the bytes, slower than a BF16 matmul at batch 16 when only one group is stored
      (`turned-20261229-220921-66300d`). It stores 4 bits or nothing per group; unequal widths have no kernel.
- [x] A comparison with a search library: against FAISS's exact GPU search on the laptop GPU the 4-bit kernel is
      3.5× to 5.4× faster and the turned kernel 8.0× to 11.1×, at 1,048,576 passages (`faiss-20261229-162405-4a6156`);
      on a Modal L40S 3.9× to 4.3× and 8.4× to 8.6× (`faiss-20261230-011721-bcda40`).
      The same run shows what the BF16 scorer costs: its passage is below the true best on 28 of 1,024 queries.
- [x] Axes fitted to the corpus instead of to queries: as fast or faster, fewer blocks re-scored
      (`turned-20261229-160612-8c934b`). On 75,200 passages the turned kernel is slower than the 4-bit kernel
      (`turned-20261229-160004-41563e`).
- [x] Timings over every query instead of 20 random batches per size, with p50, p95, p99 and the slowest call, and
      the whole corpus searched (`turned-20261230-232626-b43bc3`, `faiss-20261230-232029-2c7bfc`,
      `faiss-20261231-070249-2b94e9`). The ratios held; the one-group setting at batch 1 was understated 1.6 times.
      With a new order every round, build time and extra storage: `turned-20261231-012129-a3d4b7`,
      `faiss-20261231-012526-3d0421`.
- [ ] The corpus file stores the labelled passages before the sampled distractors, and the lower id wins a tie.
      Shuffle the storage independently of the labels and report retrieval metrics (recall, nDCG) before any claim
      about relevance. So far only the loss of score against the true best is measured.
- [ ] A native scorer for retrieval that compares in FP32, so that the kernel returns the passage an FP32 scan
      returns. It changes the pinned scorer and the meaning of the bound: derivation in `docs/METHOD.md`, enclosure
      tests and the adversarial suite first. Until then the retrieval result is "a BF16 scan's answer, faster".
- [ ] A second corpus and embedding model, top-k in the kernel, cuVS, and queries that drift from the sample the
      axes were fitted on.
- [ ] Unequal bit widths per group in a kernel. The kernel stores 4 bits or nothing per group. The work study in
      PyTorch left 10.5 passages for a native score with 2 bits on average, against 14.6 with 4 bits everywhere
      (`rotation-20261229-210936-9df705`), so there may be more to gain; no time has been measured for it.
- [ ] A top-k kernel, and corpora above 1,048,576 rows. The kernel's seed stage holds 4,096 tiles of `--block-n`
      rows, and 256 rows per tile is the largest setting that was run.
- [ ] Dispatch: on data without clear neighbours and at larger batches the two-pass kernel was slower than a plain
      matmul. Detect that from the first pass and fall back.

## 5. Across applications

- [x] Four bugs fixed on 2026-12-29: masked ids are excluded by id and a non-finite bound is a counted fallback;
      the Triton head refuses non-contiguous weights; the suite holds back every step behind a failed gate; the
      Modal image installs `requirements.lock` and checks it.
- [ ] One kernel family instead of a head kernel reused for retrieval: screen, seed, re-score and pick are the same
      four stages everywhere.
- [ ] Tighter bounds than plain Cauchy–Schwarz per group: smaller bound groups, rotations before quantization,
      residual codes for a third pass. Each must come with a proof note in `docs/METHOD.md` and adversarial tests.
- [x] Energy per token next to latency: −5.5% per token on GSM8K, −4.7% and −5.2% with a draft model
      (`tpc.bench.energy`). The sampled power agrees with the GPU's energy counter within 0.68% under load
      (`powercheck-20261229-161606-dd994d`); the counter itself must not be polled.
- [ ] Energy at a fixed request rate instead of at saturation, and a reading that is not the GPU's own (a wall meter,
      or a data-centre GPU with a board-level sensor).
- [ ] First use of `cloud/runpod_bootstrap.sh` on a rented RTX 4090, to compare a desktop card with the laptop one.
- [ ] The headline measurements again from a committed tree. Most records carry a commit id that ends in `-dirty`
      (`results/README.md` says why), and the saved cases of the verify gates are not in the repository. Done on
      2026-12-30 from a fresh clone for the gates, the kernel timings and the short serving series (the last section
      of `how-to-repro.md` lists the runs). Open at that point: the long serving series (held-out latency and
      accuracy, SVAMP, speculative decoding) and the runs on an L40S.
      On 2026-12-30 and 31 the head gate, the adversarial suite, the head up to batch 128, retrieval and FAISS over
      every query, the held-out latency series, speculative decoding and the indexer study were repeated from commits
      `d9f7d4e` and `0504c1d` (`docs/RESULTS.md`, section 7), retrieval and speculative decoding
      also on an L40S. The held-out accuracy series followed on 2026-12-31 from `9fddae2`
      (`e2e-20261231-114218-ac6f10`, gate passed). Still open: SVAMP.
- [ ] Records name the model, and since 2026-12-31 its revision. The tokenizer, the data set revision and the
      capture files are not pinned by a hash yet.

## Stopping rules

- A path whose correctness gate fails gets no benchmark and no quoted number until it passes.
- A path that is not faster than the optimized native path, with all overhead counted, is reported as a negative
  result and not tuned further without a new idea.
- No claim of novelty without a fresh literature and code search (`docs/PRIOR_ART.md`).
