# Worklog

Newest entry last. Every number names the run id it comes from (`results/*.jsonl`). Failed and null results stay in.

## 2026-12-28 — repository set up, four applications, first measurements

Machine: NVIDIA GeForce RTX 4090 Laptop GPU, 16 GB, driver 580.196.07, torch 2.14.0 (CUDA 13), triton 3.8.0,
vLLM 0.35.0. Real data: 14,386 hidden states of Qwen3-4B on 64 questions of `traces/gsm8k_200.jsonl`.

### What was built

- A shared core in plain PyTorch: pinned native arithmetic (`tpc/arith.py`), low-bit copy with rounded-up error
  norms (`tpc/quantize.py`), certified intervals (`tpc/bounds.py`), two exact selection rules (`tpc/select.py`).
- Four applications on it: output head and retrieval (`tpc/linear.py`, `tpc/retrieval.py`), speculative verification
  (`tpc/spec.py`), sparse-attention indexer with three bounds (`tpc/indexer/`).
- The Triton output head, its correctness gate, its adversarial suite and the vLLM 0.35.0 plugin, carried over from
  the earlier output-head project with new names (`tpc/head/`).
- Benchmarks, a suite runner for any machine, an end-to-end vLLM run with a streaming client, a Modal app, and a
  RunPod bootstrap script that has not been run.

### Results

| What | Result | Run id |
|---|---|---|
| Head gate, real states | 0 prune errors, 0 invalid ids, 14,386 rows. Mean 11.0 of 9,496 blocks re-scored | `headcheck-20261228-203950-b1c599` |
| Head adversarial suite | PASS on 186,361 rows; 7 of 7 broken variants caught | `headadv-20261228-205029-92a38d` |
| Head latency, clock free | Two-pass 436–534 µs, BF16 1,421–1,485 µs: 2.78–3.37×. Same token on every row | `headbench-20261228-203958-9f3284` |
| Head latency, clock pinned 660 MHz | Two-pass 716–799 µs, BF16 1,964–2,057 µs: 2.50–2.78× | `headbench-20261228-210019-e4d831` |
| vLLM end to end, Qwen3-4B | TPOT p50 17.16 → 16.20 ms (−5.6%), step 16.90 → 15.94 ms (−5.7%), 432 → 458 tokens/s. TTFT: runs overlap. Verify: 0 different tokens in 1,796 steps | `e2e-20261228-210622-0b84a9` |
| Speculative verification step | Two-pass 451–471 µs, BF16 1,407–1,441 µs: 3.04–3.14× | `spec-20261228-205404-89d68c` |
| Indexer pruning, synthetic | Exact in all 340 combinations, 0 fallbacks. Traffic model: see below | `indexer-20261228-205238-e754ec`, `-211329-6843a7`, `-211334-ad784f`, `-211340-670720`, `-211611-6d0830`, `-212853-d49d26`, `-212907-abf177` |
| Retrieval, synthetic | Exact in all 36 top-k settings. Kernel top-1: 4.07–4.46× with planted neighbours, 2.01× and 0.73× without | `retrieval-20261228-205643-273860` |

### What the results mean

- **The head port reproduces.** At 660 MHz the times match the earlier project's (715–791 µs against 1,960–2,008 µs).
- **Free clock against pinned clock.** The GPU sits at its 115 W cap, so each implementation settles at its own clock
  (two-pass about 1,160–1,360 MHz, BF16 1,230–1,470 MHz). Both runs are kept; neither is "the" number.
- **End to end the gain is about 6%**, because the head is about 1.4 ms of a 17 ms step. On Qwen3-0.6B a single
  short run per arm showed −11.5% TPOT (`e2e-20261228-211639-c56332`); one run per arm, so an indication only.
- **Answer texts are not evidence about the head.** Two stock runs agreed with each other on 48 of 64 answers; batches
  form differently from run to run. The verify run (0 different tokens) is the evidence.
- **A draft token is not a useful seed.** Leader as floor: 7.8 rows to re-score of 151,936. Right draft alone: 7.7.
  Runner-up alone: 667. Random token alone: a full scan.
- **Indexer: exact, and the saving depends on the key format.** FP8 native keys cap an INT4 first pass at about
  0.54–0.61× of the bytes before any re-scoring. Synthetic results with INT4: 4 heads with BF16 keys 0.31–0.52×, with
  FP8 keys 0.58–0.83×; 64 signed heads 1.39–1.61× (a loss), and 0.91–1.05× at INT6. Longer contexts help (22% → 4.1%
  of keys at 4 heads from 32,768 to 524,288 keys). Fewer bits are not a general win: at 524,288 keys INT2 left 72–100%
  of keys needing a native score, and INT3 was level with INT4 on structured data and far behind on unstructured data. Synthetic tensors do not settle it: real captures are the next step.
- **Qwen's indexer is the better target.** Its keys are BF16 by default (see the facts below), which is the
  favourable row. My first summary led with the FP8 option and was too pessimistic for it.
- **Retrieval can lose.** On structureless data at batch 16 the two-pass kernel was slower than a plain matmul
  (630 µs against 461 µs): about 2,900 of 16,384 blocks per row had to be re-scored.

### Mistakes found and fixed on the way

- An all-zero row made the 8-bit quantizer divide zero by zero (the FP16 scale underflowed). Scales now have a floor.
- `select.interval` counted a candidate twice when it was scored natively and then ruled out. `n_reject` now counts
  only candidates ruled out by a bound alone.
- The seeded rule compared `hi >= floor`, which would rule out a candidate whose upper end is NaN. It now keeps
  everything that is not provably below the floor.
- The adversarial suite assumed at least 4,055 states and failed on the short state set of the smoke tier. It now
  wraps around; with long state sets it runs exactly as before.
- The first end-to-end report called the answer-text differences "a few" and printed a TTFT change that was within
  run-to-run spread. The report now prints same-arm agreement and marks overlapping ranges.

### Facts read from source (2026-12-28)

- DeepSeek-V3.2-Exp reference code: indexer with 64 heads of 128 dimensions, top 2,048; score is relu of each head's
  dot product, weighted, summed, times a per-key scale; head weights come from a plain linear layer and **can be
  negative**; keys and queries are FP8 with one power-of-two scale per vector.
- Qwen's indexer in vLLM 0.35.0 (installed copy, `models/qwen4_exp/nvidia/`): block-level keys, top 512 or 2,048
  blocks, keys **BF16 by default** with unscaled FP8 as an option; the Triton kernel computes the score as the plain
  sum over heads of `relu(q_h · k)` in FP32, **without head weights**. The first reading of the web copies had missed
  the kernel file; the installed package has it. Head count comes from the model configuration and was not checked.

### Not done

- Indexer on captured tensors; an indexer kernel; any serving integration beyond the output head.
- Other models, and other GPUs beyond the L4 smoke test below. `cloud/runpod_bootstrap.sh` has not been run.

### Modal smoke test (2026-12-28, approved by the user)

`modal run cloud/modal_app.py --e2e`: NVIDIA L4, driver 620.70.10, torch 2.14.0 (CUDA 13), Qwen3-0.6B.
**All 11 steps and every gate passed** (`suite-20261229-052213-44ab28`, 600 s in steps, 615 s on the client's
clock; files in `results/cloud/modal-l4-20261228-213218/`). Cost not read from a bill: about $0.15 of L4 time at
the list price in the README.

- Tests 253 passed, 3 skipped. Head gate PASS on 2,011 captured states (`headcheck-20261229-052419-291925`).
  Adversarial suite PASS, 172,611 rows, 0 prune errors (`headadv-20261229-052518-30d2bd`).
- Head, 151,936 × 1,024 (`headbench-20261229-052522-12e949`): two-pass 370.7 µs at batch 1 and 402.9 µs at batch 8
  against 1,282.2 and 1,308.4 µs for BF16 (3.46×, 3.25×). Marlin INT4 was faster (334.6, 374.5 µs) and picked
  another token in 1 of 50 and 10 of 400 rows; two-pass in none.
- Verification with 3 drafts 389.7 against 1,279.0 µs (`spec-20261229-052615-8e1ece`).
- Retrieval top-1, synthetic, 65,536 rows (`retrieval-20261229-052637-e5edc9`): 2.48× to 4.95× with a clear best
  match; without one 1.21× at batch 1 and **0.65× at batch 16 (slower)**.
- vLLM, 16 requests, one run per arm (`e2e-20261229-052710-406962`): TPOT p50 6.141 → 5.249 ms (−14.5%), 196 kernel
  steps, 4 fallbacks; verify run 0 of 196 tokens differ.

What it means: the pinned environment builds from `requirements.lock` on a clean image and the whole path, kernel
and vLLM plugin included, works on a second GPU and driver. It is one 2-second round per setting and one server run
per arm, so the speed figures are indications only. The records carry git id `7a1c2c5-dirty`: the run was started
before the code was committed.

### Next

1. Indexer on real tensors: capture queries and index keys from a model that has an indexer, at 32K and 128K
   tokens. Needs a larger cloud GPU, so it needs the user's go-ahead with a stated cost.
2. `cloud/runpod_bootstrap.sh` is still untested.
