# AGENTS.md — Two-pass Cauchy–Schwarz search

Instructions for any coding agent working in this repository. `README.md` says what the project is and what has been
measured. This file says how to work here. `docs/METHOD.md` has the mathematics, `docs/ROADMAP.md` the open work.

## The project

One technique, applied to several places in model inference where every candidate is scored and only the best few
are kept:

1. **Pass 1** scores every candidate with a low-bit copy (4 to 8 bits).
2. **A certified error bound** (Cauchy–Schwarz per group of dimensions, with rounding accounted for) says which
   candidates cannot be among the best.
3. **Pass 2** scores only the remaining candidates at native precision.

The result is the same ids as a full native scan. The goal is **lower latency with an identical answer**, shown across
applications, in this order: output head, sparse-attention indexer, speculative verification, embedding retrieval.

## What may be claimed

| Claim | Rule |
|---|---|
| "Exact" | Only as: the same ids as a named native scorer with a named tie rule. Never as "bit-identical model output" |
| "Faster" | Only with a measured kernel time, the gate of that run passed, and the baseline named. Modelled memory traffic is reported as traffic, not as time |
| "On real data" | Only for tensors captured from a model. Synthetic tensors check the plumbing and show trends, nothing more |
| "New" | Not without a fresh literature and code search. The method is prior art (`docs/PRIOR_ART.md`) |
| Negative results | Reported with the same prominence as positive ones |

## Status

| Application | PyTorch reference | GPU kernel | Serving integration | Evidence so far |
|---|---|---|---|---|
| Output head | `tpc/linear.py` | `tpc/head/kernel.py` (Triton, top-1, BF16) | vLLM 0.35.0 plugin, greedy only | Real hidden states, local GPU |
| Sparse-attention indexer | `tpc/indexer/`, and `tpc/indexer/turned.py` with the first pass in fitted axes | None | None | Tensors captured from Qwen4-35B-A3B (3 documents of 131,072 tokens); work counts and modelled bytes, no time |
| Speculative verification | `tpc/spec.py` | The head kernel at batch n + 1 | vLLM 0.35.0 plugin: greedy verification, and the draft model's head | Real requests, local GPU and Modal L40S |
| Retrieval | `tpc/retrieval.py`, `tpc/rotated.py` | The head kernel, and `tpc/head/turned.py` with the first pass in fitted axes (top-1, up to 1,048,576 rows) | None | Real embeddings (one corpus), Modal L40S and local GPU; against FAISS on both |

## Machine facts (probed 2026-12-28)

| Item | Value | Consequence |
|---|---|---|
| GPU | NVIDIA GeForce RTX 4090 Laptop GPU, 16 GB | Models up to about 8 GB of weights for serving runs |
| Driver | 580.196.07 | The pinned torch is a CUDA 13 build and needs the 580 series or newer |
| Power | The GPU runs at its 115 W cap under load | Unpinned, each implementation settles at its own clock. Record the clock; use `--clock` for an equal-clock comparison |
| Mains power | The power cord has a loose contact, so the laptop can drop to battery without notice | Check `/sys/class/power_supply/AC0/online` (1 = mains) before every timed run and read `ac_online_min` in its record afterwards |
| Sleep | A suspend with a job on the GPU crashes the NVIDIA driver, and the lid switch has reported "closed" for a few seconds on its own (2026-12-29) | Every benchmark that takes the GPU lock holds a lid and sleep inhibitor for as long as it runs (`awake` in `tpc/bench/common.py`). Wrap any other long GPU job in `systemd-inhibit --what=handle-lid-switch:sleep` |
| Energy | NVML's energy counter grows with every read on this driver: read 10 times a second it reported 1.41× the sampled power (`powercheck-20261229-161606-dd994d`) | Energy is sampled power times time (`Monitor`). Never poll the counter; `tpc.bench.power_check` reads it twice per window |
| sudo | Passwordless for `/usr/bin/nvidia-smi` only | `--clock` works. Nothing else may use sudo |
| Python | 3.12 in `.venv/`, managed with `uv`. FAISS's GPU build (CUDA 12) lives in `.venv-faiss/`, and the capture of indexer tensors (transformers 5.27.1, which loads Qwen4-35B-A3B) in `.venv-qsa/`, both apart from the pinned environment | Never install into the system or a conda base environment, and never install FAISS or another transformers into `.venv/` |
| Pins | torch 2.14.0, triton 3.8.0, vLLM 0.35.0, transformers 5.25.1 (`requirements.lock`) | The vLLM plugin refuses any other vLLM version |
| Cloud | Modal CLI configured. No RunPod tooling installed | `cloud/modal_app.py` passed its smoke test on an L4 (2026-12-28, and again 2026-12-29 with the image built from `requirements.lock`); `cloud/runpod_bootstrap.sh` is written and untested |

## Repo layout

```
README.md  AGENTS.md  CLAUDE.md  worklog.md  pyproject.toml  requirements.lock
docs/METHOD.md             the certificate, the two selection rules, numeric care, what "exact" means
docs/PRIOR_ART.md          earlier work; the method is not new
docs/ROADMAP.md            open work, in order, with stopping rules
tpc/arith.py               pinned native arithmetic: exact products, fixed tree sum, one rounding, the tie rule
tpc/quantize.py            low-bit copy with error norms that are rounded up
tpc/bounds.py              certified intervals for linear scores
tpc/select.py              exact top-k from intervals: `seeded` and `interval`, masks, fallbacks, counts
tpc/linear.py              LinearIndex: exact top-k of x @ W.T (output head, retrieval)
tpc/spec.py                greedy speculative verification on top of LinearIndex
tpc/retrieval.py           embedding search on top of LinearIndex, synthetic corpus
tpc/indexer/reference.py   native indexer scorer; presets for the Qwen-like and DeepSeek-like shapes
tpc/indexer/certificates.py  three bounds: independent, joint over subsets, joint over active heads
tpc/indexer/search.py      IndexerIndex, the four configurations, synthetic tensors
tpc/indexer/turned.py      the same search with its first pass in fitted axes and an own number of bits per group
tpc/head/kernel.py         the Triton output head (INT4 first pass, BF16 second pass)
tpc/head/turned.py         the same kernel with its first pass in fitted axes, storing the leading groups only
tpc/rotated.py             PyTorch reference: certified search in turned axes with unequal bits per group
tpc/head/plugin/           vLLM 0.35.0 plugin (TPC_HEAD=1)
tpc/head/step_timer/       in-server step timer plugin (TPC_STEP_TIMER=<file>)
tpc/bench/common.py        run ids, append-only records, GPU lock, sleep inhibitor, clock pin, monitor, CUDA-graph timing
tpc/bench/states.py        capture hidden states and head weights from a model (git-ignored output in cache/)
tpc/bench/head_check.py    correctness gate of the Triton head
tpc/bench/head_adversarial.py  adversarial suite for the Triton head
tpc/bench/head.py          head latency
tpc/bench/head_bits.py     work study: could the head's first pass read less? Fewer bits, fewer dimensions, turned axes (work counts; only `turn` is timed)
tpc/bench/spec.py          speculative verification: step time and seed study
tpc/bench/indexer.py       indexer pruning study (synthetic, or --capture for real tensors)
tpc/bench/indexer_capture.py  records the queries and block keys a model's indexers score; runs in .venv-qsa and observes only
tpc/bench/indexer_turned.py   work study on captured indexer tensors: plain first pass, spectrum, first pass in fitted axes
tpc/bench/retrieval.py     retrieval: pruning study and kernel time
tpc/bench/rotation.py      work study of turned axes with unequal bits (PyTorch, no time)
tpc/bench/turned.py        gate, work and time of the turned kernel
tpc/bench/embed_beir.py    embeds a public retrieval set (the input of the three studies above)
tpc/bench/faiss_cmp.py     retrieval against FAISS's exact GPU search: whose answer, time and energy as blocking calls
tpc/bench/faiss_child.py   the FAISS side of that comparison; runs in .venv-faiss and imports nothing from tpc
tpc/bench/power_check.py   sampled GPU power against the GPU's energy counter
tpc/bench/energy.py        joules per token and per correct answer, from recorded runs (no GPU)
tpc/bench/suite.py         one entry point for all of it, on any machine
tpc/e2e/                   start and stop vLLM, streaming client (TTFT, TPOT), runs with four heads (stock, two-pass,
                           Marlin INT4, plain BF16), answer scoring, replay of tokens that differed from vLLM's head
cloud/modal_app.py         the suite on a Modal GPU
cloud/modal_jobs.py        single paid jobs on Modal: retrieval, the turned kernel, speculative decoding, FAISS, the indexer capture. Each needs the user's go-ahead
cloud/runpod_bootstrap.sh  the suite on a rented pod (untested)
traces/gsm8k_200.jsonl     the fixed request trace. Never regenerate it
traces/gsm8k_heldout.jsonl the other 1,119 GSM8K test questions, not used during development
tests/                     pytest. CPU by default; tests marked `gpu` skip without CUDA
results/                   append-only JSONL records (see results/README.md)
cache/                     captured tensors. Git-ignored, never uploaded
```

Run everything from the repo root as `python -m <package>.<module>`.

## Commands

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.lock
source .venv/bin/activate

python -m pytest -q                                              # CPU and, with a GPU, the gpu-marked tests

python -m tpc.bench.states --model Qwen/Qwen3-4B --out cache/states_qwen3-4b.pt
python -m tpc.bench.head_check --cache cache/states_qwen3-4b.pt  # gate: read it before any timing
python -m tpc.bench.head_adversarial --cache cache/states_qwen3-4b.pt --out results/head_adversarial.jsonl
python -m tpc.bench.head run --cache cache/states_qwen3-4b.pt [--clock 660]
python -m tpc.bench.spec run --cache cache/states_qwen3-4b.pt
python -m tpc.bench.indexer run                                  # synthetic; --capture <file> for real tensors
python -m tpc.bench.retrieval run
python -m tpc.e2e.run run --model Qwen/Qwen3-4B --verify
python -m tpc.e2e.run run --model Qwen/Qwen3-4B --trace traces/gsm8k_heldout.jsonl --arms stock,two-pass,marlin-int4,bf16-direct --verify
python -m tpc.e2e.run replay --run <verify run id> [--cache cache/states_qwen3-4b.pt]   # the verify gate again on a recorded run (CPU)
python -m tpc.bench.head_bits run --cache cache/states_qwen3-4b.pt   # can the first pass use fewer than 4 bits? (work, not time)
python -m tpc.e2e.run run --model Qwen/Qwen3-4B --arms stock,two-pass-target,two-pass --verify-arms two-pass \
    --serve-args '--speculative-config {"method":"draft_model","model":"Qwen/Qwen3-0.6B","num_speculative_tokens":3}'   # speculative decoding
python -m tpc.bench.turned run --cache <states.pt of tpc.bench.embed_beir>    # the turned kernel: gate, work, time, energy (--fit both: queries and corpus)
uv venv --python 3.12 .venv-faiss && uv pip install --python .venv-faiss/bin/python faiss-gpu==1.16.1 numpy==2.3.5
python -m tpc.bench.faiss_cmp run --cache <states.pt>                         # against FAISS's exact GPU search
python -m tpc.bench.power_check run                                           # is the power reading consistent with the energy counter?
python -m tpc.bench.energy report                                             # joules per token from recorded runs (CPU)
uv venv --python 3.12 .venv-qsa && uv pip install --python .venv-qsa/bin/python transformers==5.27.1 accelerate torch==2.14.0 pytest
.venv-qsa/bin/python -m tpc.bench.indexer_capture check                       # gate of the capture script on a tiny random model (CPU)
python -m tpc.bench.indexer_turned run --captures cache/qsa/<name>            # captured indexer tensors: plain and fitted first pass (work, not time)

python -m tpc.bench.suite --tier smoke --model Qwen/Qwen3-0.6B   # all of the above, short
modal run cloud/modal_app.py                                     # the smoke tier on a Modal L4
```

Every benchmark has a `report` sub-command that re-prints a recorded run without a GPU.

## Hard rules

1. **Gate before speed.** Every benchmark compares the two-pass result with its native reference first and prints
   `GATE PASS` or `GATE FAIL`. A run whose gate fails yields no speed number.
2. **Bounds are not tuning knobs.** `ROUND`, `SLACK` and `BOUND_UP` in the head kernel, and the widening constants in
   `tpc/bounds.py` and `tpc/indexer/certificates.py`, must not be loosened to improve pruning. A change to a bound
   needs its derivation in `docs/METHOD.md`, an enclosure test, and a passing adversarial suite.
3. **No silent truncation.** A candidate list is never cut to a fixed size. If a row cannot be certified it falls
   back to the full native scan, and the fallback is counted and reported.
4. **Comparisons stay strict.** A bound never settles a tie. Tied candidates are scored natively; the lower id wins.
5. **The native scorer is pinned.** Say which one a result is exact against. Do not swap it to make numbers agree.
   In a vLLM verify run the count of tokens that differ from vLLM's own head is a reported number; the gate is the
   replay of every differing token against `tpc/arith.py`. More differing tokens than saved cases, or missing head
   weights, is never a pass.
6. **No fabricated numbers.** Every number in the README, the worklog or a summary comes from a line in
   `results/*.jsonl` (quote the run id) or is marked as cited from someone else.
7. **Append-only results.** Never edit or delete a line in `results/*.jsonl`.
8. **Label the data.** Synthetic or captured, in the record and wherever the number is quoted.
9. **One GPU job at a time.** Timed runs take a file lock (`/tmp/tpc-gpu0.lock`). Do not run installs, downloads or
   the test suite during a timed run.
10. **Mains power.** Never time anything on battery: the GPU is throttled. Check the power source before a timed
    run. Every record carries `ac_online_min` and `on_battery_samples`; a timed record with `ac_online_min = 0` is
    not evidence, and `tpc.e2e.run` marks such a timed run invalid. Runs that count and compare (gates, verify runs,
    work studies) are not affected.
11. **Clocks.** Runs are unpinned by default. `--clock MHZ` pins the clock and always releases it. After a killed
    pinned run: `sudo -n nvidia-smi -rgc`.
12. **Weights are never changed.** The low-bit copy is extra data. Model weights, KV caches and attention itself stay
    as the model defines them.
13. **vLLM version.** The plugin patches internal methods of vLLM 0.35.0 and refuses to start on any other version.
    Porting it to a new version means re-reading those methods, not relaxing the check.
14. **Paid cloud runs need the user's go-ahead**, one run at a time, with the expected cost stated. The Modal smoke
    test is the only exception. Never upload `cache/`, `results/raw/` or private notes.
15. **Private notes stay private.** Files matching `*.local.md` and the git-ignored brief in the repo root are never
    committed, quoted or uploaded.
16. **No claim of novelty** without a fresh search, and keep `docs/PRIOR_ART.md` current.
17. **Worklog.** Every session ends with a dated entry in `worklog.md`: what ran, the key number with its run id, and
    what it means. Keep failed attempts.

## Adding an application

Follow the same steps the existing four took, in this order. Stop at the first step that fails.

1. **Pin the native scorer**: data types, order of operations, tie rule, masks. Write it as a full scan.
2. **Derive the bound**, including every rounding step. Put the derivation in `docs/METHOD.md`.
3. **Build the search** on `tpc/select.py`. Do not write a new selection rule unless the existing two cannot express it.
4. **Test**: the interval encloses the native score; the search equals the full scan for ties, near-ties, zero and
   extreme values, k = 1, k = N, k > N, masks, non-finite inputs; a variant with the error norms removed is caught.
5. **Pruning study** on synthetic tensors, then on captured ones. Report the share that still needs a native score
   at p50 and p95, and the fallback rate.
6. **Only then a kernel**, with its own correctness gate and adversarial suite, timed against the best native path.
7. **Only then integration** into a serving engine, measured end to end.

## Result records

Every record carries `run_id`, `kind`, `git_sha`, `platform`, `gpu_name`, `driver`, the library versions and a
`timestamp`. `results/README.md` lists the files and the fields to read before trusting a number.

## Privileged commands

Only `sudo -n nvidia-smi -i 0 -lgc <mhz>,<mhz>` and `sudo -n nvidia-smi -i 0 -rgc`, and only through
`tpc.bench.common.locked_clock`. If `sudo -n` fails, tell the user the exact command to run. Never edit `/etc/sudoers*`.
