# Contributing

This is a measurement repository. A change is judged by whether its numbers can be trusted, so most of this page
is about how a measurement is made and recorded. The results that are already here followed these rules; where an
older record falls short of one, `results/README.md` or `worklog.md` says so.

## Setting up

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.lock
source .venv/bin/activate
python -m pytest -q          # CPU tests, and the GPU tests when CUDA and Triton are present
```

`requirements.lock` is the only tested environment (Python 3.12, Linux, torch 2.14.0, triton 3.8.0, vLLM 0.35.0,
transformers 5.25.1). torch 2.14 is a CUDA 13 build and needs an NVIDIA driver of the 580 series or newer. Two
tools need packages that conflict with the lock and live in environments of their own; nothing outside the lock goes
into `.venv/`:

| Environment | For | Built with |
|---|---|---|
| `.venv-faiss/` | The FAISS side of `tpc.bench.faiss_cmp` (a CUDA 12 build) | `uv venv --python 3.12 .venv-faiss && uv pip install --python .venv-faiss/bin/python faiss-gpu==1.16.1 numpy==2.3.5` |
| `.venv-qsa/` | `tpc.bench.indexer_capture`, which needs a transformers that loads Qwen4-35B-A3B | `uv venv --python 3.12 .venv-qsa && uv pip install --python .venv-qsa/bin/python transformers==5.27.1 accelerate torch==2.14.0 pytest` |

Run everything from the repository root as `python -m <package>.<module>`. Every command prints its usage with
`--help`.

## What may be claimed

| Claim | Rule |
|---|---|
| "Exact" | Only as: the same ids as a named native scorer with a named tie rule. Never as "bit-identical model output" |
| "Faster" | Only with a measured kernel time, the gate of that run passed, and the baseline named. Modelled memory traffic is reported as traffic, not as time |
| "On real data" | Only for tensors captured from a model or a public data set. Synthetic tensors check the plumbing and show trends, nothing more |
| "New" | Not without a fresh literature and code search. The method is prior art (`docs/PRIOR_ART.md`) |
| Negative results | Reported with the same prominence as positive ones |

## Rules for a measurement

1. Gate before speed. Every benchmark compares the two-pass result with its native reference first and prints
   `GATE PASS` or `GATE FAIL`. A run whose gate fails yields no speed number.
2. Bounds are not tuning knobs. `ROUND`, `SLACK` and `BOUND_UP` in the head kernel, and the widening constants in
   `tpc/bounds.py` and `tpc/indexer/certificates.py`, are not loosened to improve pruning. A change to a bound needs
   its derivation in `docs/METHOD.md`, an enclosure test, and a passing adversarial suite.
3. No silent truncation. A candidate list is never cut to a fixed size. A row that cannot be certified falls back
   to the full native scan, and the fallback is counted and reported.
4. Comparisons stay strict. A bound never settles a tie. Tied candidates are scored natively and the lower id wins.
5. The native scorer is pinned. Say which one a result is exact against, and do not swap it to make numbers agree.
   In a vLLM verify run the count of tokens that differ from vLLM's own head is a reported number. The gate is the
   comparison of every row with the kernel's own full scan (`prune=False`), which is the kernel's pinned scorer: one
   differing row, or a row that was not compared, is never a pass. The replay of the differing tokens against the
   tree of `tpc/arith.py` is a reported number too (decided on 2026-12-31; before that it was the gate).
6. Every number has a record. A number in the README, in `docs/RESULTS.md` or in the worklog comes from a line in
   `results/*.jsonl` and is quoted with its run id, or it is marked as cited from someone else.
7. Results are append-only. A line in `results/*.jsonl` is never edited or deleted.
8. Label the data: synthetic or captured, in the record and wherever the number is quoted.
9. One GPU job at a time. Timed runs take a file lock (`/tmp/tpc-gpu0.lock`, or `TPC_GPU_LOCK`). No installs,
   downloads or test runs beside a timed run: they distort it.
10. Mains power. Nothing is timed on a laptop that runs on battery, because the GPU is throttled. Every record
    carries `ac_online_min` and `on_battery_samples`; a timed record with `ac_online_min = 0` is not evidence, and
    `tpc.e2e.run` marks such a run invalid. Runs that only count and compare are not affected.
11. Clocks. Runs are unpinned by default, and each record carries the clock it ran at. `--clock MHZ` pins the
    graphics clock with `sudo -n nvidia-smi -i 0 -lgc MHZ,MHZ` and releases it afterwards, which needs passwordless
    sudo for `nvidia-smi`. After a pinned run that was killed, release it by hand: `sudo nvidia-smi -rgc`.
12. Weights are never changed. The low-bit copy is extra data. Model weights, KV caches and attention itself stay
    as the model defines them.
13. The vLLM plugin patches internal methods of vLLM 0.35.0 and refuses to start on any other version. Porting it
    means re-reading those methods, not relaxing the check.
14. Cloud runs cost money. Say what a run is expected to take before starting it, start long ones with
    `modal run --detach`, and never upload `cache/` or `results/raw/`.
15. The worklog. A measurement session ends with a dated entry in `worklog.md`: what ran, the key number with its
    run id, and what it means. Failed attempts stay in.

Three things about timing on a workstation that are easy to miss:

- A suspend with a job on the GPU can crash the NVIDIA driver. Every benchmark that takes the GPU lock also holds a
  lid and sleep inhibitor (`awake` in `tpc/bench/common.py`). Wrap any other long GPU job in
  `systemd-inhibit --what=handle-lid-switch:sleep`.
- Under a power cap each implementation settles at its own clock. Compare at equal clocks with `--clock`, or report
  the clocks.
- On driver 580.196.07, NVML's energy counter grows with every read: read 10 times a second it reported 1.41× the
  sampled power (`powercheck-20261229-161606-dd994d`). Energy here is sampled power times time, and the counter is
  read twice per window at most (`tpc.bench.power_check`).

## Adding an application

The four applications took these steps in this order. Stop at the first one that fails.

1. Pin the native scorer: data types, order of operations, tie rule, masks. Write it as a full scan.
2. Derive the bound, including every rounding step, and put the derivation in `docs/METHOD.md`.
3. Build the search on `tpc/select.py`. Write a new selection rule only if the existing two cannot express it.
4. Test. The interval encloses the native score. The search equals the full scan for ties, near-ties, zero and
   extreme values, k = 1, k = N, k > N, masks and non-finite inputs. A variant with the error norms removed is
   caught.
5. A pruning study on synthetic tensors, then on captured ones. Report the share that still needs a native score at
   p50 and p95, and the fallback rate.
6. Only then a kernel, with its own correctness gate and adversarial suite, timed against the best native path.
7. Only then integration into a serving engine, measured end to end.

## Where things are

```
README.md  how-to-repro.md  CONTRIBUTING.md  worklog.md  pyproject.toml  requirements.lock
docs/RESULTS.md            every result in full, with run ids
docs/METHOD.md             the certificate, the two selection rules, numeric care, what "exact" means
docs/PRIOR_ART.md          earlier work; the method is not new
docs/QWEN_VS_DEEPSEEK.md   why the two published indexers are not equally good targets
docs/ROADMAP.md            open work, in order, with stopping rules
tpc/arith.py               pinned native arithmetic: exact products, fixed tree sum, one rounding, the tie rule
tpc/quantize.py            low-bit copy with error norms that are rounded up
tpc/bounds.py              certified intervals for linear scores
tpc/select.py              exact top-k from intervals: `seeded` and `interval`, masks, fallbacks, counts
tpc/linear.py              LinearIndex: exact top-k of x @ W.T (output head, retrieval)
tpc/spec.py                greedy speculative verification on top of LinearIndex
tpc/retrieval.py           embedding search on top of LinearIndex, synthetic corpus
tpc/rotated.py             PyTorch reference: certified search with a rotated first pass and unequal bits per group
tpc/indexer/reference.py   native indexer scorer; presets for the Qwen-like and DeepSeek-like shapes
tpc/indexer/certificates.py  three bounds: independent, joint over subsets, joint over active heads
tpc/indexer/search.py      IndexerIndex, the four configurations, synthetic tensors
tpc/indexer/turned.py      the same search with a rotated first pass and an own number of bits per group
tpc/head/kernel.py         the Triton output head (INT4 first pass, BF16 second pass)
tpc/head/turned.py         the same kernel with a rotated first pass that stores the leading groups only
tpc/head/plugin/           vLLM 0.35.0 plugin (TPC_HEAD=1)
tpc/head/step_timer/       in-server step timer plugin (TPC_STEP_TIMER=<file>)
tpc/bench/common.py        run ids, append-only records, GPU lock, sleep inhibitor, clock pin, monitor, CUDA-graph timing
tpc/bench/states.py        captures hidden states and head weights from a model (output in cache/, git-ignored)
tpc/bench/head_check.py    correctness gate of the Triton head
tpc/bench/head_adversarial.py  adversarial suite for the Triton head
tpc/bench/head.py          head latency
tpc/bench/head_bits.py     work study: could the head's first pass read less? (work counts; only `turn` is timed)
tpc/bench/head_sets.py     the head on states from several kinds of text: gate, work, and tokens 4-bit heads change (counts, no time)
tpc/bench/head_ladder.py   work study of levels between the first pass and the BF16 rows; `stages` times the existing kernel's stages
tpc/bench/int4_gptq.py     a calibrated INT4 copy of a head, the baseline for the approximate INT4 arm
tpc/bench/spec.py          speculative verification: step time and seed study
tpc/bench/indexer.py       indexer pruning study (synthetic, or --capture for captured tensors)
tpc/bench/indexer_capture.py  records the queries and keys a model's indexers score; runs in .venv-qsa and only observes
tpc/bench/indexer_turned.py   work study on captured indexer tensors: plain first pass, spectrum, rotated first pass
tpc/bench/retrieval.py     retrieval: pruning study and kernel time
tpc/bench/rotation.py      work study of a rotated first pass with unequal bits (PyTorch, no time)
tpc/bench/turned.py        gate, work and time of the kernel with a rotated first pass
tpc/bench/embeddings.py    embeds a public set of question and passage pairs (the small retrieval corpus)
tpc/bench/embed_beir.py    embeds a public retrieval set in the BEIR layout (the large retrieval corpus)
tpc/bench/faiss_cmp.py     retrieval against FAISS's exact GPU search: whose answer, time and energy as blocking calls
tpc/bench/faiss_child.py   the FAISS side of that comparison; runs in .venv-faiss and imports nothing from tpc
tpc/bench/power_check.py   sampled GPU power against the GPU's energy counter
tpc/bench/energy.py        joules per token and per correct answer, from recorded runs (no GPU)
tpc/bench/suite.py         one entry point for a short run of all of it, on any machine
tpc/e2e/                   starts and stops vLLM, streaming client (TTFT, TPOT), runs with the different heads, answer
                           scoring, replay of the tokens that differed from vLLM's head
cloud/modal_app.py         the suite on a Modal GPU
cloud/modal_jobs.py        single jobs on Modal: retrieval, the rotated kernel, speculative decoding, FAISS, the indexer capture
cloud/runpod_bootstrap.sh  the suite on a rented pod (not run yet)
traces/                    the request traces and the scripts that rebuild them byte for byte (traces/README.md)
tests/                     pytest. CPU by default; tests marked `gpu` skip without CUDA
results/                   append-only JSONL records (results/README.md)
cache/                     captured tensors. Git-ignored, never uploaded
```

The code and the records say `turned` where the documents say "rotated first pass": the bound holds for any matrix,
and the names in the records are kept as they were written.

## Result records

Every record carries `run_id`, `kind`, `git_sha`, `platform`, `gpu_name`, `driver`, the library versions and a
`timestamp`. `results/README.md` lists the files and the fields to read before trusting a number. A benchmark that
writes a new kind of record gets a row there and, if it prints a table, a `report` sub-command that prints a recorded
run again without a GPU.

## Environment variables

| Variable | Read by | Meaning |
|---|---|---|
| `TPC_RESULTS` | every benchmark | Directory of the result files (default `results/`). Point it at `results/cloud/<job>` to print a cloud run, or at a scratch directory for a trial run that should leave no record |
| `TPC_GPU_LOCK` | every timed run | The lock file (default `/tmp/tpc-gpu0.lock`) |
| `TPC_PLATFORM`, `TPC_GIT_SHA` | every record | The `platform` field (default `local`), and the commit id where there is no `.git` (the cloud wrappers set both) |
| `TPC_HEAD`, `TPC_HEAD_INT4`, `TPC_HEAD_VERIFY`, `TPC_HEAD_STATS`, `TPC_STEP_TIMER` | the vLLM plugins | Set by `tpc.e2e.run` for each server it starts; `tpc/head/plugin/` documents them |
