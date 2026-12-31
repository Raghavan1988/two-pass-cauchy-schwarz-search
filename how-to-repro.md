# How to reproduce the results

## Synopsis

The repository makes two claims about a two-pass search. A 4-bit first pass with a certified error bound, followed
by a native second pass over the few candidates the bound could not rule out, returns the same ids as a full native
scan. And it does so in less time. Every number behind the two claims is a record in `results/`, and this guide
gives three ways to check the records. Pick the one that fits the hardware you have.

| Path | You need | Shortest check, after the setup of its section | Takes | What it settles |
|---|---|---|---|---|
| [A. No GPU](#a-no-gpu) | Linux or a Mac, Python 3.12 and [uv](https://docs.astral.sh/uv/) | `pytest -q`, then `report --run <id>` for any result | 5 minutes | The bounds and the search pass their tests on a CPU, and the published tables agree with the records |
| [B. Your own NVIDIA GPU](#b-your-own-nvidia-gpu) | Linux, a driver of the 580 series or newer, 16 GB of GPU memory | `python -m tpc.bench.suite --tier smoke --model Qwen/Qwen3-0.6B --e2e` | 5 minutes; about 1.5 hours for every command of B2 to B10 without the long serving series, which add about 5.5 hours | Every gate passes on your GPU, and each recorded number is measured again |
| [C. A rented GPU on Modal](#c-a-rented-gpu-on-modal) | A [Modal](https://modal.com) account. Any machine will do, a Mac included | `modal run cloud/modal_app.py --e2e` | 10 minutes; about 1.5 hours of step time for the six larger jobs | The same on data-centre GPUs, and the one capture that needs more than 110 GiB of GPU memory |

The results, and the section that reproduces each:

| Result | Recorded | Section |
|---|---|---|
| Output head, the kernel alone | 435.7 µs against 1,466.6 µs for the BF16 head at batch 1 (`headbench-20261228-203958-9f3284`) | [B3](#b3-the-output-head) |
| Output head inside vLLM | Time per output token 5.6% lower (`e2e-20261228-222154-96cd00`). 4 of 292,727 tokens differ from vLLM's own head, and each is the pinned scorer's token (`e2e-20261228-224151-2df282`) | [B5](#b5-the-output-head-inside-vllm) |
| Speculative decoding inside vLLM | Time per output token 4.8% lower on the laptop (`e2e-20261229-135320-5a282e`), 5.7% lower on an L40S (`e2e-20261229-221927-13e4c5`) | [B6](#b6-speculative-decoding-inside-vllm), `spec` in [C3](#c3-the-larger-jobs) |
| Embedding search over 1,048,576 passages | 3.5 times faster than FAISS's exact GPU search at batch 1 and 5.4 times at batch 16; with a rotated first pass 8.0 and 11.1 times (`faiss-20261229-162405-4a6156`). On 28 of 1,024 queries the pinned BF16 scorer, and so the two-pass search, returns a passage that scores slightly below the best one; FAISS does not | [B7](#b7-embedding-search), `retrieval` and `faiss` in [C3](#c3-the-larger-jobs) |
| Sparse-attention indexer | Counts of work on tensors captured from Qwen4-35B-A3B; no kernel and no time (`indexerturned-20261229-195955-4bbdbd`) | [C3](#c3-the-larger-jobs), [B9](#b9-the-sparse-attention-indexer) |
| Where the method loses | A rotated first pass on the output head and on a small corpus, unstructured embeddings, a first pass below 4 bits | [B7](#b7-embedding-search), [B10](#b10-the-negative-results-on-the-output-head) |

Three things to know before you compare a number.

- The gate comes first. A benchmark compares its answer with a full native scan and prints `GATE PASS` or
  `GATE FAIL` before it times anything. A pass is the same on every machine.
- Times are not the same on every machine. Compare the ratio to the baseline of the same run, not the
  microseconds: see [How close should your numbers be?](#how-close-should-your-numbers-be)
- Paths A and B need no account and no token, and no required step needs root.

Paths A and B were followed from a fresh clone on 2026-12-30, and the short run of path C was made the same day.
[The last section](#what-was-checked-for-this-guide) lists what was run, with run ids and durations.

## Before you start

```bash
git clone https://github.com/Raghavan1988/two-pass-cauchy-schwarz-search
cd two-pass-cauchy-schwarz-search
```

Three conventions hold for every command in this guide.

1. Commands run from the repository root, as `python -m <module>`.
2. A benchmark prints `GATE PASS` or `GATE FAIL` before it times anything. A run whose gate fails yields no speed
   number.
3. A run appends its records to a file in `results/` under a new run id, which it prints. `report --run <id>`
   prints a recorded run again. Without `--run` it prints the latest run of its file, so after a run of your own
   that is yours. [results/README.md](results/README.md) describes every file and field.

### On a Mac

Paths A and C can be followed from a Mac. Path B cannot.

- Path A: in A1, install torch with `uv pip install --python .venv-cpu/bin/python torch==2.14.0`, without the
  `--index-url` option. The index named there has no macOS build of torch 2.14.0. The default index has one for
  Apple silicon with macOS 14 or newer, and none for an Intel Mac.
- Path C: no change. The Mac runs only the Modal client, and the measurements run in Linux containers on NVIDIA
  GPUs.
- Path B: the kernels are written in Triton, which has builds for Linux only, and they have run on NVIDIA GPUs
  only. `requirements.lock` cannot be installed on macOS. Measuring on a Mac's own GPU would mean writing the
  kernel again for that GPU, with a gate of its own; whether the method is faster there has not been measured.

None of this was run on a Mac. The statements come from the package index (a dry run of the installer for macOS on
2026-12-30) and from reading the code.

## A. No GPU

### A1. Run the tests

```bash
uv venv --python 3.12 .venv-cpu
uv pip install --python .venv-cpu/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.14.0
uv pip install --python .venv-cpu/bin/python numpy==2.3.5 pytest==9.2.0
.venv-cpu/bin/python -m pytest -q
```

Expected: `816 passed, 41 skipped` after about 35 seconds. The skipped tests need a CUDA GPU or the `transformers`
package, which this small environment (0.8 GB) leaves out. The tests check that every bound encloses the native
score, that the search returns the ids of the full scan (ties, masks, zero and non-finite inputs, k = 1 to k > N),
and that a variant with a term of the bound removed is caught.

### A2. Print a recorded run

```bash
.venv-cpu/bin/python -m tpc.bench.head report --run headbench-20261228-203958-9f3284
```

```
headbench-20261228-203958-9f3284  NVIDIA GeForce RTX 4090 Laptop GPU (local)  head 151936 x 2560  Qwen/Qwen3-4B, ...
first pass reads 0.205 GB, the BF16 head 0.778 GB
 M impl           us/call     range over rounds   vs bf16     saved   per call p50 / p95 / p99 (us)   same token
 1 bf16            1466.6      [1465.7, 1467.6]     1.00x      0.0    1482.8 /  1484.8 /  1485.7   50/50
 1 two-pass         435.7        [434.7, 435.8]     3.37x   1031.0     428.0 /   474.1 /   486.4   50/50
 1 marlin-fp8       717.4        [717.2, 718.1]     2.04x    749.2     719.6 /   721.9 /   723.9   50/50
 1 marlin-int4      386.7        [386.6, 387.0]     3.79x   1080.0     390.1 /   392.2 /   393.4   50/50
 ...
```

That is the first row of the README's table: 435.7 µs for the two-pass head against 1,466.6 µs for the BF16 head at
batch 1. `marlin-fp8` and `marlin-int4` are approximate heads, shown for comparison; the last column counts the rows
on which a head returned the BF16 head's token.

### A3. The record behind each result

Each line prints one run. A run made on Modal lives under `results/cloud/<job>/`, and `TPC_RESULTS` points the
command at that directory.

```bash
P=.venv-cpu/bin/python

# Output head, kernel alone: the headline run, and the same with the GPU clock pinned at 660 MHz
$P -m tpc.bench.head report --run headbench-20261228-203958-9f3284
$P -m tpc.bench.head report --run headbench-20261228-210019-e4d831

# Output head inside vLLM: latency on held-out prompts, differing tokens and accuracy, three runs per head, SVAMP
$P -m tpc.e2e.run report --series e2e-20261228-222154-96cd00
$P -m tpc.e2e.run report --series e2e-20261228-224151-2df282
$P -m tpc.e2e.run report --series e2e-20261229-103726-06a727
$P -m tpc.e2e.run report --series e2e-20261229-090746-fc9bd7

# Speculative decoding: the verification step alone, then inside vLLM on the laptop and on an L40S
$P -m tpc.bench.spec report --run spec-20261228-205404-89d68c
$P -m tpc.e2e.run report --series e2e-20261229-135320-5a282e
TPC_RESULTS=results/cloud/modal-spec-l40s-20261229-141750 $P -m tpc.e2e.run report --series e2e-20261229-221927-13e4c5

# Embedding search over 1,048,576 passages: plain and rotated first pass on an L40S, the same on the laptop
TPC_RESULTS=results/cloud/modal-retrieval-l40s-20261229-125416 $P -m tpc.bench.retrieval report --run retrieval-20261229-210839-7a8d40
TPC_RESULTS=results/cloud/modal-turned-l40s-20261229-140443 $P -m tpc.bench.turned report --run turned-20261229-220921-66300d
$P -m tpc.bench.turned report --run turned-20261229-160612-8c934b

# The same search against FAISS: laptop, then L40S
$P -m tpc.bench.faiss_cmp report --run faiss-20261229-162405-4a6156
TPC_RESULTS=results/cloud/modal-faiss-l40s-20261229-170931 $P -m tpc.bench.faiss_cmp report --run faiss-20261230-011721-bcda40

# Energy per output token, from the recorded serving runs; and the check of the power reading it rests on
$P -m tpc.bench.energy report
$P -m tpc.bench.power_check report --run powercheck-20261229-161606-dd994d

# Sparse-attention indexer: tensors captured from Qwen4-35B-A3B, then the synthetic study
$P -m tpc.bench.indexer_turned report --run indexerturned-20261229-195955-4bbdbd
$P -m tpc.bench.indexer report --run indexer-20261228-205238-e754ec

# Where the method loses: unstructured synthetic embeddings, a rotated first pass on the output head and on a
# small corpus, and a first pass below 4 bits
$P -m tpc.bench.retrieval report --run retrieval-20261228-205643-273860
$P -m tpc.bench.turned report --run turned-20261229-152145-5f3dcd
$P -m tpc.bench.turned report --run turned-20261229-160004-41563e
$P -m tpc.bench.head_bits report --run headbits-20261228-221113-fa3bdf
```

The gates of the head have one short record each and no `report`:

```bash
grep headcheck-20261228-203950-b1c599 results/head_check.jsonl | $P -m json.tool
grep headadv-20261228-205029-92a38d results/head_adversarial.jsonl | $P -m json.tool
```

A printout shows that the tables agree with the records. It does not show that the records are right: for that,
measure again with path B or C.

### A4. Optional checks on the CPU

The request traces rebuild byte for byte from the public data sets. The commands are in the docstrings of
`traces/build_heldout.py` and `traces/build_svamp.py`: a download with the `hf` tool of the `huggingface_hub`
package, the build script, and `cmp` against the committed file. [traces/README.md](traces/README.md) has the file
hashes.

The synthetic indexer study needs no GPU:

```bash
.venv-cpu/bin/python -m tpc.bench.indexer run --device cpu      # 5 minutes on the laptop's CPU
```

Every line must say `exact 16/16`, and the run ends with `GATE PASS` (`indexer-20261230-145750-d030f2`). B9 says
what the figures mean.

## B. Your own NVIDIA GPU

### B1. What you need

| | |
|---|---|
| System | Linux on x86-64. Tested on Ubuntu 22.04 |
| Driver | NVIDIA 580 series or newer: torch 2.14.0 is a CUDA 13 build. `nvidia-smi` prints the version. Tested with 580.196.07 and 620.70.10 |
| GPU memory | 16 GB ran everything in this section. The short run of B2 serves Qwen3-0.6B and needs less |
| Disk | About 30 GB for everything in this section: the environment 10 GB, Qwen3-4B 8 GB, Qwen3-0.6B 1.5 GB, the embedding model and corpus 1.2 GB, the built embeddings 5 GB, the FAISS environment 1.6 GB, captured states and other tensors 1.3 GB. The short run of B2 needs the environment and Qwen3-0.6B only |
| Tools | [uv](https://docs.astral.sh/uv/), git, and a C compiler (`build-essential`): Triton compiles a small launcher on first use |
| Accounts | None. Every model and data set is public, and the downloads were checked without a Hugging Face token |
| Power | On a laptop, mains power. A GPU on battery is throttled; the benchmarks warn, and a timed serving run on battery is marked invalid |

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.lock
source .venv/bin/activate
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line should print `2.14.0+cu130 True` and the name of your GPU. `requirements.lock` is the only tested
environment: 210 packages at exact versions, among them torch 2.14.0, triton 3.8.0, vLLM 0.35.0 and
transformers 5.25.1.

### B2. A short run of every path

```bash
python -m tpc.bench.suite --tier smoke --model Qwen/Qwen3-0.6B --e2e
```

Eleven steps: the test suite, the head's gate and a short timing on a synthetic head, hidden states captured from
Qwen3-0.6B, the gate, the adversarial suite and a short timing on them, the speculative step, the synthetic indexer
and retrieval studies, and vLLM serving 16 requests with and without the two-pass head. Each step prints
`=== <step>: ok in <n> s`, and the last line reads `suite-<id>: all steps passed`. On the laptop it took 304 s from a
fresh clone, where the kernels are compiled for the first time, and 235 s after that (`suite-20261230-153116-3ab021`,
`suite-20261230-135411-60a3e6`). The suite stops timing anything that rests on a failed gate. Without `--e2e` the
vLLM step is left out, as in the README's short form.

This run shows that the code works on your GPU. Its timings are one short round per setting, so they are
indications only. The numbers in the README come from the single commands below.

### B3. The output head

```bash
python -m tpc.bench.states --model Qwen/Qwen3-4B --out cache/states_qwen3-4b.pt     # 40 s, after an 8 GB download
python -m tpc.bench.head_check --cache cache/states_qwen3-4b.pt                     # 24 s   the gate
python -m tpc.bench.head_adversarial --cache cache/states_qwen3-4b.pt               # 55 s   the adversarial suite
python -m tpc.bench.head run --cache cache/states_qwen3-4b.pt                       # 326 s  the timing
```

The times here and in the sections below are those of the laptop on 2026-12-30, from the check described in
[the last section](#what-was-checked-for-this-guide). What each command should print, and the record to compare with:

| Command | Expect | Recorded |
|---|---|---|
| `states` | Qwen3-4B answers 64 questions of the fixed trace; its final hidden states (14,386 on the laptop) and its head (151,936 × 2,560, BF16) go to `cache/`, which is git-ignored | |
| `head_check` | `prune errors 0, invalid ids 0` and `GATE PASS`: on every captured state the two-pass head returns the token of its own full native scan | `headcheck-20261228-203950-b1c599` |
| `head_adversarial` | A last line with `"prune_errors": 0` and `"mutants_survived": []`, then `GATE PASS`. The suite attacks the bound on 191,161 rows, runs every one of them unpruned as well, and each of seven deliberately broken variants of the bound must be caught. It takes 80 s now | `headadv-20261230-225835-0b938a` |
| `head run` | A table like the one in A2, with `GATE PASS` for every batch size. On the laptop the two-pass head takes 436 to 534 µs and the BF16 head 1,421 to 1,485 µs: 2.8 to 3.4 times faster, with the same token on every row. The approximate INT4 head is faster still, 387 to 471 µs, and returns another token on some rows (17 of 800 at batch 16) | `headbench-20261228-203958-9f3284` |

`python -m tpc.bench.head run --cache cache/states_qwen3-4b.pt --m 1,4,8,16,17,32,33,48,49,64,128` takes the head to
larger batches (15 minutes). On the laptop the lead falls to 1.95× at batch 32, 1.30× at 48, 1.00× at 64 and 0.56×
at 128, with steps in the time at 17, 33 and 49 rows (`headbench-20261230-225836-459f29`).

`python -m tpc.bench.head run --cache cache/states_qwen3-4b.pt --clock 660` repeats the timing with the graphics
clock pinned, which is the fair comparison on a GPU that sits at its power cap (`headbench-20261228-210019-e4d831`).
It needs passwordless `sudo` for `nvidia-smi`, and 660 MHz is a value for the laptop used here; pick one that both
implementations can hold on your GPU.

### B4. The speculative verification step

```bash
python -m tpc.bench.spec run --cache cache/states_qwen3-4b.pt
```

It takes 2 minutes. Expect `GATE PASS` for 1, 3, 5 and 7 draft tokens, and a verification step of 451 to 471 µs
against 1,407 to 1,441 µs for the BF16 head on the laptop (3.0 to 3.1 times faster; `spec-20261228-205404-89d68c`).
The second table shows that a right draft token is no better as a pruning seed than the first pass's own leader
(7.7 against 7.8 vocabulary rows that need a native score), and that a wrong draft is far worse.

### B5. The output head inside vLLM

```bash
python -m tpc.e2e.run run --model Qwen/Qwen3-4B --verify          # 5 minutes
```

This serves 64 requests of the fixed trace once as a verify run, in which vLLM's own head and the unpruned kernel
are computed next to the two-pass head and every token is compared, and then twice with vLLM's own head (`stock`)
and twice with the two-pass head, each time with a fresh server. The verify run comes first since 2026-12-30: if
its gate does not pass, the command stops with `no timed run was started`. Expect lines like these (laptop,
`e2e-20261230-141321-8aa4fa`, recorded when the verify run still came last and had no full-kernel comparison; a
run of today adds `pruned against the full kernel (same state, weights and batch): 0 of N rows differ`):

```
arm               runs  TTFT p50  TTFT p95  TPOT p50  TPOT p95  step ms   tok/s  KV tokens   tokens from the arm's head
stock                2      63.5     105.4    17.225    17.394   16.966     431      31744
two-pass             2      56.0      94.2    16.242    16.439   15.991     457      30208   every token (28886 head rows, 28830 tokens), 0 steps fell back
two-pass against stock: TPOT p50 -5.7%, TPOT p95 -5.5%, TTFT p50 -11.8%, decode step -5.8%, tokens/s +6.0%
verify run (two-pass): 1 of 14450 compared tokens differ from vLLM's own head (0.0069%)
  check B, the gate (e2egate-20261230-141831-f09252): GATE PASS: the head equals the pinned native scorer in 1 of 1 replayed cases; all 1 differing tokens were saved
```

Two things in this output need a word.

- The count of tokens that differ from vLLM's head is a number, not a gate, and it is not always zero. vLLM's
  matmul adds the same products in another order, so a score next to a rounding midpoint can round the other way.
  The gate is the line `pruning changed the kernel's token in 0 of N rows`: on every row the two-pass head must
  return what the same kernel returns without pruning. Every differing token is also scored again on the CPU with
  the tree arithmetic of `tpc/arith.py`, and the output says in how many of them the head returned that scorer's
  token. That part needs `cache/states_qwen3-4b.pt` from B3 and is a number, like the count against vLLM.
- Until 2026-12-31 the tree replay was the gate, and the example above is from that time. It failed once without
  a pruning error: the kernel's full scan and the tree add the same products in different orders, and at a rounding
  midpoint they can pick different tokens. In `e2e-20261231-004912-7cd35f` one token of 292,602 was the kernel's
  and not the tree's, the gate printed `GATE FAIL: the head equals the pinned native scorer in 2 of 3 replayed
  cases`, and the series stopped. The gate was then moved to the full-kernel comparison, under which that run
  passes (`e2egate-20261231-064731-4cb7bf`). [docs/RESULTS.md](docs/RESULTS.md), section 7, has the row.
- TPOT (time per output token) is what a head can change. TTFT is mostly prompt processing and varies from run to
  run. The answer accuracy of this short series means little, because more than half of the answers are cut off at
  256 tokens.

The recorded series, each with the arguments that follow `python -m tpc.e2e.run run --model Qwen/Qwen3-4B` and the
time it took on the laptop:

| Series | Arguments | Time | What it is |
|---|---|---|---|
| `e2e-20261228-210622-0b84a9` | `--verify` | 6 min | The first series, on the trace used during development |
| `e2e-20261228-222154-96cd00` | `--trace traces/gsm8k_heldout.jsonl --requests 128 --rounds 3 --arms stock,two-pass,marlin-int4,bf16-direct --verify` | 20 min | Latency on held-out prompts, four heads: the −5.6% of the README |
| `e2e-20261228-224151-2df282` | `--trace traces/gsm8k_heldout.jsonl --requests 1119 --max-tokens 512 --arms stock --verify-arms two-pass,marlin-int4` | 47 min | All 1,119 held-out questions: accuracy, and the 4 of 292,727 tokens that differ |
| `e2e-20261229-103726-06a727` | `--trace traces/gsm8k_heldout.jsonl --requests 1119 --max-tokens 512 --rounds 3 --arms stock,two-pass,marlin-int4,marlin-int4-gptq` | 107 min for 10 of 12 runs | Three runs per head, with a calibrated INT4 head. A crash of the laptop cut it short |
| `e2e-20261229-125942-6dd267` | `--trace traces/gsm8k_heldout.jsonl --requests 1119 --max-tokens 512 --rounds 1 --arms stock,two-pass` | 22 min | The two runs the crash had cost |
| `e2e-20261229-090746-fc9bd7` | `--trace traces/svamp_1000.jsonl --requests 1000 --max-tokens 512 --rounds 3 --arms stock,two-pass,marlin-int4,marlin-int4-gptq --verify-arms two-pass,marlin-int4,marlin-int4-gptq` | 90 min | The same on SVAMP |
| `e2e-20261230-233921-78cee4` | `--trace traces/gsm8k_heldout.jsonl --requests 128 --rounds 3 --arms stock,two-pass,marlin-int4-gptq,bf16-direct --verify` | 20 min | The held-out latency series again from a committed revision, with the calibrated INT4 head: −5.6%, and INT4 0.5% faster |
| `e2e-20261231-004912-7cd35f` | `--trace traces/gsm8k_heldout.jsonl --requests 1119 --max-tokens 512 --rounds 3 --arms stock,two-pass,marlin-int4-gptq --verify-arms two-pass,marlin-int4-gptq` | 26 min, two verify runs only | The accuracy series again. Its gate failed on 1 of 292,602 tokens, so no timed run was made |
| `e2e-20261231-114218-ac6f10` | The same arguments | 124 min | The accuracy series from a committed revision, after the gate was redefined. Gate passed; two-pass −5.7%, calibrated INT4 −6.1% |

The `marlin-int4-gptq` arm serves a calibrated 4-bit copy of the head, which has to be built first:
`python -m tpc.bench.int4_gptq --cache cache/states_qwen3-4b.pt --out cache/head_int4_gptq_qwen3-4b.pt`. That takes
6 s, and it prints how often the copy returns the BF16 head's token on states of other questions: 7,180 of 7,224
with calibration and 7,106 with plain rounding (`int4gptq-20261229-090331-b0cc71`).

The shorter series in `results/e2e.jsonl`, in the same form:

| Series | Arguments | What it is |
|---|---|---|
| `e2e-20261230-141321-8aa4fa`, `e2e-20261230-154547-df1a0f` | `--verify` | The first series again on 2026-12-30: the example above, and once more from a fresh clone |
| `e2e-20261228-235330-9b5f50` | none | The first series without its verify run, started by mistake |
| `e2e-20261229-090506-d1cdab` | `--requests 32 --rounds 1 --arms marlin-int4-gptq --verify-arms marlin-int4-gptq,marlin-int4` | A trial of the calibrated INT4 arm |
| `e2e-20261229-134716-7bd568` | `--requests 16 --rounds 1 --arms stock`, and `--serve-args` as in B6 | A trial of vLLM with a draft model |
| `e2e-20261229-135120-82483a` | `--requests 16 --rounds 1 --arms two-pass --verify`, and `--serve-args` as in B6 | The same trial with the two-pass head |

The suite's vLLM step is `python -m tpc.e2e.run run --model Qwen/Qwen3-0.6B --verify --cache
cache/states_qwen3-0.6b_smoke.pt --requests 16 --concurrency 4 --rounds 1 --max-tokens 64`. It recorded
`e2e-20261228-211639-c56332`, `e2e-20261230-135655-21fdfe` and `e2e-20261230-153412-2de3b9` on the laptop, and
`e2e-20261229-052710-406962`, `e2e-20261229-162713-30005b` and `e2e-20261230-224449-bc5bc9` on an L4 at Modal.

### B6. Speculative decoding inside vLLM

```bash
python -m tpc.e2e.run run --model Qwen/Qwen3-4B --trace traces/gsm8k_heldout.jsonl --requests 512 --max-tokens 512 \
    --rounds 3 --arms stock,two-pass-target,two-pass-draft,two-pass --verify-arms two-pass,two-pass-target \
    --serve-args '--speculative-config {"method":"draft_model","model":"Qwen/Qwen3-0.6B","num_speculative_tokens":3}'
```

This took 50 minutes on the laptop with four arms (38 with three). Qwen3-0.6B drafts three tokens and Qwen3-4B
verifies them. `two-pass-target` puts the two-pass head on the verifying model only, `two-pass-draft` on the draft
model only, and `two-pass` on both. A fifth arm, `marlin-int4-draft`, puts vLLM's approximate INT4 head on the
draft model only.

| | vLLM's heads | `two-pass-target` | `two-pass` | Tokens that differ in the verify runs | Series |
|---|---|---|---|---|---|
| Laptop, TPOT p50 | 9.713 ms | 9.532 ms (−1.9%) | 9.250 ms (−4.8%) | 2 of 156,008 and 1 of 156,492, both gates passed | `e2e-20261229-135320-5a282e` |
| L40S, TPOT p50 | 6.571 ms | 6.430 ms (−2.2%) | 6.197 ms (−5.7%) | 5 of 156,560 and 2 of 155,836, both gates passed | `e2e-20261229-221927-13e4c5` |

| Laptop, with the draft-only arm | 9.690 ms | 9.536 ms (−1.6%) | 9.214 ms (−4.9%) | 1 of 156,492 and 1 of 155,904, both gates passed | `e2e-20261230-235913-f18b4e` |
| L40S, with the draft-only arm | 6.574 ms | 6.432 ms (−2.2%) | 6.201 ms (−5.7%) | 2 of 156,084 and 2 of 155,660, both gates passed | `e2e-20261231-065642-5d3d49` |

The draft-only arm alone gave −3.1% on the laptop (9.386 ms) and −3.7% on the L40S (6.330 ms), and the laptop
series counted 2.40 of 3 draft tokens accepted per verification. With `--arms stock,two-pass-draft,marlin-int4-draft
--verify-arms marlin-int4-draft` (34 minutes, `e2e-20261231-012911-468eaf`) the approximate draft head was as fast
as the two-pass one (−3.1% against −3.2%, runs overlap) and 3,924 of its 119,832 draft tokens differed from vLLM's.

With a draft model the head also scores the positions of rejected draft tokens, so the report shows more head rows
than generated tokens. The L40S series is the `spec` job of [C3](#c3-the-larger-jobs).

### B7. Embedding search

The retrieval runs need embeddings of a public corpus. Building them takes one package that is not in the lock,
`pyarrow`, to read the data sets' parquet files:

```bash
uv pip install --python .venv/bin/python pyarrow==27.0.0
python -m tpc.bench.embed_beir --out cache/emb_beir_nq_1048576 --rows 1048576       # 18 minutes on the laptop, 10 on an L40S
```

This embeds 1,048,576 passages and 3,452 questions of BEIR Natural Questions (`BeIR/nq`) with
`sentence-transformers/all-mpnet-base-v2`. Of the questions, 1,024 are searched and the other 2,428 are used only to
fit a rotation. The directory gets `corpus.pt` and `queries.pt` in FP32, and `states.pt` with the same embeddings in
BF16: 4.8 GB in all, after downloads of 0.8 GB (the corpus) and 0.4 GB (the model). The last line printed is a
summary that ends in `"nearest_is_labelled": 471`. On a 16 GB GPU PyTorch also prints two `memory allocation failed
with OOM` warnings. They are not errors: the allocation is tried again after cached memory is freed.

```bash
E=cache/emb_beir_nq_1048576
python -m tpc.bench.retrieval run --corpus $E/corpus.pt --queries $E/queries.pt --bits 3,4 --k 1,10,100 \
    --work-queries 256 --no-kernel                                                  # 261 s  how much is pruned
python -m tpc.bench.retrieval run --corpus $E/corpus.pt --queries $E/queries.pt --bits 4 --k 1 --work-queries 8 \
    --block-n 256 --kernel-m 1,16                                                   # 58 s   kernel time, top-1
python -m tpc.bench.turned run --cache $E/states.pt --block-n 256 --stored 1,2,3,4 --fit both      # 566 s  rotated first pass
```

What each command should print, with the record of the same command on the laptop and on an L40S:

| Command | Expect | Laptop | L40S |
|---|---|---|---|
| Pruning study | `exact 256/256` on every line, 0.0% fallback and `GATE PASS`. With 4 bits and the `seeded` rule, 0.001% of the passages still need a native score for the top-1 (0.003% at p95), 0.010% for the top-10 and 0.121% for the top-100 | `retrieval-20261230-150347-c52088` | `retrieval-20261229-210423-9ec623` |
| Kernel time | `GATE PASS` at both batch sizes, then the two-pass kernel against a BF16 scan. Laptop: 862.2 against 2,953.9 µs at batch 1 (3.43 times faster) and 1,009.5 against 3,270.8 µs at batch 16 (3.24 times). L40S: 620.2 against 2,322.5 µs (3.74 times) and 658.6 against 2,488.5 µs (3.78 times) | `retrieval-20261230-150807-cdd01f` | `retrieval-20261229-210839-7a8d40` |
| Rotated first pass | `gate: every timed setting returned the id of the full rescore on every searched query`, then one line per setting. `turned-2e` on the laptop: 373.8 µs at batch 1 and 483.8 µs at batch 16, against 862.2 and 987.5 µs for the plain two-pass kernel. On an L40S: 267.4 and 338.3 µs against 620.0 and 658.9 µs | `turned-20261229-160612-8c934b` | `turned-20261229-220921-66300d` |

In the last table a name such as `turned-2e-corpus` reads as follows. The first pass stores 2 of the 6 groups of 128
rotated dimensions. The dimensions inside a group are mixed (`e`). The rotation was fitted to a sample of the
passages (`-corpus`) and not to the 2,428 fit questions. Not every setting wins: a first pass that stores one group
only is the fastest at batch 1 and slower than the BF16 scan at batch 16 (3,524.3 against 3,267.8 µs on the
laptop).

Against FAISS. Its GPU build links CUDA 12 and cannot share an environment with the locked torch, so it gets one of
its own, which `faiss_cmp` finds at `.venv-faiss/`:

```bash
uv venv --python 3.12 .venv-faiss
uv pip install --python .venv-faiss/bin/python faiss-gpu==1.16.1 numpy==2.3.5
python -m tpc.bench.faiss_cmp run --cache $E/states.pt --stored 2,3 --fit corpus --block-n 256     # 179 s
```

The first line of the output says whose answer is returned, and it matters as much as the times. Every
implementation searches the same BF16 values. FAISS compares scores in FP32. The pinned scorer of this repository
rounds each score to BF16 once and gives a tie to the lower id, and the two-pass search is exact against that
scorer. Over the 1,024 searched questions the pinned scorer's passage scores below the best one on 28 (by 0.172% on
average and 0.359% at most), and FAISS's on none. A scorer that compares in FP32 is open work in
[docs/ROADMAP.md](docs/ROADMAP.md).

Then come the times of blocking calls, with host memory in and out, and the run ends with `gate: PASS`.

| | FAISS, FP16 storage | Two-pass | `turned-2e-corpus` | Record |
|---|---|---|---|---|
| Laptop, batch 1 | 3,096.7 µs | 876.3 µs (3.53 times faster) | 385.8 µs (8.03 times) | `faiss-20261229-162405-4a6156` |
| Laptop, batch 16 | 5,334.4 µs | 992.0 µs (5.38 times) | 482.5 µs (11.05 times) | |
| L40S, batch 1 | 2,487.8 µs | 644.0 µs (3.86 times) | 290.7 µs (8.56 times) | `faiss-20261230-011721-bcda40` |
| L40S, batch 16 | 2,946.1 µs | 685.4 µs (4.30 times) | 351.7 µs (8.38 times) | |

FAISS with FP32 storage is slower than with FP16 on both GPUs, so the comparison is with the faster of the two.

The study that led to the rotated kernel counts work and models bytes. It times nothing:

```bash
python -m tpc.bench.rotation run --cache $E/states.pt --rows 512 --groups 64 --avg 2,3 --device cuda --threads 8     # 114 s
```

Expect `PASS` on every line and `GATE PASS` at the end. With rotated axes and 2 bits per dimension on average, 10.5
passages per query still need a native score, and a step reads 0.56 times the bytes of the 4-bit first pass
(`rotation-20261230-152131-112386` on the laptop, `rotation-20261229-210936-9df705` on an L40S).

A synthetic corpus needs no download and shows the limit of the kernel:

```bash
python -m tpc.bench.retrieval run          # 163 s, 262,144 synthetic rows
```

With a planted neighbour the kernel is 4.1 to 4.5 times faster than the BF16 scan. Without one, when no row stands
out, it is 2.0 times faster at batch 1 and slower than the scan at batch 16: 629.8 against 461.2 µs
(`retrieval-20261228-205643-273860`). The output says so itself: a synthetic corpus is not evidence about any real
embedding set.

The loss on a small corpus (75,215 passages, 384 dimensions) is reproduced the same way as the large one:

```bash
hf download sentence-transformers/natural-questions pair/train-00000-of-00001.parquet --repo-type dataset \
    --local-dir cache/nq --revision f9e894e1081e206e577b4eaa9ee6de2b06ae6f17
python - cache/nq/pair/train-00000-of-00001.parquet > cache/nq_pairs.jsonl <<'PY'
import json, sys, pyarrow.parquet as pq
d = pq.read_table(sys.argv[1]).to_pydict()
query, answer = list(d)[:2]
for q, a in zip(d[query], d[answer]):
    print(json.dumps({"query": q, "answer": a}))
PY
python -m tpc.bench.embeddings --pairs cache/nq_pairs.jsonl --out cache/emb_nq_minilm.pt \
    --states cache/states_emb_nq_minilm.pt --split cache/emb_nq                     # 46 s
python -m tpc.bench.turned run --cache cache/states_emb_nq_minilm.pt --block-n 64 --stored 1,2,3 --fit both        # 347 s
python -m tpc.bench.faiss_cmp run --cache cache/states_emb_nq_minilm.pt --block-n 64 --stored 2 --fit corpus      # 125 s
```

The first two commands fetch one file of 44 MB at a fixed revision and turn it into 100,231 question and answer
pairs. The third embeds them with `sentence-transformers/all-MiniLM-L6-v2` and ends with `corpus (75215, 384),
queries 2048, fit queries 8192`.

The recorded runs below searched 75,200 rows, because the kernel takes a multiple of its block size and the
benchmarks rounded the corpus down. Since 2026-12-30 they search all 75,215 and fill the last block with copies of
the last row, which can never win. They also time every query in a new order per round instead of 20 random
batches, print p50, p95, p99 and the slowest call, and print what each index costs to build. On this corpus the rotated first
pass loses to the plain two-pass kernel in every setting: 42.6 µs at best (`turned-2e`) against 33.6 µs at batch 1,
and 53.2 against 41.3 µs at batch 16 (`turned-20261229-160004-41563e`). Against FAISS the plain two-pass kernel
takes 46.4 µs at batch 1 where FAISS with FP16 storage takes 147.8 µs, and the pinned scorer's passage scores below
the best one on 95 of 2,048 questions (`faiss-20261229-162705-860d7f`).

### B8. Energy

```bash
python -m tpc.bench.power_check run        # 5 minutes
python -m tpc.bench.energy report          # no GPU
```

`power_check` loads the GPU and compares the power reading that every timed record carries with the GPU's own
energy counter. Expect `METER AGREES`, which means that under load the two differ by less than 2% when the counter
is read twice per window. On the laptop they differed by at most 0.68% in one run and 1.70% in another
(`powercheck-20261229-161606-dd994d`, `powercheck-20261230-155353-1420ad`). The same runs show why the counter is
not used directly on this driver: read ten times a second it reported 1.41 times the sampled power. An L40S did not
show that effect (`powercheck-20261230-010940-966e05`). Energy in this repository is therefore sampled power times
time, for the GPU alone.

`energy report` turns the recorded serving runs into joules per output token and per correct answer. For the
held-out series on the laptop it prints 0.2522 J per token with vLLM's head and 0.2384 J with the two-pass head
(−5.5%), and 71.86 against 67.99 J per correct answer (`e2e-20261229-103726-06a727`, two runs per head). Both heads
draw 114.8 W, so the energy saved is the time saved. After a series of your own, `--series <id>` prints its
figures.

### B9. The sparse-attention indexer

```bash
python -m tpc.bench.indexer run            # 12 s, synthetic tensors
```

Every line must say `exact 16/16`, and the run ends with `GATE PASS`. The tensors are random, so the figures show
trends and are not evidence about a model. With a 4-bit first pass the Qwen-like shape with BF16 keys reads, in its
best configuration (`joint+rescore`), 0.39 to 0.52 times the bytes of a native scan. The DeepSeek-like shape reads
1.49 to 1.61 times the bytes in every configuration, which is a loss (`indexer-20261228-205238-e754ec`).

The study on tensors captured from Qwen4-35B-A3B starts from a capture, and the capture needs a GPU with more than
110 GiB of memory. [C3](#c3-the-larger-jobs) makes it on a rented H200. With such a GPU of your own, the docstring of
`tpc/bench/indexer_capture.py` has the environment and the command. The capture script has a gate of its own that
needs neither: in that environment, `.venv-qsa/bin/python -m tpc.bench.indexer_capture check` builds a small random
model on the CPU and ends in `GATE PASS` after 17 s.

### B10. The negative results on the output head

```bash
python -m tpc.bench.turned run --cache cache/states_qwen3-4b.pt --block-n 64 --stored 6,8,10,12,14 --m 1,8,16      # 11 minutes
python -m tpc.bench.head_bits run --cache cache/states_qwen3-4b.pt                                                  # 3 minutes
```

Both end in a result that says no. On the output head the rotated kernel is slower than the plain 4-bit head in
every setting: 591.1 µs against 439.1 µs at batch 1 in its best setting (`turned-14e`), and at batch 16 slower than
the BF16 head itself (`turned-20261229-152145-5f3dcd`). `head_bits` counts, without timing anything, the tokens that
a first pass of 2, 3 or 4 bits leaves for the native pass: 4 to 10 on average with 4 bits, thousands with 3 bits,
and nearly all 151,936 with 2 bits (`headbits-20261228-221113-fa3bdf`). The module's docstring describes its other
probes.

## C. A rented GPU on Modal

[Modal](https://modal.com) runs a function in a container with a GPU and bills by the second. The scripts in
`cloud/` build an image from `requirements.lock`, upload the code, run the commands of path B in the container and
bring the result files back. No local GPU is needed.

### C1. Set up

```bash
uv venv --python 3.12 .venv-modal
uv pip install --python .venv-modal/bin/python modal==1.7.1
source .venv-modal/bin/activate
modal setup                    # once: stores a token for your Modal account
```

The environment of path B holds the same client, so with it only `modal setup` is needed.

| A run | |
|---|---|
| Uploads | `tpc/`, `tests/`, `traces/`, `pyproject.toml` and `requirements.lock`. Never `cache/` or `results/` |
| Checks first | That every package of the lock is installed at its locked version and that torch can use the GPU. A difference stops the run |
| Creates in your workspace | The apps `tpc-bench` and `tpc-jobs`, and two Volumes: `tpc-hf-cache` (downloaded models) and `tpc-work` (embeddings, captured tensors and a copy of every job's result) |
| Brings back | `results/cloud/<job>/` on your machine, in the layout of `results/`, with the log of every step |
| Costs | GPU time for as long as the job runs, and at most its `--minutes` limit. The durations below were measured; Modal's price list has the rate of each GPU type. Volumes stay until you delete them (`modal volume delete tpc-work`, `modal volume delete tpc-hf-cache`) |

### C2. The short run

```bash
modal run cloud/modal_app.py --e2e
```

The eleven steps of B2, on an L4 with Qwen3-0.6B. On 2026-12-30 this took 623 s on the client's clock with the
image already built (606 s in steps, of which 292 s were the vLLM step); the first run also builds the image and
downloads the model. The output begins with the checks and ends with the place the results came back to:

```
GPU: NVIDIA L4, 620.70.10, 23034 MiB
environment: 209 of 209 packages of requirements.lock are installed at the locked version
...
suite-20261230-223932-83ee25: all steps passed

31 result files in results/cloud/modal-l4-20261230-144942; 623 s on the client's clock, GPU L4
```

The check counts 209 packages because the container brings the Modal client itself; the lock has 210.

Print any run of the job by pointing `TPC_RESULTS` at its directory:

```bash
TPC_RESULTS=results/cloud/<job> python -m tpc.bench.head report
TPC_RESULTS=results/cloud/<job> python -m tpc.e2e.run report
```

`--gpu`, `--model` and `--minutes` choose another GPU type, model and time limit, for example
`--gpu L40S --model Qwen/Qwen3-4B --minutes 60`.

### C3. The larger jobs

Start a job detached, so that it outlives a client that goes away. It prints its name when it starts, and `fetch`
brings the result back when it has ended:

```bash
modal run --detach cloud/modal_jobs.py::retrieval
modal run cloud/modal_jobs.py::fetch --name <job>
```

| Job | GPU | Step time when recorded | What it runs | Recorded as |
|---|---|---|---|---|
| `retrieval` | L40S | 970 s | Embeds the 1,048,576 passages (581 s), then the pruning study and the kernel timing of B7, and a study of unequal bit widths | `modal-retrieval-l40s-20261229-125416` |
| `turned` | L40S | 555 s | The rotated kernel at 262,144 and at 1,048,576 passages | `modal-turned-l40s-20261229-140443` |
| `faiss` | L40S | 1,140 s | The power check of B8, FAISS at 262,144 and at 1,048,576 passages, and the rotated kernel with both fits | `modal-faiss-l40s-20261229-170931` |
| `spec` | L40S | 2,063 s | Speculative decoding inside vLLM as in B6, after capturing the states and passing the head's gate | `modal-spec-l40s-20261229-141750` |
| `qsa_fetch` | none | 359 s | Downloads Qwen4-35B-A3B (113.7 GB) and the documents into the Volume | `modal-qsa-fetch-20261229-193814` |
| `qsa_capture` | H200 | 170 s | Records the queries and keys that the model's indexers score on three documents of 131,072 tokens | `modal-qsa-h200-20261229-195337` |

`turned` and `faiss` read the embeddings that `retrieval` leaves on the Volume, and `qsa_capture` reads the weights
that `qsa_fetch` leaves there, so run those first. Image build, container start and model download come on top of
the step times. Every job takes `--gpu` and `--minutes`.

The indexer study itself is not a Modal job. Copy the capture from the Volume and run it on a local GPU:

```bash
modal volume get tpc-work qsa/<job> cache/qsa/
python -m tpc.bench.indexer_turned run --captures cache/qsa/<job> --fit other,same     # 8 minutes
```

Expect `1920/1920` in the `exact` column of every line: the search selected the native top-512 blocks on every
captured row. The finding is in the other columns (`indexerturned-20261229-195955-4bbdbd`). With a plain 4-bit
first pass in groups of 32, 62.3% of the visible keys still need a native score at p50 and 89.5% at p95, and the
modelled bytes are 0.794 times those of a native scan. The best plain setting, 6 bits in groups of 64, reads 0.510
times the bytes. A rotated first pass is no better: the summary prints `turned / plain = 1.046` with the rotation
fitted on another document, and 1.010 with it fitted on the document that is searched. A ratio of 1.0 or more was
set as a loss before the run. There is no indexer kernel, so none of this is a time.

### C4. Other clouds

`cloud/runpod_bootstrap.sh` sets up a rented Ubuntu machine with one NVIDIA GPU and runs the suite of B2 there. It
has not been run yet: treat its first use as a test of the script.

## How close should your numbers be?

| What | Expect | Seen here |
|---|---|---|
| Gates and tests | The same on any machine: `GATE PASS`, 0 prune errors, no failed test | Every run on the laptop, an L4 and an L40S |
| Captured hidden states | The same bits on the same GPU and driver. On another GPU a near-tie can send a generated answer another way, so the number of states changes a little | Two captures on the laptop, two days apart, were identical (compared for this guide, not a recorded run). An L40S gave 14,420 states where the laptop gives 14,386 (`headcheck-20261229-221926-0e6c7c`) |
| Counts of work | Fixed by the input file | 11.0 of 9,496 blocks re-scored per state on the laptop's states in every run, 9.7 on the L40S's states |
| Kernel time, same GPU | Within 1% for most figures | Two-pass head at batch 1: 435.7 µs on 2026-12-28, 435.6 and 436.5 µs on 2026-12-30. The largest change seen: the two-pass retrieval kernel at batch 16, with 987.5, 1,017.4 and 1,022.1 µs in three runs (3.5%) |
| Ratio to FAISS, same GPU | Steady at batch 1, within a few percent at batch 16 | Three runs on the laptop (`faiss-20261229-162405-4a6156`, `faiss-20261230-142801-c1d6ec`, `faiss-20261230-151832-2221bb`): 3.53 to 3.54 times at batch 1 and 5.32 to 5.54 times at batch 16; with the rotated first pass 8.00 to 8.03 and 11.05 to 11.20 times. The pinned scorer is below the best on 28 of 1,024 queries each time |
| Kernel time, another GPU | Other absolute times. Compare the ratio to the BF16 scan of the same run | Retrieval over 1,048,576 passages at batch 1: 3.4× on the laptop, 3.7× on an L40S |
| Time per output token inside vLLM | A change that holds to a few tenths of a percent on one machine | −5.5% to −5.8% in eight series with Qwen3-4B on the laptop |
| Tokens that differ from vLLM's head | None or a few per run, and not the same number each time. The gate has to pass every time | 0 of 28,969; 4 of 292,727; 3 of 152,664. The short series of B5, run three times: 0, 1 and 0 |
| Answer accuracy | About 10 answers of 1,119 between two runs of one head, because batches form differently from run to run | vLLM's own head: 1,026, 1,016 and 1,023 correct in three runs |
| Time to first token | Noisy: the ranges of the heads overlap | |
| Rebuilt embeddings | The same passages and questions: the choice is seeded, and the script takes the data set's current revision (`b7253e6c` of `BeIR/nq` on 2026-12-30). Nearly the same values: the embedding model runs in half precision, and another GPU rounds some of them differently | Built on the laptop and on an L40S, the question embeddings were identical, 74,247 of the 1,048,576 passage embeddings differed in some element (by 0.0066 at most), and the nearest passage was the same for all 1,024 searched questions. The small corpus, built twice on the laptop, was identical. Both were compared for this guide; the comparisons are not recorded runs. The pruning study on the two builds agrees to three digits: 0.1411% and 0.1412% of the passages need a native score for the top-10 with the `interval` rule (`retrieval-20261230-150347-c52088`, `retrieval-20261229-210423-9ec623`) |

## What a clone cannot reproduce

- The tensors. `cache/` is git-ignored: hidden states, embeddings and the indexer capture are built again with the
  commands above. The capture needs a GPU with more than 110 GiB of memory.
- The replay of the recorded verify runs. The saved cases (`results/raw/<run id>/mismatches.pt`) are git-ignored
  tensors, so `python -m tpc.e2e.run replay --run <id>` works only for a verify run of your own. The outcome of
  each recorded replay, with the scores of both tokens before and after rounding, is in
  `results/e2e_replay.jsonl`.
- The server logs of the vLLM runs. They are git-ignored because they contain local paths.
- The exact code of most recorded runs. Of the 265 runs in `results/`, 212 carry a commit id that ends in
  `-dirty`: they were measured before their code was committed, or while the check still counted new result files
  as changes ([results/README.md](results/README.md) explains both). The 53 runs with a clean id are one of
  2026-12-29 (`turned-20261229-152145-5f3dcd`) and the runs made for this guide on 2026-12-30 at commit `a414f02`,
  which repeat the gates, the kernel timings and the short serving series. The long serving series and the runs on
  an L40S and an H200 have no repeat from committed code.
- The laptop's operating point. Its GPU runs at a 115 W power cap, so each implementation settles at its own
  clock. The records carry the clock, and `--clock` pins it.
- A full-tier run of the suite, and `cloud/runpod_bootstrap.sh`. Neither has been run.

## If something goes wrong

| What you see | Cause and remedy |
|---|---|
| `torch.cuda.is_available()` prints `False` | The driver is older than the 580 series, or no GPU is visible. `nvidia-smi` prints the driver version |
| `RuntimeError: another GPU job holds /tmp/tpc-gpu0.lock` | Two measurements at once would time each other. Wait for the first one. `TPC_GPU_LOCK` names another lock file |
| `WARNING: this machine is ON BATTERY` | Plug the machine in and run again. The record carries `ac_online_min = 0`, and its timing is not evidence |
| `two-pass head: written for vLLM 0.35.0, found ...` | Another vLLM is installed. The plugin patches internal methods of 0.35.0 and refuses every other version |
| `GATE NOT RUN` with `no head weights` after a verify run | `cache/states_<model>.pt` is missing or holds another model's head. Capture it with `tpc.bench.states`, then run `python -m tpc.e2e.run replay --run <verify run id>` |
| A vLLM server fails to start or runs out of memory | Its log is `results/raw/<run id>/server.log`. With less than 16 GB of GPU memory serve `--model Qwen/Qwen3-0.6B`. `--gpu-memory` and `--max-model-len` set vLLM's share of the memory and the context length, and `--port` moves the server off port 8011 |
| `... states: the suite needs at least 1,505` | The adversarial suite was given a short states file. Capture with the default of 64 questions |
| `K = ... must be a multiple of 128` | The kernels need a vector length that is a multiple of 128, such as the 384 and 768 used here |
| A run with `--clock` was killed | The clock may still be pinned. Release it with `sudo nvidia-smi -rgc` |
| The client of a Modal job went away | The result is on the Volume: `modal run cloud/modal_jobs.py::fetch --name <job>` |
| Modal reports `the image does not match requirements.lock` | The container's packages differ from the lock. The message lists them, and nothing is run |

## What was checked for this guide

Everything below was done on 2026-12-30. The local machine is the laptop of the recorded runs: an RTX 4090 Laptop
GPU with 16 GB, driver 580.196.07, Ubuntu 22.04, on mains power at every step.

- Path A, in a fresh clone of the public repository at commit `a414f02`: the CPU environment, the tests, every
  command of A3 and the synthetic indexer study on the CPU. The clone gave `772 passed, 19 skipped`. One test was
  added after that commit, and with it the same environment gives 773.
- Path B, in the same clone, with an empty kernel cache and without a Hugging Face token: the locked environment
  with pyarrow 27.0.0 added, both corpora built from the public data sets, and every command of B2 to B10. Every
  command ended without an error and every gate passed. The table has the time of each command, what it gave and
  the run it recorded. These records carry the clean commit id `a414f02`.
- On 2026-12-30 and 31, after an outside review, the gates and the decisive timings were made again in the working
  repository at commits `d9f7d4e`, `0504c1d` and `783d955`, each with nothing uncommitted under `tpc/`, `tests/` or
  `cloud/`. The second table below has them. The tests gave `853 passed, 4 skipped` in the locked environment with
  the GPU and `816 passed, 41 skipped` in the CPU environment of path A.
- Path C: `modal run cloud/modal_app.py --e2e` from the same clone (`suite-20261230-223932-83ee25`, all eleven steps
  passed), and `fetch` of a stored job from an environment that holds nothing but the Modal client. The nine files
  it brought back equal the committed ones.

| Section | Step | Seconds | What it gave | Recorded as |
|---|---|---|---|---|
| B2 | The short run of every path | 304 | All eleven steps passed | `suite-20261230-153116-3ab021` |
| B3 | Capture of the Qwen3-4B states | 40 | 14,386 states, bit for bit those captured on 2026-12-28 | |
| B3 | Gate of the head | 24 | `GATE PASS`, 0 prune errors | `headcheck-20261230-153724-07c5a3` |
| B3 | Adversarial suite | 55 | `GATE PASS`; 7 of 7 broken variants caught | `headadv-20261230-153819-8df453` |
| B3 | Head timing | 326 | 436.5 against 1,467.1 µs at batch 1 (3.36 times faster) | `headbench-20261230-153820-5c0ba2` |
| B4 | Speculative verification step | 122 | 453.7 against 1,422.2 µs with 3 draft tokens (3.13 times) | `spec-20261230-154345-3696de` |
| B5 | vLLM, 64 requests, with a verify run | 310 | TPOT p50 −5.8%; 0 of 14,441 tokens differ; gate passed | `e2e-20261230-154547-df1a0f` |
| B5 | Calibrated INT4 copy of the head | 6 | 7,180 of 7,224 tokens equal the BF16 head's | `int4gptq-20261230-161231-dfecba` |
| B7 | Embeddings of 1,048,576 passages | 1,078 | The summary line ends in `"nearest_is_labelled": 471` | |
| B7 | Pruning study | 261 | `exact 256/256` on all 12 lines | `retrieval-20261230-150347-c52088` |
| B7 | Kernel time | 58 | 862.2 against 2,953.9 µs at batch 1 (3.43 times) | `retrieval-20261230-150807-cdd01f` |
| B7 | Rotated first pass | 566 | `turned-2e`: 375.3 µs at batch 1, 487.8 µs at batch 16 | `turned-20261230-150905-47fd4a` |
| B7 | Against FAISS | 179 | 3.54 and 5.32 times faster; 8.00 and 11.07 times with `turned-2e-corpus`; the pinned scorer below the best on 28 of 1,024 | `faiss-20261230-151832-2221bb` |
| B7 | Bit-width study | 114 | `PASS` on every line | `rotation-20261230-152131-112386` |
| B7 | Synthetic corpus | 163 | Without a planted neighbour 2.01 times faster at batch 1 and slower at batch 16 (0.72 times); with one 4.1 to 4.6 times faster | `retrieval-20261230-155058-44acaa` |
| B7 | Embeddings of the small corpus | 46 | `corpus (75215, 384), queries 2048, fit queries 8192` | |
| B7 | Small corpus, rotated first pass | 347 | A loss again: `turned-2e` 42.6 µs against 33.8 µs for the plain kernel | `turned-20261230-152325-6fa49f` |
| B7 | Small corpus, against FAISS | 125 | 46.7 against 148.6 µs at batch 1 | `faiss-20261230-152912-857902` |
| B8 | Power check | 303 | `METER AGREES`, 1.70% at most | `powercheck-20261230-155353-1420ad` |
| B9 | Synthetic indexer study | 12 | `exact 16/16` on every line | `indexer-20261230-155340-484310` |
| B9 | Gate of the capture script | 17 | `GATE PASS` | |
| B10 | Rotated first pass on the output head | 649 | A loss again: 595.2 against 441.4 µs at batch 1 | `turned-20261230-155855-6ca1b7` |
| B10 | First pass below 4 bits | 164 | The counts of the recorded run, to the digit | `headbits-20261230-160944-a6b58b` |
| C3 | Indexer study on the captured tensors | 489 | `1920/1920` on every line; `turned / plain = 1.046` | `indexerturned-20261230-161253-e5affd` |

The runs of 2026-12-30 and 31, from committed revisions:

| Section | Step | Seconds | What it gave | Recorded as |
|---|---|---|---|---|
| B3 | Gate of the head | 25 | `GATE PASS`, 0 prune errors on 14,386 states | `headcheck-20261230-225714-95c209` |
| B3 | Adversarial suite, every row unpruned too | 80 | `GATE PASS`; 191,161 rows, 7 of 7 broken variants caught | `headadv-20261230-225835-0b938a` |
| B3 | Head timing at batch 1 to 128 | 902 | 3.39 times faster at batch 1, 1.00 at 64, 0.56 at 128 | `headbench-20261230-225836-459f29` |
| B5 | vLLM, held-out latency, four heads, verify run first | 1,192 | TPOT p50 −5.6%; calibrated INT4 −6.1%; 0 of 28,922 tokens differ; gate passed | `e2e-20261230-233921-78cee4` |
| B5 | vLLM, held-out accuracy, verify runs | 1,532 | **`GATE FAIL`**: 3 of 292,602 tokens differ and 1 is not the tree scorer's; pruning changed 0 rows; no timed run | `e2e-20261231-004912-7cd35f` |
| B5 | vLLM, held-out accuracy, three runs per head, under the new gate | 7,429 | Gate passed, 0 of 292,727 rows changed by pruning; TPOT p50 −5.7%, calibrated INT4 −6.1%; 3,073, 3,073 and 3,054 of 3,357 correct (stock, two-pass, INT4) | `e2e-20261231-114218-ac6f10` |
| B6 | Speculative decoding, four arms | 2,999 | −1.6%, −3.1%, −4.9%; both gates passed | `e2e-20261230-235913-f18b4e` |
| B6 | Approximate head on the draft model | 2,025 | −3.1% against −3.2% for the two-pass head | `e2e-20261231-012911-468eaf` |
| B7 | Rotated first pass, every query (`--stored 1,2,3,4 --fit both`) | 671 | `turned-2e`: 372.8 µs at batch 1, 482.3 µs at batch 16 | `turned-20261230-232626-b43bc3` |
| B7 | Kernel time, every query | 105 | 858.2 against 2,948.9 µs at batch 1 (3.44 times) | `retrieval-20261230-233737-3712c1` |
| B7 | Against FAISS, every query, a new order per round | 226 | 3.54 and 5.39 times faster; 8.02 and 10.52 times with `turned-2e-corpus` | `faiss-20261231-012526-3d0421` |
| B7 | Rotated first pass, a new order per round (`--stored 2,3 --fit both --mix yes`) | 236 | `turned-2e-corpus`: 371.5 µs and 465.9 µs | `turned-20261231-012129-a3d4b7` |
| C3 | Indexer study on the captured tensors | 596 | `1920/1920` on every line; `turned / plain = 1.046` | `indexerturned-20261231-020257-7ac8fc` |
| C3 | Modal L40S: FAISS and the rotated kernel, every query | 1,330 for four steps | 3.86 and 4.27 times faster than FAISS; 8.49 and 8.31 times rotated | `faiss-20261231-070249-2b94e9`, `turned-20261231-070621-bf9fdd` |
| C3 | Modal L40S: speculative decoding, four arms | 2,566 on the client's clock | −2.2%, −3.7%, −5.7%; both gates passed | `e2e-20261231-065642-5d3d49` |

The seconds are wall-clock times of each command, from the log of this check. They tell a reader how long to wait
and are not results. The whole table is 96 minutes; without the embeddings of the large corpus, which a second
visit finds in `cache/`, it is 78 minutes.

What was not checked:

- The larger Modal jobs of C3 were not run again. Their times are from 2026-12-29, before the last edits to
  `cloud/modal_jobs.py` (comments, one renamed variable, and which files count as uncommitted). Of that script only
  `fetch` has run since.
- The SVAMP series of B5 has not been repeated from a committed revision. The 1,119-question series has
  (`e2e-20261231-114218-ac6f10`), without the round-to-nearest INT4 head.
- The first run of the rotated kernel on 2026-12-30 (`turned-20261230-231339-53ad57`) ended with an out-of-memory
  error after its gates and mean timings were recorded; `turned-20261230-232626-b43bc3` is the complete one.
- Nothing was run on a Mac.
- `cloud/runpod_bootstrap.sh` has never been run.
- The only GPUs that have run this code are the laptop's and Modal's L4, L40S and H200.
