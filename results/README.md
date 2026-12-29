# Results

One JSON line per attempt, append-only. Never edit or delete a line: fix a mistake with a new run and a note in
`worklog.md`. Every number in the README or the worklog must be traceable to a line here by its `run_id`.

| File | Written by | Contents |
|---|---|---|
| `head_check.jsonl` | `tpc.bench.head_check` | Correctness gate of the Triton head: prune errors, invalid ids, re-scored blocks |
| `head_adversarial.jsonl` | `tpc.bench.head_adversarial` | Adversarial suite: attacks on the bound, near-ties, scaled and non-finite inputs, broken variants |
| `head_bench.jsonl` | `tpc.bench.head` | Head latency: `window` records (mean per call, one per implementation and round) and `per_call` records (p50, p95, p99) |
| `spec_bench.jsonl` | `tpc.bench.spec` | Speculative verification: `step` records (time) and `seed` records (rows needing a native score) |
| `indexer_bench.jsonl` | `tpc.bench.indexer` | Indexer pruning study: one record per setting and configuration |
| `retrieval_bench.jsonl` | `tpc.bench.retrieval` | Retrieval: `work` records (pruning) and `kernel` records (time) |
| `e2e.jsonl` | `tpc.e2e.run` | One record per vLLM server run: TTFT, TPOT, decode step time, kernel use, fallbacks |
| `suite.jsonl` | `tpc.bench.suite` | One record per suite step: exit code and duration |
| `raw/<run_id>/` | `tpc.e2e.run` | Per-request timings, per-step timings, head statistics. `server.log` is git-ignored |
| `suite/<run_id>/` | `tpc.bench.suite` | The output of every suite step. Git-ignored: the logs can contain local paths |
| `cloud/<run>/` | `cloud/modal_app.py` | Result files brought back from a cloud run |

Fields every record carries: `run_id`, `kind`, `git_sha` (`-dirty` if the tree had uncommitted changes), `platform`
(`local`, `modal`, `runpod`), `gpu_name`, `driver`, `torch`, `triton`, `vllm`, `timestamp`. No host or user names.

Fields to read before trusting a number:

| Field | Meaning |
|---|---|
| `gate`, `exact_rows`, `prune_errors`, `valid` | The correctness check of that run. Read it first |
| `real_states`, `data` | `synthetic` data checks the plumbing and shows trends. It is not evidence about a real model |
| `clock_mhz_mean`, `clock_locked_mhz` | The GPU clock during the window. Unpinned runs under a power cap settle at different clocks per implementation |
| `fallback_rate`, `fallback_steps` | How often the two-pass path gave up and scanned natively |
