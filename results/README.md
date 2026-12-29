# Results

One JSON line per attempt, append-only. Never edit or delete a line: fix a mistake with a new run and a note in
`worklog.md`. Every number in the README or the worklog must be traceable to a line here by its `run_id`.

| File | Written by | Contents |
|---|---|---|
| `head_check.jsonl` | `tpc.bench.head_check` | Correctness gate of the Triton head: prune errors, invalid ids, re-scored blocks |
| `head_adversarial.jsonl` | `tpc.bench.head_adversarial` | Adversarial suite: attacks on the bound, near-ties, scaled and non-finite inputs, broken variants |
| `head_bench.jsonl` | `tpc.bench.head` | Head latency: `window` records (mean per call, one per implementation and round) and `per_call` records (p50, p95, p99) |
| `head_bits.jsonl` | `tpc.bench.head_bits` | Work study, no timing: `head_bits` records (tokens scored natively with a 2-, 3- or 4-bit first pass, certified search). The other kinds are feasibility probes in FP32 with the best possible floor and no rounding terms, so they count tokens and model bytes and certify nothing: `head_dims` (skipping dimensions), `head_energy` (how concentrated hidden states are), `head_rotate` (axes turned onto the hidden states' principal directions, with an own number of bits per group; `basis` says which axes), `head_cascade` (the same with a 4-bit middle level. `bytes_read` is per row and leaves out the rotation matrix: do not use it for a served batch. `step_bytes_batch{1,8,16}` counts one step with the rotation matrix and the 4-bit rows of every token that any row of the batch left; `reference_step_bytes_batch*` is the present head. Records before `headcascade-20261228-234216-52092a` lack these fields), `head_turn_time` (the only timed kind: microseconds for the rotation alone, dense and block-diagonal; read `clock_locked_mhz`) |
| `spec_bench.jsonl` | `tpc.bench.spec` | Speculative verification: `step` records (time) and `seed` records (rows needing a native score) |
| `indexer_bench.jsonl` | `tpc.bench.indexer` | Indexer pruning study: one record per setting and configuration |
| `retrieval_bench.jsonl` | `tpc.bench.retrieval` | Retrieval: `work` records (pruning) and `kernel` records (time) |
| `e2e.jsonl` | `tpc.e2e.run` | One record per vLLM server run: `arm` (stock, two-pass, marlin-int4, bf16-direct), TTFT, TPOT, decode step time, KV cache size, tokens produced by the arm's head, fallbacks, and answer accuracy when the trace has reference answers |
| `e2e_replay.jsonl` | `tpc.e2e.run replay` | One record per token on which the two-pass head and vLLM's own head disagreed in a verify run, scored again on the CPU: the pinned scorer's token, the FP64 token, the scores before and after rounding, vLLM's own logits. `two_pass_equals_pinned` is the gate |
| `suite.jsonl` | `tpc.bench.suite` | One record per suite step: exit code and duration |
| `raw/<run_id>/` | `tpc.e2e.run` | Per-request timings, answer text and score, per-step timings, head statistics. `server.log` is git-ignored |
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
| `arm`, `head` | Which output head served the run. `marlin-int4` is approximate and `bf16-direct` is a control: neither is the two-pass head |
| `head_rows`, `output_tokens` | Tokens the arm's head produced in the measured window, next to the tokens the clients received. Records without `head_rows` (before 2026-12-28 22:00) hold a periodic snapshot that can miss the last steps |
| `verify_rows`, `verify_mismatches` | In a verify run: tokens compared with vLLM's own head in the measured window, and how many differ. In older records `verify_mismatches` is a snapshot and `two_pass_steps` counts steps, not tokens |
| `scored`, `correct`, `no_answer`, `length_stops`, `wrong_ids` | Answer accuracy against the trace's reference numbers. A text without a final `Answer:` counts as wrong |
| `trace` | The request file. `gsm8k_200.jsonl` was used during development; `gsm8k_heldout.jsonl` was not |
