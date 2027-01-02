# Results

One JSON line per attempt, append-only. A line is never edited or deleted: a mistake is fixed with a new run and a
note in `worklog.md`. Every number in the README, in `docs/RESULTS.md` and in the worklog can be traced to a line
here by its `run_id`.

## Files

| File | Written by | Contents |
|---|---|---|
| `head_check.jsonl` | `tpc.bench.head_check` | Correctness gate of the Triton head: prune errors, invalid ids, re-scored blocks |
| `head_adversarial.jsonl` | `tpc.bench.head_adversarial` | Adversarial suite: attacks on the bound, near-ties, scaled and non-finite inputs, and deliberately broken variants of the bound. `gate` is the verdict on the real kernel. `mutants_survived` lists broken variants that the suite failed to catch; it is reported next to the verdict and does not change it, so read both |
| `head_bench.jsonl` | `tpc.bench.head` | Head latency: `window` records (mean per call, one per implementation and round) and `per_call` records (p50, p95, p99). From 2026-12-30 a `window` record also carries `prune_errors`, the result of the gate the run makes on its own batches before it times them |
| `head_bits.jsonl` | `tpc.bench.head_bits` | Work study, no timing: `head_bits` records (tokens scored natively with a 2-, 3- or 4-bit first pass, certified search). The other kinds are feasibility probes in FP32 with the best possible floor and no rounding terms, so they count tokens and model bytes and certify nothing: `head_dims` (skipping dimensions), `head_energy` (how concentrated hidden states are), `head_rotate` (axes turned onto the hidden states' principal directions, with an own number of bits per group; `basis` says which axes), `head_cascade` (the same with a 4-bit middle level. `bytes_read` is per row and leaves out the rotation matrix: do not use it for a served batch. `step_bytes_batch{1,8,16}` counts one step with the rotation matrix and the 4-bit rows of every token that any row of the batch left; `reference_step_bytes_batch*` is the present head. Records before `headcascade-20261228-234216-52092a` lack these fields), `head_turn_time` (the only timed kind: microseconds for the rotation alone, dense and block-diagonal; read `clock_locked_mhz`) |
| `spec_bench.jsonl` | `tpc.bench.spec` | Speculative verification: `step` records (time; from 2026-12-30 with `prune_errors` of the gate made before timing) and `seed` records (rows needing a native score) |
| `indexer_bench.jsonl` | `tpc.bench.indexer` | Indexer pruning study: one record per setting and configuration. Every record so far is on synthetic tensors |
| `indexer_turned.jsonl` | `tpc.bench.indexer_turned` | Work study on indexer tensors captured from a model. Per layer and searched document: a `capture` record (the capture's own gate, and on how many rows the FP64 native scan selects other blocks than the model did), a `spectrum` record (share of query and key length in their strongest directions), and one `work` record per first pass (`family` plain or turned, `axes`, `group`, `bits`, `fit` other or same document) with `visible` and `native` per row. Read `gate`, `exact_rows`, `data` and `fit` first. Bytes are a model; there is no time in this file |
| `retrieval_bench.jsonl` | `tpc.bench.retrieval` | Retrieval: `work` records (pruning) and `kernel` records (time; from 2026-12-30 with `prune_errors` of the gate made before timing). `data` is `synthetic` or `captured`; records before 2026-12-30 say `capture` for the latter |
| `turned_bench.jsonl` | `tpc.bench.turned` | The kernel with a rotated first pass (`turned` in the code): `work` records (gate per setting, bytes read, 16-row blocks re-scored) and `kernel` records (time). A setting whose gate failed has no `kernel` record. `fit` in a work record says what the axes were fitted to (`queries` or `corpus`; absent before 2026-12-29 16:00 = queries); names ending in `-corpus` are corpus fits |
| `faiss_bench.jsonl` | `tpc.bench.faiss_cmp` | Retrieval against FAISS's exact GPU search. One `ids` record per run: the gate of the kernels here against the pinned scorer, and for the pinned scorer and each FAISS index the queries whose returned passage scores below the true best (`*_below_best`; FP64 scan of the stored embeddings) or has another id (`*_not_truth_stored`, which also counts exact ties between duplicate passages). `stored_dtype` says how the file stores the embeddings: with `bfloat16` the "true best" is that of the BF16 values, and FAISS searched those values widened to FP32. `kernel` records: time of a blocking call, host memory in and out. The first run (`faiss-20261229-162108-5b3662`) has no `*_below_best` fields |
| `rotation.jsonl` | `tpc.bench.rotation` | Work study, no timing: the certified search with its first pass in rotated axes and an own number of bits per group. One record per plan: `wrong` (rows whose id differs from the native scan: the gate), `native_mean` and `native_p95` (rows that still need a native score), `bytes_step_batch1`, `bytes_step_batch8` and `bytes_step_batch16` (modelled bytes of one step) |
| `power_check.jsonl` | `tpc.bench.power_check` | Sampled GPU power against the GPU's energy counter, one record per window: `sampled_w`, `counter_w`, `counter_reads`. Synthetic load |
| `int4_gptq.jsonl` | `tpc.bench.int4_gptq` | One record per calibrated INT4 copy of a head: the captured states it was fitted on (`fit_rows`) and checked on (`test_rows`), and for the round-to-nearest and the calibrated copy how often each picks the BF16 head's token (`same_token`) and the mean squared change of the scores. A float check of the copies, not of the Marlin kernel From 2027-01-01 a copy can be fitted on several captures at once (`sets`, every capture counts the same), and `by_set` has the counts per capture |
| `head_sets.jsonl` | `tpc.bench.head_sets` | The head on captured states of several kinds of text, no timing. One record per set and language (`lang` is `all` for the whole set): `prune_errors` (the gate: the two-pass head against its own full scan, every row), the 16-token blocks re-scored per row, `torch_head_differs` (another order of the same sums), and `int4_differs`: rows of the held-out half (`heldout_rows`) on which each 4-bit copy picks another token. Those are float products of the copies, not the Marlin kernel |
| `head_ladder.jsonl` | `tpc.bench.head_ladder` | `head_ladder` records: a work study with the reference bounds, no timing. Per set and `top_k`: tokens left for a native score after each level (`tokens`), rows settled with no native score (`certified_share`), modelled bytes after the first pass, and `lost_winners` (the gate). `head_stages` records: time of the existing kernel up to each stage (`impl` `upto0` to `upto3`), per batch size and round, with the power source of each window |
| `e2e.jsonl` | `tpc.e2e.run` | One record per vLLM server run: `arm` (`stock`, `two-pass`, `two-pass-target`, `marlin-int4`, `marlin-int4-gptq`, `bf16-direct`), TTFT, TPOT, decode step time, KV cache size, tokens produced by the arm's head, fallbacks, and answer accuracy when the trace has reference answers. `series` groups the runs of one command. With a draft model in `serve_args` (speculative decoding): `spec_steps` and `spec_rows` count steps and head rows with draft tokens, `draft_head` says whether the draft model used the two-pass head, and in verify runs `draft_verify_mismatches` of `draft_verify_rows` (padded rows of CUDA graphs included) and `spec_struct_mismatches` (must be 0). Arm `two-pass-target` leaves the draft model's head to vLLM. From 2026-12-30 a record also carries `max_model_len` and `gpu_memory` |
| `e2e_replay.jsonl` | `tpc.e2e.run run` (after each verify run of the two-pass arm) and `tpc.e2e.run replay` | The gate of a verify run. `e2e_verify_gate`: one record per gate, read this first. `gate` is `PASS`, `FAIL` or `NOT RUN` (not a pass), `why` says it in words; `compared` and `differ` are the count against vLLM's own head in the measured window (a number, not a gate); `differ_whole_run` includes the warm-up, `cases_saved` must reach it (`covered`), `equal_pinned` of `cases_replayed` is the result of the replay. A run can have several gate records: a later `NOT RUN` does not undo a `PASS`. `e2e_mismatch_replay`: one record per differing token, scored again on the CPU: the pinned scorer's token, the FP64 token, the scores before and after rounding, vLLM's own logits. The first four records (`e2ereplay-20261228-235745-1550d6`) predate the gate record. `e2egate-20261229-073806-fb36ee` is a deliberate run with another model's weights, to see `NOT RUN`. The saved cases themselves (`raw/<run_id>/mismatches.pt`) are git-ignored tensors |
| `suite.jsonl` | `tpc.bench.suite` | One record per suite step: exit code and duration. `exit_code` null with `skipped_because` means the step was held back because a step it rests on failed (from 2026-12-29; earlier suites ran every step whatever came before) |
| `raw/<run_id>/` | `tpc.e2e.run` | Per-request timings, answer text and score, per-step timings, head statistics. `server.log` is git-ignored |
| `suite/<run_id>/` | `tpc.bench.suite` | The output of every suite step. Git-ignored: the logs can contain local paths |
| `cloud/<job>/` | `cloud/modal_app.py`, `cloud/modal_jobs.py` | The result files a cloud job brought back, in the same layout as this directory, and `steps.json` with the command, exit code and duration of every step. `rotation.jsonl` (`tpc.bench.rotation`: a work study of a rotated first pass with unequal bits, PyTorch, no time) exists only there |

## Printing a run again

No GPU is needed. Without a run id a `report` prints the latest run of its file.

| Records | Command |
|---|---|
| `head_bench.jsonl` | `python -m tpc.bench.head report --run <run id>` |
| `head_bits.jsonl` (`head_bits` records only) | `python -m tpc.bench.head_bits report --run <run id>` |
| `spec_bench.jsonl` | `python -m tpc.bench.spec report --run <run id>` |
| `indexer_bench.jsonl` | `python -m tpc.bench.indexer report --run <run id>` |
| `indexer_turned.jsonl` | `python -m tpc.bench.indexer_turned report --run <run id>` |
| `retrieval_bench.jsonl` | `python -m tpc.bench.retrieval report --run <run id>` |
| `turned_bench.jsonl` | `python -m tpc.bench.turned report --run <run id>` |
| `faiss_bench.jsonl` | `python -m tpc.bench.faiss_cmp report --run <run id>` |
| `power_check.jsonl` | `python -m tpc.bench.power_check report --run <run id>` |
| `e2e.jsonl`, with the gates of `e2e_replay.jsonl` | `python -m tpc.e2e.run report --series <series id>` |
| `e2e.jsonl`, as energy | `python -m tpc.bench.energy report [--series <series id>]` |
| `rotation.jsonl` | `python -m tpc.bench.rotation report --run <run id>` |
| `cloud/<job>/rotation.jsonl` | `TPC_RESULTS=results/cloud/<job> python -m tpc.bench.rotation report --run <run id>` |

A run that lives under `cloud/<job>/` is printed by pointing `TPC_RESULTS` at that directory, as in the last row.
`head_check.jsonl`, `head_adversarial.jsonl`, `int4_gptq.jsonl` and `suite.jsonl` have no `report`: each run is one
short record (or one per step), read with `grep <run id> results/<file> | python -m json.tool`.

## Fields every record carries

`run_id`, `kind`, `git_sha`, `platform` (`local`, `modal`, `runpod`), `gpu_name`, `driver`, `torch`, `triton`, `vllm`,
`timestamp`. No host or user names.

### The commit id, and why most end in `-dirty`

`git_sha` is the commit that was checked out when the run started, with `-dirty` appended when the tree differed
from it. Most records here end in `-dirty` ([how-to-repro.md](../how-to-repro.md) has the count). Two things caused
that:

- Runs were made before their code was committed. A day's measurements were committed afterwards, so the code of a
  run is in a later commit than the one its record names. Every id in the records is a commit in the history.
- Until 2026-12-30 the check also counted appended result files and untracked files. A run that started after an
  earlier run had appended a record was marked `-dirty` even when no code had changed. Since then only code and
  inputs count: `tpc/`, `cloud/`, `tests/`, `traces/`, `pyproject.toml` and `requirements.lock`.

So a `-dirty` id does not pin the code of a run. What a reader can check instead: the library versions, GPU and
driver in the record; the run printed again from its record; and the same command run again on the current code,
which is what `how-to-repro.md` is for.

## Fields to read before trusting a number

| Field | Meaning |
|---|---|
| `gate`, `exact_rows`, `prune_errors`, `valid` | The correctness check of that run. Read it first |
| `real_states`, `data` | `synthetic` data checks the plumbing and shows trends. It is not evidence about a real model |
| `clock_mhz_mean`, `clock_locked_mhz` | The GPU clock during the window. Unpinned runs under a power cap settle at different clocks per implementation |
| `fallback_rate`, `fallback_steps` | How often the two-pass path gave up and scanned natively |
| `arm`, `head` | Which output head served the run. `marlin-int4` and `marlin-int4-gptq` are approximate and `bf16-direct` is a control: none of them is the two-pass head |
| `head_rows`, `output_tokens` | Tokens the arm's head produced in the measured window, next to the tokens the clients received. Records without `head_rows` (before 2026-12-28 22:00) hold a periodic snapshot that can miss the last steps |
| `ac_online_min`, `on_battery_samples` | Power source during the timed window, sampled at 10 Hz: `ac_online_min` = 0 means the machine was on battery at some sample, and the timing is not evidence. `None` on machines that do not report it, and in every record made before 2026-12-29 (for those, see the power audit in `worklog.md`) |
| `kernel_verify_rows`, `kernel_verify_mismatches`, `draft_kernel_mismatches` | In a verify run of the two-pass head, from 2026-12-30: rows on which the pruned token was compared with the kernel's own full scan (`prune=False`) inside the server, and rows where they differ, for the target's head and for a draft model's head. Any differing row fails the gate. Earlier verify runs do not have these fields |
| `series_gate` | In a timed serving run, from 2026-12-30: the verdict of the series' own gate when the timed run started (`PASS`), or null when the series has no verify run. The verify runs and their gate now come first, and a failed gate stops the series before any timing |
| `weights_fingerprint` | Shape, type and two sums over the bit patterns of the head the server scored with. The replay of a verify run refuses other weights |
| `step_window` | Present from 2026-12-30: the decode-step statistic counts only steps of the measured requests. In earlier records steps of the warm-up that had the full batch could enter it; the client-side times (`ttft`, `tpot`) were never affected |
| `sampling`, `batches` | In retrieval timings, from 2026-12-30: a timed pass holds every query once, in shuffled batches. Records without `sampling` timed 20 random batches per size, which at batch 1 is 20 of the queries. `tail` records give p50, p95, p99 and the maximum per call over every batch |
| `corpus_rows`, `rows_searched` | In retrieval records, from 2026-12-30: the rows available and the rows searched. Earlier runs rounded the corpus down to a multiple of the tile size (75,215 rows became 75,200); now every row is searched unless `--rows` asks for a prefix |
| `every_row_unpruned`, `mutants_survived` | In the adversarial suite, from 2026-12-30: every row is also run unpruned and a surviving broken variant fails the suite. In earlier records `rows_also_run_unpruned` is smaller than `rows` |
| `order_seed`, `orders` | In retrieval timings, from 2026-12-31: every round shuffles the queries anew (`order_seed`), and a `tail` record covers the batches of all `orders` |
| `record: "build"` | In retrieval runs, from 2026-12-31: seconds to fit the axes (`fit_s`) and to make the index (`build_s`), timed once, and the bytes the index adds (`extra_bytes`) to the stored rows (`rows_bytes`) |
| `spec_request_steps`, `spec_accepted_drafts` | With a draft model, from 2026-12-31: verifications in the measured window, counted per request and step, and the draft tokens they accepted. Their ratio is the mean number of draft tokens kept per verification |
| `model_revision`, `draft_model`, `draft_revision` | In serving records, from 2026-12-31: the commit of the model, and of the draft model, as the local Hugging Face cache holds it |
| `verify_rows`, `verify_mismatches` | In a verify run: tokens compared with vLLM's own head in the measured window, and how many differ: a number, not a gate. In older records `verify_mismatches` is a snapshot and `two_pass_steps` counts steps, not tokens |
| `scored`, `correct`, `no_answer`, `length_stops`, `wrong_ids` | Answer accuracy against the trace's reference numbers. A text without a final `Answer:` counts as wrong |
| `power_w_mean` | Mean of NVML's power reading in the timed window, the GPU alone. Times the window's length it is the energy used in this repository (`tpc.bench.energy`); see `power_check.jsonl` for how far it agrees with the GPU's energy counter |
| `trace` | The request file. `gsm8k_200.jsonl` was used during development; `gsm8k_heldout.jsonl` and `svamp_1000.jsonl` were not |
| `states` | Where the tensors of a run came from: the model and the trace for hidden states, the embedding model and the data set for retrieval |
