# Request traces

Three fixed sets of chat requests, one JSON object per line. Every request is the same instruction followed by one
word problem. The files are inputs of record: every end-to-end record names its trace and the trace's SHA-256
(`trace`, `trace_sha256`), so do not edit them.

| File | Requests | Contents | Built by |
|---|---|---|---|
| `gsm8k_200.jsonl` | 200 | A seeded sample of the GSM8K test split. All development and tuning used this trace | `build_heldout.py --dev-out` |
| `gsm8k_heldout.jsonl` | 1,119 | The other questions of the GSM8K test split | `build_heldout.py` |
| `svamp_1000.jsonl` | 1,000 | All of SVAMP: its 300 test problems, then its 700 train problems | `build_svamp.py` |

No run before 2026-12-28 22:00 and no tuning used `gsm8k_heldout.jsonl`, and SVAMP was not used at all during
development. Use these two for results that must not depend on prompts seen during development.

| Field | Meaning |
|---|---|
| `id` | `gsm8k-<row of the test split>` or `svamp-<SVAMP id>` |
| `messages` | Chat messages sent to the model |
| `gold` | Reference answer. A run on a trace that has one is also scored against it (`tpc/e2e/score.py`) |
| `arrival_s` | Send time on the open-loop schedule: Poisson arrivals at 1.5 requests per second |
| `max_tokens` | Output limit stored with the request: 512 everywhere. `--max-tokens` of `tpc.e2e.run` overrides it unless it is 0 |
| `ignore_eos` | `false` in every request. No code here reads it |

## Rebuilding the files

All three files can be rebuilt byte for byte from the public datasets, into another directory, and compared with
`cmp`. The commands are in the docstrings of `build_heldout.py` and `build_svamp.py`. This was last checked on
2026-12-30 against revision `740312add88f` of GSM8K and `5e0bf1e5e7c0` of SVAMP.

| File | SHA-256 |
|---|---|
| `gsm8k_200.jsonl` | `fe4dc72c75cacbe7ff6abd3524c0562f1064c646b6419b704b07c496993ed29f` |
| `gsm8k_heldout.jsonl` | `4b3d7f23650ff79892c1ade96a06eb29925a33e374c74c9a2999f7a54bcc97a9` |
| `svamp_1000.jsonl` | `44e54b25b3b842c87f82a380e65f5b1da1eeba48bd4635ed0d28c704b2b8b6b5` |

## Sources

- [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), `main` config, test split, MIT licence.
- [ChilleD/SVAMP](https://huggingface.co/datasets/ChilleD/SVAMP) (Patel et al., NAACL 2021), MIT licence.
