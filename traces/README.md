# Request traces

`gsm8k_200.jsonl` holds 200 questions from the GSM8K test split (seeded sample, seed 0) with Poisson arrival times at
1.5 requests per second and an output limit of 512 tokens. It is the trace the earlier output-head project used, kept
byte for byte so results stay comparable.

| Field | Meaning |
|---|---|
| `id` | Question id |
| `messages` | Chat messages sent to the model |
| `gold` | Reference answer, not used by the latency runs |
| `arrival_s` | Send time on the open-loop schedule |
| `max_tokens` | Output limit |

`gsm8k_heldout.jsonl` holds the other 1,119 questions of the GSM8K test split in the same format. No run before
2026-12-28 22:00 and no tuning used them: use this file for results that must not depend on prompts seen during
development. `build_heldout.py` wrote it, and first checked that it rebuilds the 200 requests above exactly.

Source: [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), `main` config, test split, MIT licence.
Do not regenerate or edit the file: every recorded run names its SHA-256.
