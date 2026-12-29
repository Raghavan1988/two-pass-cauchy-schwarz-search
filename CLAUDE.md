# CLAUDE.md

@AGENTS.md

## Claude Code specifics

- **Read first:** `AGENTS.md`, then `docs/METHOD.md`, then the last entries of `worklog.md`. Continue from the first open
  item in `docs/ROADMAP.md`. Do not redo finished steps.
- **Long GPU runs go in the background** (`run_in_background`). You are notified when they exit, so do not poll in a
  loop. While a timed run is going, write code or documents, but start no second GPU process and no heavy CPU job
  (installs, downloads, the test suite): both distort the timings.
- **Gate before speed.** Run the correctness check of a path before its benchmark, and read the gate line first. If a
  gate fails, report that and stop: a speed number from a failed gate is worthless.
- **Numbers in replies** come from `results/*.jsonl` only. Quote the run id. Say plainly when something is slower, when a
  gate fails, or when the data was synthetic.
- **sudo:** only `sudo -n nvidia-smi ...`, and only through `--clock` on the benchmarks, which releases the clock
  itself. If a pinned run was killed, run `sudo -n nvidia-smi -rgc` before anything else. Never edit `/etc/sudoers*`.
- **Cloud:** the Modal smoke test (`modal run cloud/modal_app.py`) may be run when asked. Any other paid run (a full
  tier, a larger GPU, a rented pod) needs the user's go-ahead for that specific run, with its expected cost stated.
  Never upload `cache/`, `results/raw/` or private notes.
- **Private notes** (`*.local.md` and the git-ignored brief in the repo root) are never committed, quoted or uploaded.
- **Commits:** only when the user asks. Never commit `.venv/`, `cache/`, model weights or server logs.
- **Ask the user** for: paid cloud runs, anything that weakens a bound or a gate, deleting results, and any claim of
  novelty. Make every other call yourself and note it in `worklog.md`.
