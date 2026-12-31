# Backlog

Experiments that are proposed and not scheduled. [docs/ROADMAP.md](docs/ROADMAP.md) has the open work in order, and
an entry moves there when it is picked up. Each entry gives its question, what is already measured, the steps in
order, and the rule that decides it. The rule is written before anything is run.

## 1. Large batches: does the two-pass head keep its lead at batch 32 to 128, and would a rotated first pass help there?

Proposed on 2026-12-30. Nothing in this entry has been run.

### The question

Every timing of the output head stops at batch 16. A server under load scores more rows per step than that, and
two arguments say the lead should shrink as the batch grows.

1. Weight reuse. A matmul reads its weights once for the whole batch, so the read stops being its limit and
   saving weight bytes is worth less.
2. Survivors. Each row keeps its own candidates for the second pass, and over a batch they add up. A second pass
   that works on the whole batch has to read their union.

A third argument came out of an outside discussion of these results: a rotated first pass leaves fewer survivors
per row, a small cut per row compounds over a batch, and so rotation should pay most at large batches. The
discussion proposed to compare rotated and unrotated pruning at batch 16, 32, 64 and 128.

### What is already measured

| What | Result | Record |
|---|---|---|
| Two-pass head against the BF16 head at batch 1, 4, 8, 16 | 3.37×, 3.14×, 2.98×, 2.78×. The BF16 head stays between 1,420.9 and 1,484.9 µs; the two-pass head goes from 435.7 to 534.3 µs (+23%) | `headbench-20261228-203958-9f3284` |
| The approximate INT4 head of vLLM, same batches | 386.7 to 471.1 µs (+22%): it slows as the two-pass head does | same |
| Blocks of 16 tokens that a row re-scores | 11.0 of 9,496 on average, with a long tail: p50 2, p99 159, at most 4,114. The mean per row does not grow with the batch: 11.1 at batch 1 and 8, 10.9 at batch 16 | `headcheck-20261228-203950-b1c599`, `turned-20261230-155855-6ca1b7` |
| Tokens a first pass leaves per row (1,024 states, groups of 32) | 4 bits, unrotated: 5.7. With 3 bits: unrotated 2,579.3; rotated in blocks of 128 dimensions 850.6; in blocks of 256, 604.8; all 2,560 dimensions rotated, 222.6 | `headrotate-20261228-225054-eee8f7`, `headrotate-20261228-232422-df3b7e` |
| A rotated first pass as a kernel on this head, batch 1, 8, 16 | Slower than the plain kernel at every batch size and further behind as the batch grows: 595.2, 1,173.0 and 1,848.2 µs in its best setting against 441.4, 497.6 and 531.7 µs. At batch 16 it is slower than the BF16 head (1,487.7 µs). It re-scores 769 blocks per row where the plain kernel re-scores 11 | `turned-20261230-155855-6ca1b7` |
| Many survivors per row, timed (synthetic embeddings without a planted neighbour) | With about 3,000 of 16,384 blocks re-scored per query the kernel is 2.01× faster than the BF16 scan at batch 1 and slower at batch 16 (0.72×) | `retrieval-20261230-155058-44acaa` |
| The union over a batch, counted (retrieval, 16 queries) | 233.9 passages for 14.6 per query: the survivors of different queries do not overlap, and they add 0.4 MB to a step of 434 MB | `rotation-20261230-152131-112386` |

Three facts about the kernel, from `tpc/head/kernel.py`:

- The first pass scores a tile of tokens for 16 rows at a time. A batch above 16 rows runs the tile again for the
  next 16, so the 205 MB first-pass copy is loaded once per 16 rows: four times at batch 64, which is 822 MB
  against the 778 MB that the BF16 head reads once.
- The second pass works per row. Each row re-scores its own blocks, so the work is the sum over the rows and
  nothing is shared between them.
- `tpc.bench.head run --m` takes any list of batch sizes and runs its gate for each one before it times it.

### What the survivor argument predicts from these records

If the survivors of different rows were independent, a batch of B rows with a share p per row would leave
1 − (1 − p)^B of the vocabulary in the union. The table applies that to the recorded means above. It is an
estimate under that assumption, not a measurement, and the long tail of the counts is one reason to doubt it.

| First pass (groups of 32) | Union at batch 16 | 32 | 64 | 128 | Modelled bytes per batch against unrotated 4 bits, at batch 1, 16, 32, 64, 128 |
|---|---|---|---|---|---|
| Unrotated, 4 bits | 0.06% | 0.12% | 0.24% | 0.47% | 1.00 |
| Unrotated, 3 bits | 24.0% | 42.2% | 66.6% | 88.8% | 0.85, 1.59, 2.20, 3.01, 3.72 |
| Rotated in blocks of 128, 3 bits | 8.6% | 16.4% | 30.2% | 51.3% | 0.81, 1.08, 1.34, 1.79, 2.47 |
| Rotated in blocks of 256, 3 bits | 6.2% | 12.0% | 22.5% | 40.0% | 0.80, 1.00, 1.19, 1.54, 2.10 |
| All 2,560 dimensions rotated, 3 bits | 2.3% | 4.6% | 9.0% | 17.1% | 0.79, 0.87, 0.94, 1.08, 1.34 |
| All 2,560 dimensions rotated, 3.5 bits on average | 1.0% | 1.9% | 3.8% | 7.4% | 0.87, 0.90, 0.93, 0.99, 1.10 |

Modelled bytes per batch are the first-pass copy read once plus the union re-scored in BF16.

Two things follow, and both are predictions to test.

- Rotation does cut the union at 3 bits, as the outside discussion said: 66.6% becomes 9.0% at batch 64. But the
  kernel does not run at 3 bits. Its unrotated 4-bit pass leaves 5.7 tokens per row, about 39 times fewer than the
  best rotated 3-bit plan. Against that baseline every 3-bit plan loses its saving as the batch grows, and the
  best one reads more bytes from about batch 64 on. Under the independence assumption a large batch argues
  against fewer bits, rotated or not.
- For the kernel as it is, the survivors are not the first worry. At batch 64 they come to 58 MB of BF16 rows
  (64 rows × 11.05 blocks × 16 tokens × 5,120 bytes). The first pass comes to 822 MB, because it is loaded four
  times.

### Steps

**A. Time the kernel that exists at larger batches.** No new code.

```bash
python -m tpc.bench.head run --cache cache/states_qwen3-4b.pt --m 16,17,32,33,48,64,128
```

It times the two-pass head, the BF16 head and vLLM's INT4 head, with the gate of each batch size first. Expect
about 10 minutes on the laptop: the four default batch sizes took 326 s. Read two things from it: the batch size at
which the lead over the BF16 head falls below 1.0×, if there is one, and whether the two-pass time steps up at 17,
33 and 49 rows, which would confirm that the first pass is read again for every 16 rows.

Decision, set now: a lead of 2× or more at batch 64 closes the question for this GPU. A lead below 1.0× at any
batch size up to 128 means the README has to state the batch size up to which the head is faster, and step C
opens. Anything between is reported as the measured curve. An L40S would be a paid run and comes only after the
laptop result.

**B. Count the unions instead of assuming them.** A work study without timing: the probe that made the counts
above (`python -m tpc.bench.head_bits rotate`), extended to batches. For batch 1, 8, 16, 32, 64 and 128, with
batches formed two ways (random states, which is what a server sees, and consecutive positions of one sequence,
which is what speculative verification sees), record for every plan of the table the survivors per row, their sum
and their union over the batch, with the independence estimate next to the measured union. The gate is the
probe's own: no plan may rule out the winner on any row.

Decision, set now, with the thresholds of the indexer study: rotation wins if a rotated plan reads 0.8× or less
of the modelled bytes of the unrotated 4-bit plan at batch 64, and loses at 1.0× or more. The estimate above says
it loses (1.08× for the best plan).

**C. Only if A shows the lead gone by batch 64: a first pass that reads its weights once for more than 16 rows.**
That is a kernel change, so it comes with its own gate and a passing adversarial suite before any timing. `ROUND`,
`SLACK` and `BOUND_UP` stay as they are.

**D. Only if B is a win: a rotated 3-bit first pass as a kernel.** The rotated kernel that exists stores 4-bit
groups, so this needs a 3-bit packing, its bound derived in [docs/METHOD.md](docs/METHOD.md), an enclosure test
and the adversarial suite. The work study on this head, which modelled one row at a time, closed with "about 18%
fewer modelled bytes at best; not worth a kernel on this head" (`docs/ROADMAP.md`, section 1). B would have to
overturn that.

### What it would change

- The README says how much faster the head is, measured up to batch 16. Step A either extends that range or puts a
  limit on it.
- `docs/ROADMAP.md` has two open items that this feeds: dispatch to the plain head when the first pass sees no
  clear leader, and tighter bounds through rotation before quantization.
