"""
FAISS's exact GPU search (GpuIndexFlatIP), driven by tpc.bench.faiss_cmp from a second environment: FAISS's GPU build links
CUDA 12 libraries and the pinned torch is a CUDA 13 build, so the two do not share a process. This file imports nothing from
the package and needs only faiss-gpu and numpy:

    uv venv --python 3.12 .venv-faiss && uv pip install --python .venv-faiss/bin/python faiss-gpu==1.16.1 numpy==2.3.5

It reads one JSON command per line on stdin and answers each with one JSON line on stdout:
    {"do": "ids", "m": 16}                                   ids of every query, searched in batches of m, per index
    {"do": "time", "impl": "faiss-fp32", "m": 1, "round": 0, "warm": 1, "seconds": 3}
                                                             blocking searches, host memory in, host memory out. Answers the
                                                             calls made and t0, t1 on CLOCK_MONOTONIC, which the parent's power
                                                             monitor shares
    {"do": "quit"}
Two indexes over the same rows: "faiss-fp32" stores FP32, "faiss-fp16" stores FP16 (GpuIndexFlatConfig.useFloat16).
"""
import json
import sys
import time

import faiss
import numpy as np


def say(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main() -> None:
    corpus, queries, batches = sys.argv[1:4]
    w, x, pick = np.load(corpus, mmap_mode="r"), np.load(queries).astype(np.float32), np.load(batches)
    res, index, build = faiss.StandardGpuResources(), {}, {}
    for name, f16 in (("faiss-fp32", False), ("faiss-fp16", True)):
        cfg = faiss.GpuIndexFlatConfig()
        cfg.device, cfg.useFloat16 = 0, f16
        t0 = time.perf_counter()
        index[name] = faiss.GpuIndexFlatIP(res, int(w.shape[1]), cfg)
        for i in range(0, len(w), 131072):
            index[name].add(np.ascontiguousarray(w[i:i + 131072], dtype=np.float32))
        index[name].search(x[:1], 1)                                  # returns when the rows are on the GPU
        build[name] = time.perf_counter() - t0                        # the first index also pays for the page cache of the file
    say({"ready": True, "faiss": faiss.__version__, "numpy": np.__version__, "rows": int(index["faiss-fp32"].ntotal), "build_s": build})
    for line in sys.stdin:
        cmd = json.loads(line)
        if cmd["do"] == "quit":
            break
        if cmd["do"] == "ids":
            m = cmd["m"]
            say({name: np.concatenate([ix.search(x[i:i + m], 1)[1].ravel() for i in range(0, len(x), m)]).tolist() for name, ix in index.items()})
        elif cmd["do"] == "time":
            ix, qs = index[cmd["impl"]], [np.ascontiguousarray(x[b]) for b in pick[f"m{cmd['m']}r{cmd['round']}"]]
            for seconds in (cmd["warm"], cmd["seconds"]):
                n, t0, each = 0, time.monotonic(), []
                while time.monotonic() - t0 < seconds:
                    for q in qs:                                      # whole passes over every query
                        c0 = time.perf_counter()
                        ix.search(q, 1)
                        each.append((time.perf_counter() - c0) * 1e6)
                    n += len(qs)
                t1 = time.monotonic()
            say({"calls": n, "t0": t0, "t1": t1, "each_us": each})


if __name__ == "__main__":
    main()
