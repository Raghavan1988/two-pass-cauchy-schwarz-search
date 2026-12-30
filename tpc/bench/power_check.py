"""
Checks the power numbers in the records against the GPU's energy counter. Every timed record carries the mean of NVML's power reading, sampled
at 10 Hz (tpc.bench.common.Monitor). NVML also keeps an energy counter (total energy consumption, millijoules since the driver
was loaded). This check compares the two on the GPU it runs on, under a steady load and at idle:

    sampled_w    mean of the power readings in the window
    counter_w    (counter at the end - counter at the start) / length of the window

and it reads the counter at several rates in between, because on the RTX 4090 Laptop GPU this was developed on (driver
580.196.07) every read of the counter adds to it: read 10 times a second it reported 1.41x the sampled power, more than the
GPU's power cap (powercheck-20261229-161606-dd994d). An L40S with driver 620.70.10 did not show this
(powercheck-20261230-010940-966e05). That is why the Monitor does not read the counter, and why energy in this repository is
sampled power times time.

The verdict compares only the windows where the counter was read twice (start and end). It is a statement about agreement of
two readings of the same sensor chain, not about the wall socket: both are the GPU alone, and neither is calibrated here.
The load is a BF16 matmul over a synthetic matrix of the Qwen3-4B head's shape. Synthetic data: only the watts matter.

    python -m tpc.bench.power_check run [--seconds 20]
    python -m tpc.bench.power_check report [--run <id>]
"""
from __future__ import annotations

import argparse
import json
import threading
import time

from tpc.bench.common import RESULTS, ac_online, append, environment, gpu_lock, run_id

OUT = RESULTS / "power_check.jsonl"
# (window name, power samples per second, counter reads per second; 0 = the counter is read only at the start and at the end)
PLAN = (("two reads", 10, 0), ("counter at 10 Hz", 10, 10), ("two reads", 10, 0), ("counter at 100 Hz", 10, 100), ("two reads", 10, 0),
        ("power at 100 Hz", 100, 0), ("two reads", 10, 0))
AGREE = 0.02      # largest |counter / sampled - 1| under load that counts as agreement. NVML states its power reading to about +/- 5%


def run(a) -> int:
    import pynvml
    import torch

    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    energy = lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(h) / 1000
    power = lambda: pynvml.nvmlDeviceGetPowerUsage(h) / 1000
    rid = run_id("powercheck")
    with gpu_lock(), torch.inference_mode():
        w = torch.randn(151936, 2560, device="cuda", dtype=torch.bfloat16)
        x = torch.randn(16, 2560, device="cuda", dtype=torch.bfloat16)
        common = {"run_id": rid, "kind": "power_check", "data": "synthetic", "window_s": a.seconds, **environment()}

        def load(seconds: float) -> None:
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                for _ in range(20):
                    torch.nn.functional.linear(x, w).float().argmax(-1)
                torch.cuda.synchronize()

        load(10)
        for busy in (True, False):
            if not busy:
                time.sleep(10)
            for name, power_hz, energy_hz in PLAN:
                stop, ps, reads = threading.Event(), [], [2]

                def sample_power():
                    while not stop.wait(1 / power_hz):
                        ps.append(power())

                def read_counter():
                    while not stop.wait(1 / energy_hz):
                        energy()
                        reads[0] += 1

                ts = [threading.Thread(target=sample_power, daemon=True)] + ([threading.Thread(target=read_counter, daemon=True)] if energy_hz else [])
                e0, t0 = energy(), time.monotonic()
                for t in ts:
                    t.start()
                load(a.seconds) if busy else time.sleep(a.seconds)
                e1, t1 = energy(), time.monotonic()
                stop.set()
                for t in ts:
                    t.join()
                rec = {**common, "state": "load" if busy else "idle", "window": name, "power_hz": power_hz, "counter_reads": reads[0], "seconds": t1 - t0,
                       "sampled_w": sum(ps) / len(ps), "counter_w": (e1 - e0) / (t1 - t0), "sample_min": min(ps), "sample_max": max(ps), "ac_online": ac_online()}
                append(OUT, rec)
                print(f"{rec['state']:<5} {name:<18} counter read {reads[0]:>5} times  sampled {rec['sampled_w']:7.2f} W  counter {rec['counter_w']:7.2f} W", flush=True)
    return report(rid)


def report(rid: str | None) -> int:
    recs = [json.loads(x) for x in OUT.read_text().splitlines()] if OUT.exists() else []
    rid = rid or (recs[-1]["run_id"] if recs else None)
    recs = [r for r in recs if r["run_id"] == rid]
    if not recs:
        print("no such run")
        return 1
    print(f"\n{rid}  {recs[0]['gpu_name']}  driver {recs[0]['driver']}  windows of {recs[0]['window_s']:.0f} s  (synthetic load)")
    print(f"{'state':<6}{'window':<19}{'counter reads':>14}{'sampled W':>11}{'counter W':>11}{'counter / sampled':>19}")
    for r in recs:
        print(f"{r['state']:<6}{r['window']:<19}{r['counter_reads']:>14}{r['sampled_w']:>11.2f}{r['counter_w']:>11.2f}{r['counter_w'] / r['sampled_w']:>19.3f}")
    two = [abs(r["counter_w"] / r["sampled_w"] - 1) for r in recs if r["state"] == "load" and r["counter_reads"] == 2]
    often = [r["counter_w"] / r["sampled_w"] for r in recs if r["state"] == "load" and r["counter_reads"] > 2]
    good = bool(two) and max(two) <= AGREE
    print(f"under load, counter read twice per window: it differs from the sampled power by at most {100 * max(two):.2f}% ({len(two)} windows)")
    print(f"under load, counter read often: it reports {min(often):.2f}x to {max(often):.2f}x the sampled power" + (": reading it changes it" if max(often) > 1 + AGREE else ""))
    print(f"METER {'AGREES' if good else 'DISAGREES'}: sampled power against the energy counter read twice, under load, limit {100 * AGREE:.0f}%")
    return int(not good)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("run", "report"))
    p.add_argument("--seconds", type=float, default=20.0, help="length of each window")
    p.add_argument("--run", "--run-id", help="report: a run id (default: the latest run)")
    a = p.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else report(a.run))


if __name__ == "__main__":
    main()
