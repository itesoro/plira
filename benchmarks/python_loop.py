"""Time one public Solver.solve() call per iteration of an ordinary Python loop."""

import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

SERVERS = 4
COUNT = 8192
REPEATS = 13


def inputs():
    """Vary the number of queued jobs and the free slots on each server."""
    rng = np.random.default_rng(3783)
    queued = rng.integers(0, 10 * SERVERS + 1, COUNT)
    slots = rng.integers(0, 16, (COUNT, SERVERS))
    keys = ("queued", *(f"slots_{i}" for i in range(SERVERS)))
    return keys, np.column_stack((queued, slots)).tolist()


def main():
    from examples.servers import build

    model, jobs = build(SERVERS)
    solver = model.compile()
    keys, rows = inputs()
    named = [dict(zip(keys, row, strict=True)) for row in rows]

    # Warm up and verify the schedules outside the timed loops.
    for row, params in zip(rows, named, strict=True):
        queued, *slots = row
        counts = solver.solve(**params)[jobs]
        assert sum(counts) == min(queued, sum(slots))
        assert all(0 <= n <= cap for n, cap in zip(counts, slots, strict=True))

    def solve_only():
        for params in named:
            solver.solve(**params)

    def ready():
        for params in named:
            solver.solve(**params)[jobs]

    def with_dict():
        for row in rows:
            params = dict(zip(keys, row, strict=True))
            solver.solve(**params)[jobs]

    print(f"{REPEATS} warm batches of {COUNT} Python calls with changing inputs")
    runs = (solve_only, ready, with_dict)
    times = {run: [] for run in runs}
    for i in range(REPEATS):
        for run in runs[i % 3 :] + runs[: i % 3]:
            start = perf_counter_ns()
            run()
            times[run].append((perf_counter_ns() - start) / COUNT / 1000)
    for run, samples in times.items():
        us = median(samples)
        print(f"{run.__name__:10s} {us:.2f} us/call, {1e6 / us:,.0f} calls/s")

    # Measure per-call latency separately so the timer doesn't affect the throughput run.
    durations = []
    for _ in range(4):
        for params in named:
            start = perf_counter_ns()
            solver.solve(**params)[jobs]
            durations.append(perf_counter_ns() - start)
    p50, p95, p99 = np.percentile(durations, [50, 95, 99]) / 1000
    print(f"ready      p50 {p50:.2f} us, p95 {p95:.2f} us, p99 {p99:.2f} us")


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
