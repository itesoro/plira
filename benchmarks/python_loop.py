"""Time one public Solver.solve() call per iteration of an ordinary Python loop."""

import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

MARGINS = (6, 4, 5, 3.5)
COUNT = 8192
REPEATS = 13


def inputs(count, n, *, linear=False):
    """Vary stock and, for two-tier costs, both forecasts per store."""
    rng = np.random.default_rng(3783)
    stock = rng.integers(0, 15*n + 1, count)
    keys = ["stock"]
    if linear:
        return keys, stock[:, None].tolist()
    columns = [stock]
    for i in range(n):
        low = rng.integers(0, 11, count)
        high = low + rng.integers(1, 16, count)
        keys.extend([f"low_{i}", f"high_{i}"])
        columns.extend([low, high])
    return keys, np.column_stack(columns).tolist()


def main():
    from examples.inventory import build

    model, shipments = build(MARGINS)
    solver = model.compile()
    keys, rows = inputs(COUNT, len(MARGINS))
    named = [dict(zip(keys, row, strict=True)) for row in rows]

    # Warm up and verify the shipments outside the timed loops.
    for row, params in zip(rows, named, strict=True):
        stock, high = row[0], row[2::2]
        counts = solver.solve(**params)[shipments]
        assert sum(counts) == min(stock, sum(high))
        assert all(0 <= n <= cap for n, cap in zip(counts, high, strict=True))

    def solve_only():
        for params in named:
            solver.solve(**params)

    def ready():
        for params in named:
            solver.solve(**params)[shipments]

    def with_dict():
        for row in rows:
            params = dict(zip(keys, row, strict=True))
            solver.solve(**params)[shipments]

    print(f"{REPEATS} warm batches of {COUNT} Python calls with changing inputs")
    runs = (solve_only, ready, with_dict)
    times = {run: [] for run in runs}
    for i in range(REPEATS):
        for run in runs[i % 3 :] + runs[: i % 3]:
            start = perf_counter_ns()
            run()
            times[run].append((perf_counter_ns()-start) / COUNT / 1000)
    for run, samples in times.items():
        us = median(samples)
        print(f"{run.__name__:10s} {us:.2f} us/call, {1e6 / us:,.0f} calls/s")

    # Measure per-call latency separately so the timer doesn't affect the throughput run.
    durations = []
    for _ in range(4):
        for params in named:
            start = perf_counter_ns()
            solver.solve(**params)[shipments]
            durations.append(perf_counter_ns() - start)
    p50, p95, p99 = np.percentile(durations, [50, 95, 99]) / 1000
    print(f"ready      p50 {p50:.2f} us, p95 {p95:.2f} us, p99 {p99:.2f} us")


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
