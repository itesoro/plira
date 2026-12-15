"""Compare parameterized inventory allocations from Python after warm-up."""

import platform
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import cvxpy as cp
import numpy as np

ROWS = 256
BATCHES = 12


def cvxpy(margins, integer):
    # One vector parameter update and one solve per product.
    data = cp.Parameter(1 + 2 * len(margins))
    stock, low, high = data[0], data[1::2], data[2::2]
    shipments = cp.Variable(len(margins), integer=integer)
    sales = shipments - 0.5 * cp.pos(shipments - low)
    limits = [shipments >= 0, shipments <= high, cp.sum(shipments) <= stock]
    problem = cp.Problem(cp.Maximize(np.array(margins) @ sales), limits)
    options = dict(solver=cp.HIGHS, threads=1) if integer else dict(solver=cp.CLARABEL)

    def solve(params):
        data.value = params
        problem.solve(warm_start=True, enforce_dpp=True, **options)
        return tuple(shipments.value)

    return solve


def expected_shipments(margins, row):
    # A unit earns its full margin up to the low forecast, then half the margin.
    stock, *forecasts = row
    tiers = []
    for i, margin in enumerate(margins):
        low, high = forecasts[2 * i : 2 * i + 2]
        tiers.extend([(margin, i, low), (margin / 2, i, high - low)])
    result = np.zeros(len(margins))
    for _, i, capacity in sorted(tiers, reverse=True):
        take = min(stock, capacity)
        result[i] += take
        stock -= take
    return result


def main():
    from benchmarks.python_loop import MARGINS, inputs
    from examples.inventory import build as build_inventory

    def plira(margins, integer):
        model, shipments = build_inventory(margins, integer=integer)
        solver = model.compile()

        def solve(params):
            return solver.solve(**params)[shipments]

        return solve

    print(platform.python_version(), flush=True)
    for package in ("numpy", "numba", "cvxpy", "highspy", "clarabel"):
        print(package, version(package))

    names, rows = inputs(ROWS)
    named = [dict(zip(names, row, strict=True)) for row in rows]
    vectors = list(np.asarray(rows, dtype=float))

    # The first PLiRA model pays the cost of loading or compiling the Numba kernel.
    runs = {}
    for label, build, integer, values in (
        ("PLiRA integer", plira, True, named),
        ("CVXPY + HiGHS integer", cvxpy, True, vectors),
        ("PLiRA continuous", plira, False, named),
        ("CVXPY + Clarabel continuous", cvxpy, False, vectors),
    ):
        start = perf_counter_ns()
        solve = build(MARGINS, integer)
        solve(values[0])
        elapsed = (perf_counter_ns() - start) / 1e6
        print(f"{label} build + first call: {elapsed:.2f} ms", flush=True)
        runs[label] = solve, values, []

    # The eight distinct marginal profits give a unique optimum in both domains.
    for i, row in enumerate(rows):
        expected = expected_shipments(MARGINS, row)
        for solve, values, _ in runs.values():
            np.testing.assert_allclose(solve(values[i]), expected, rtol=0, atol=1e-6)

    # Give each solver the same number of turns in every position.
    order = list(runs.values())
    for i in range(BATCHES):
        start_at = i % len(order)
        for solve, values, samples in order[start_at:] + order[:start_at]:
            start = perf_counter_ns()
            for params in values:
                solve(params)
            samples.append((perf_counter_ns() - start) / ROWS / 1000)
    print(f"Median of {BATCHES} batches of {ROWS} calls (us per call)")
    for label, (_, _, samples) in runs.items():
        print(f"{label}: {median(samples):.2f}", flush=True)


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
