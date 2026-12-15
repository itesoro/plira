"""Compare warm Python calls for linear and two-tier allocation models."""

import platform
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import cvxpy as cp
import numpy as np

import plira as pla

ROWS = 64
BATCHES = 12
CAPACITY = 15


def cvxpy(margins, integer, linear):
    n = len(margins)
    data = cp.Parameter(1 if linear else 1 + 2*n)
    stock = data[0]
    shipments = cp.Variable(n, integer=integer)
    if linear:
        sales = shipments
        high = CAPACITY
    else:
        low, high = data[1::2], data[2::2]
        sales = shipments - 0.5*cp.pos(shipments - low)
    limits = [shipments >= 0, shipments <= high, cp.sum(shipments) <= stock]
    problem = cp.Problem(cp.Maximize(np.array(margins) @ sales), limits)
    options = dict(solver=cp.HIGHS, threads=1) if integer else dict(solver=cp.CLARABEL)

    def solve(params):
        data.value = params
        problem.solve(warm_start=True, enforce_dpp=True, **options)
        return tuple(shipments.value)

    return solve


def plira(margins, integer, linear):
    if linear:
        model = pla.Model()
        stock = model.parameter("stock")
        shipments = tuple(
            model.variable(f"ship_{i}", ub=CAPACITY, integer=integer)
            for i in range(len(margins))
        )
        model.constraint(sum(shipments) <= stock)
        profit = sum(margin*x for margin, x in zip(margins, shipments, strict=True))
        model.minimize(-profit)
    else:
        from examples.inventory import build

        model, shipments = build(margins, integer=integer)

    solver = model.compile()

    def solve(params):
        return solver.solve(**params)[shipments]

    return solve


def expected_shipments(margins, row):
    stock, *forecasts = row
    tiers = []
    for i, margin in enumerate(margins):
        if forecasts:
            low, high = forecasts[2*i : 2*i + 2]
            tiers.extend([(margin, i, low), (margin / 2, i, high - low)])
        else:
            tiers.append((margin, i, CAPACITY))
    result = np.zeros(len(margins))
    for _, i, capacity in sorted(tiers, reverse=True):
        take = min(stock, capacity)
        result[i] += take
        stock -= take
    return result


def check_result(values, margins, row, expected, integer):
    x = np.asarray(values)
    stock, *forecasts = row
    high = forecasts[1::2] if forecasts else CAPACITY

    def profit(q):
        sales = q
        if forecasts:
            sales = q - 0.5*np.maximum(q - forecasts[::2], 0)
        return np.dot(margins, sales)

    # Integral inputs and distinct tier prices give a unique integral optimum.
    np.testing.assert_allclose(x, expected, rtol=0, atol=1e-6 if integer else 1e-4)
    np.testing.assert_allclose(profit(x), profit(expected), rtol=1e-7, atol=1e-6)
    if x.min() < -1e-6 or (x - high).max() > 1e-6 or x.sum() > stock + 1e-6:
        raise AssertionError("allocation violates a bound or the stock limit")


def compare(margins, linear):
    from benchmarks.python_loop import inputs

    names, rows = inputs(ROWS, len(margins), linear=linear)
    named = [dict(zip(names, row, strict=True)) for row in rows]
    vectors = list(np.asarray(rows, dtype=float))
    cost = "linear" if linear else "two-tier"
    print(f"{cost} variables={len(margins)} parameters={len(names)}", flush=True)

    runs = {}
    for label, build, integer, values in (
        ("PLiRA integer", plira, True, named),
        ("CVXPY + HiGHS integer", cvxpy, True, vectors),
        ("PLiRA continuous", plira, False, named),
        ("CVXPY + Clarabel continuous", cvxpy, False, vectors),
    ):
        start = perf_counter_ns()
        solve = build(margins, integer, linear)
        solve(values[0])
        elapsed = (perf_counter_ns()-start) / 1e6
        print(f"{label} build + first call: {elapsed:.2f} ms", flush=True)
        runs[label] = solve, values, integer, []

    for i, row in enumerate(rows):
        expected = expected_shipments(margins, row)
        for label, (solve, values, integer, _) in runs.items():
            try:
                check_result(solve(values[i]), margins, row, expected, integer)
            except AssertionError as error:
                raise AssertionError(f"{label}, input {i}") from error

    # Give each solver the same number of turns in every position.
    order = list(runs.values())
    for i in range(BATCHES):
        start_at = i % len(order)
        for solve, values, _, samples in order[start_at:] + order[:start_at]:
            start = perf_counter_ns()
            for params in values:
                solve(params)
            samples.append((perf_counter_ns()-start) / ROWS / 1000)
    print(f"Median of {BATCHES} batches of {ROWS} calls (us per call)")
    for label, (_, _, _, samples) in runs.items():
        print(f"{label}: {median(samples):.2f}", flush=True)


def main():
    from benchmarks.python_loop import MARGINS

    print(platform.python_version(), flush=True)
    for package in ("numpy", "numba", "cvxpy", "highspy", "clarabel"):
        print(package, version(package))

    for n in (4, 32, 256):
        if n == len(MARGINS):
            margins = MARGINS
        else:
            # Odd margins never coincide with another tier's half margin.
            margins = np.random.default_rng(n).permutation(range(1, 2*n, 2)).tolist()
        for linear in (False, True):
            compare(margins, linear)


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
