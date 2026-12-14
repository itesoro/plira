"""Warm Python solve time including reading all variables. Run python benchmarks/scaling.py."""

import argparse
import gc
import platform
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numba
import numpy as np

import plira as pla


def make_allocation(n, integer):
    rng = np.random.default_rng(8357 + n)
    m = pla.Model()
    cap = m.parameter("cap")
    xs = [m.variable(f"x{i}", ub=8.0, integer=integer) for i in range(n)]
    m.constraint(sum(xs) == cap)
    # Permute the variables in the objective to exercise event sorting too.
    # All marginal costs before 3 are negative and all those after 3 are positive.
    indices = rng.permutation(n)
    m.minimize(sum((1 + i / n) * abs(xs[i] - 3.0) + 0.25 * pla.relu(xs[i] - 4.75) for i in indices))
    return m, tuple(xs), {"cap": 3 * n}, (3,) * n


def make_schedule(n):
    from examples.servers import build

    model, jobs = build(n)
    # No server needs more than three jobs. The cheapest n * 2 slots are
    # precisely the first three slots on successive servers up to the total.
    params = {"queued": 2 * n, **{f"slots_{i}": 3 for i in range(n)}}
    expected = tuple(min(3, max(0, 2 * n - 3 * i)) for i in range(n))
    return model, jobs, params, expected


def make_priorities(n):
    m = pla.Model()
    xs = [m.variable(f"x{i}", ub=4, integer=True) for i in range(n)]
    m.constraint(sum(xs) == 2 * n)
    m.minimize(*(-x for x in xs))
    expected = (4,) * (n // 2) + (2,) * (n % 2) + (0,) * (n // 2)
    return m, tuple(xs), {}, expected


def measure(label, case, repeats):
    model, keys, params, expected = case
    start = perf_counter_ns()
    solver = model.compile()
    compilation = (perf_counter_ns() - start) * 1.0e-6

    def run(count):
        start = perf_counter_ns()
        for _ in range(count):
            result = solver.solve(**params)[keys]
        elapsed = perf_counter_ns() - start
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)
        return elapsed / count

    run(1)
    count = max(1, min(100_000, int(12.0e6 / max(1.0, run(3)))))
    duration = median(run(count) for _ in range(repeats))
    print(
        f"{label:<19} {len(keys):6d} {compilation:10.3f} {duration * 0.001:11.4f} "
        f"{duration / len(keys):10.2f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[2, 8, 32, 128, 512, 2048, 8192, 32768]
    )
    parser.add_argument("--repeats", type=int, default=11)
    options = parser.parse_args()
    if options.repeats < 1 or min(options.sizes) < 2:
        parser.error("need sizes >= 2 and repeats >= 1")
    print(
        platform.machine(),
        platform.python_version(),
        "numpy",
        np.__version__,
        "numba",
        numba.__version__,
    )
    print(f"{options.repeats} warm batches per model. Median time per solve.")
    print("Python loop including reading every variable in model units.")
    print("case                  vars compile_ms    solve_us ns_per_var")
    for n in (3, 4, 8, 32):
        measure("server scheduling", make_schedule(n), options.repeats)
    for n in options.sizes:
        for integer in (True, False):
            gc.collect()
            label = "integer" if integer else "continuous"
            measure(label, make_allocation(n, integer), options.repeats)
        measure("n priorities", make_priorities(n), options.repeats)


if __name__ == "__main__":
    # Allow direct execution from a checkout alongside the example models.
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
