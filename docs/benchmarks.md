# Benchmarks

## Comparison with CVXPY

The [comparison](../benchmarks/compare.py) measures one Python call to update the parameters, solve and read all variables.
Both libraries reuse their models. Input dictionaries and vectors are prepared before timing.
CVXPY uses a single vector parameter with `enforce_dpp=True` and `warm_start=True`.
The ratios below compare the Python interfaces on these models. They exclude startup and depend on the hardware, inputs and solver.

Each model maximizes profit on `n` bounded quantities subject to one limit on their sum.

- **Linear.** Each quantity ranges from 0 to 15 and has a fixed profit per unit. Only the sum limit varies.
- **Two linear pieces per variable.** The profit per extra unit halves above a threshold. The sum limit, each threshold and each upper bound vary, giving `2*n + 1` parameters. This is the [inventory example](../examples/inventory.py) with two equally likely demand levels per store.

The two families differ in both cost structure and number of parameters. Their timing difference combines both effects.
All limits and breakpoints are integers. The continuous optima happen to be integral, so these results cover models where requiring whole units leaves the optimum unchanged.
Each tier has a distinct marginal profit. Before measuring warm calls, the script checks every input against an independent ranking of the tiers. It verifies the allocation, feasibility and profit.

### Continuous variables

| Variables | Cost per variable | Parameters | PLiRA | CVXPY + Clarabel | Speedup |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4 | Linear | 1 | 13.42 µs | 1.385 ms | 103.3× |
| 4 | Two pieces | 9 | 28.24 µs | 1.478 ms | 52.3× |
| 32 | Linear | 1 | 24.80 µs | 1.556 ms | 62.8× |
| 32 | Two pieces | 65 | 106.20 µs | 1.855 ms | 17.5× |
| 256 | Linear | 1 | 95.83 µs | 3.111 ms | 32.5× |
| 256 | Two pieces | 513 | 816.04 µs | 5.111 ms | 6.3× |

### Integer variables

| Variables | Cost per variable | Parameters | PLiRA | CVXPY + HiGHS | Speedup |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4 | Linear | 1 | 14.22 µs | 1.713 ms | 120.5× |
| 4 | Two pieces | 9 | 25.43 µs | 6.764 ms | 266.0× |
| 32 | Linear | 1 | 26.72 µs | 1.849 ms | 69.2× |
| 32 | Two pieces | 65 | 112.19 µs | 5.477 ms | 48.8× |
| 256 | Linear | 1 | 84.89 µs | 2.602 ms | 30.6× |
| 256 | Two pieces | 513 | 844.08 µs | 13.011 ms | 15.4× |

### Startup cost

The first comparison builds the integer model with four variables and nine parameters, then solves it once.
Each run starts a new Python process. Both libraries and the inputs are ready before timing starts. Each library builds its first model from scratch, PLiRA first and CVXPY second.
The first PLiRA call compiles or loads the Numba kernel. Later models in the process reuse it.

| Build and solve once | Median |
| --- | ---: |
| PLiRA with an empty Numba cache | 18.00 s |
| PLiRA with a populated Numba cache | 616 ms |
| CVXPY with HiGHS | 27.4 ms |

On this model, PLiRA saved about 6.74 ms per additional call.
Dividing the startup difference by this saving puts the break-even point at roughly 2,700 calls with an empty cache or 88 with a populated cache.
Use the startup cost and per-call savings for your own workload to estimate the benefit of switching.

### Reproduce the comparison

We used one logical CPU on an Intel Xeon Platinum 8375C, Python 3.14.3, NumPy 2.5.5 and Numba 0.68.1.
From a checkout in a fresh virtual environment, run the following commands.
The CVXPY packages are needed only for this comparison.

```sh
python -m pip install . numpy==2.5.5 numba==0.68.1 cvxpy==1.9.4 highspy==1.16.1 clarabel==0.11.1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="$(mktemp -d)"
python benchmarks/compare.py
python benchmarks/compare.py
```

For each model, the script replays the same batch of 64 seeded input rows 12 times.
The four combinations of library and variable type rotate through all four timing positions equally often.
Each run reports the median of the 12 batch means in microseconds per call.
We ran the pair of commands three times with a fresh cache directory per pair and pinned each process to one logical CPU with `taskset` on Linux.
The [README](../README.md#performance) and tables above use the median of six runs per model for warm timings. Speedups divide CVXPY time by PLiRA time before rounding.
Startup medians use all six runs for CVXPY and three runs per cache state for PLiRA.

## Changing inputs

Run `python benchmarks/python_loop.py` for a breakdown of the Python overhead in the [integer model with four variables and nine parameters](../benchmarks/python_loop.py).

| Work included per iteration | Median time |
| --- | ---: |
| `solve_only` calls `solver.solve(**params)` with a prepared dictionary | 16.47–17.33 µs |
| `ready` also reads the four shipments with `solution[shipments]` | 17.67–20.08 µs |
| `with_dict` also builds the dictionary from Python numbers | 17.57–19.83 µs |

These independent timings come from three runs of the Python loop benchmark. Each run takes the median of 13 batch means with 8,192 calls per batch.
In a separate measurement of 32,768 individual `ready` calls per run, the 95th percentile was 32–34 µs and the 99th percentile was 35–48 µs.

## Scaling

```sh
python benchmarks/scaling.py
python benchmarks/scaling.py --sizes 2 32 512 --repeats 5
```

The [scaling benchmark](../benchmarks/scaling.py) times `solver.solve(**params)[keys]` in a Python loop with fixed inputs.
Each iteration includes reading all variables in model units.
The script reports model compilation time separately.

The continuous and integer models have a fixed total, bounds and two penalty terms per variable.
The terms appear in a shuffled order.
In the model with `n` priorities, each objective maximizes one integer variable subject to a fixed total.
The table gives the median of 11 batch means for each model.

| Variables | Continuous | Integer | `n` priorities |
| ---: | ---: | ---: | ---: |
| 2 | 9.15 µs | 14.26 µs | 7.84 µs |
| 32 | 20.69 µs | 24.69 µs | 21.82 µs |
| 512 | 231 µs | 300 µs | 345 µs |
| 2,048 | 1.53 ms | 1.72 ms | 1.36 ms |
| 8,192 | 6.61 ms | 6.53 ms | 7.46 ms |
| 32,768 | 20.32 ms | 27.85 ms | 32.05 ms |

See the [algorithm analysis](algorithm.md#cost-of-one-solve) for the complexity bound and its assumptions.
