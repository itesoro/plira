# Benchmarks

## Comparison with CVXPY

How much time does it take to allocate one more product after building the model?
The [comparison](../benchmarks/compare.py) splits a warehouse's stock of one product among four stores.
Each product has its own stock and demand forecasts. No constraints link different products.

Each store has two equally likely demand levels.
The profit per sale is 6, 4, 5 or 3.5, depending on the store.
Each unit up to the low forecast earns the full margin. Each additional unit up to the high forecast earns half the margin on average.
All eight marginal profits are distinct, so the optimal split is unique.
Both libraries solve the [same model](../examples/inventory.py) with the same inputs.
The script checks every allocation against an independent ranking of the eight profit levels before timing.

| Domain | PLiRA | CVXPY |
| --- | ---: | ---: |
| Whole units | 18.4 µs | 5.96 ms with HiGHS |
| Continuous quantities | 17.9 µs | 1.20 ms with Clarabel |

These are median times per call from Python, including updating the inputs, solving and reading all four quantities.
We prepared the input dictionaries and vectors outside the timed loops.
CVXPY reused one [parameterized problem](https://www.cvxpy.org/tutorial/dpp/index.html) per domain with `enforce_dpp=True` and `warm_start=True`.
PLiRA reused one compiled model per domain.
The comparison covers these Python interfaces and this workload. Direct solver calls, other models and other hardware can give different results.

### Startup cost

| Build the integer model and solve once in a new process | Median time |
| --- | ---: |
| PLiRA with an empty Numba cache | 15.21 s |
| PLiRA with a populated Numba cache | 506 ms |
| CVXPY with HiGHS | 24.8 ms |

Imports are excluded. The first PLiRA call compiles or loads the Numba kernel.
The script runs the integer model first, so the continuous model reuses that kernel.
The integer model saves about 5.94 ms per additional call on this machine.
Dividing the extra startup time by that saving gives a rough break-even estimate of 2,600 calls with an empty cache or 82 with a populated cache.
Measure your own loop if startup time matters.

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

Each run reports the median of 12 batch means for 256 products per batch.
The four models rotate through all four timing positions equally often.
We ran the pair of commands three times with a fresh cache directory for each pair, pinning each process to one logical CPU with `taskset` on Linux.
The table reports the median of the six runs for each model.
The speedups in the [README](../README.md#performance) use the unrounded medians (5,956.77 / 18.385 and 1,203.52 / 17.91, in microseconds).
PLiRA's integer times ranged from 16.7 to 23.2 µs and CVXPY with HiGHS ranged from 5.75 to 6.16 ms.

## Changing inputs

Run `python benchmarks/python_loop.py` for a breakdown of the Python overhead in the [four-store integer model](../benchmarks/python_loop.py).

| Work included per iteration | Median time |
| --- | ---: |
| `solve_only` calls `solver.solve(**params)` with a prepared dictionary | 16.47–17.33 µs |
| `ready` also reads the four shipments with `solution[shipments]` | 17.67–20.08 µs |
| `with_dict` also builds the dictionary from Python numbers | 17.57–19.83 µs |

Each range spans three runs. Each run takes the median of 13 batch means with 8,192 calls per batch.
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
