# Solve times from Python

Use these measurements to estimate the cost of solving a model repeatedly with new inputs.
The timings include the Python call and exclude building the model, compiling it and the first call that triggers Numba compilation.
These runs used one logical CPU on an Intel Xeon Platinum 8375C with Python 3.14.3, NumPy 2.4.3 and Numba 0.64.0.
Timings depend on the machine and its load.

## Changing inputs

Run `python benchmarks/python_loop.py` from a checkout after installing PLiRA.
The [benchmark](python_loop.py) assigns queued jobs to four [servers](../examples/servers.py).
Each job needs one slot. First run as many jobs as possible, then minimize energy use.
The number of queued jobs and the four capacities change between calls.

| Work included per iteration | Median time |
| --- | ---: |
| `solve_only` calls `solver.solve(**params)` with a prepared dictionary | 14.74–18.13 µs |
| `ready` also reads the four job counts with `solution[jobs]` | 16.42–18.68 µs |
| `with_dict` also builds the dictionary from Python numbers | 17.20–19.01 µs |

Each range spans three runs. Each run takes the median of 13 batch means with 8,192 calls per batch.
In a separate measurement of 32,768 individual `ready` calls per run, the 95th percentile was 27–32 µs and the 99th percentile was 38–46 µs.

## Scaling

```sh
python benchmarks/scaling.py
python benchmarks/scaling.py --sizes 2 32 512 --repeats 5
```

The [scaling benchmark](scaling.py) times `solver.solve(**params)[keys]` in a Python loop with fixed inputs.
Each iteration includes reading all variables in model units.
The script reports model compilation time separately.
The tables give the median of 11 batch means for each model.

In the scheduling model each server has three slots.
For `n` servers there are `2n` jobs, so capacity is available on more than one server.

| Servers | Time per call |
| ---: | ---: |
| 3 | 14.57 µs |
| 4 | 15.61 µs |
| 8 | 21.95 µs |
| 32 | 58.14 µs |

The continuous and integer models have a fixed total, bounds and two penalty terms per variable.
The terms appear in a shuffled order.
In the model with `n` priorities, each objective maximizes one integer variable subject to a fixed total.

| Variables | Continuous | Integer | `n` priorities |
| ---: | ---: | ---: | ---: |
| 2 | 9.76 µs | 15.54 µs | 8.39 µs |
| 32 | 22.10 µs | 37.69 µs | 22.27 µs |
| 512 | 260 µs | 432 µs | 319 µs |
| 2,048 | 1.12 ms | 2.24 ms | 1.41 ms |
| 8,192 | 4.83 ms | 7.03 ms | 6.45 ms |
| 32,768 | 23.66 ms | 32.90 ms | 33.30 ms |

See the [algorithm analysis](../ALGORITHM.md#cost-of-one-solve) for the complexity bound and its assumptions.
