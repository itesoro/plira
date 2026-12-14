# PLiRA

[![CI](https://img.shields.io/github/actions/workflow/status/itesoro/plira/tests.yml?branch=master&event=push&label=CI)](https://github.com/itesoro/plira/actions/workflows/tests.yml)
[![Version on master](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2Fitesoro%2Fplira%2Fmaster%2Fpyproject.toml&query=%24.project.version&label=master&color=blue)](https://github.com/itesoro/plira/blob/master/pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://github.com/itesoro/plira/blob/master/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/itesoro/plira/blob/master/LICENSE)

Allocate a limited resource across competing requests in Python.
PLiRA minimizes convex piecewise-linear costs on continuous or discrete quantities.
Compile a model once, then solve it again as demand and capacity change.

> We share PLiRA as is and have no plans for ongoing maintenance.
> We do not provide user support or accept [external pull requests](https://github.com/itesoro/plira/blob/master/.github/CONTRIBUTING.md).

[Quick start](https://github.com/itesoro/plira#quick-start) · [Examples](https://github.com/itesoro/plira#examples) · [API](https://github.com/itesoro/plira/blob/master/API.md) · [Benchmarks](https://github.com/itesoro/plira/blob/master/benchmarks/README.md)

## Quick start

Add PLiRA to a [uv](https://docs.astral.sh/uv/) project with Python 3.10 or later.
This URL pins the source to a specific GitHub commit.

```sh
uv add --raw 'plira @ https://github.com/itesoro/plira/archive/62df4ed32f3c84a24f437b3c4d8af7b8d47f300d38c3b9edd9cbd7a6ffc57b38.zip'
```

Commit `uv.lock` and use `uv sync --locked` to reproduce the installation.
For a [published release](https://github.com/itesoro/plira/releases), use the wheel URL from its assets in place of the ZIP URL.

<details>
<summary>Using <code>setup.cfg</code></summary>

```ini
[options]
install_requires =
    plira @ https://github.com/itesoro/plira/archive/62df4ed32f3c84a24f437b3c4d8af7b8d47f300d38c3b9edd9cbd7a6ffc57b38.zip
```

</details>

Two classes share a lab for four hours.
The first class requests 1.5 hours and has priority.
The second can use any remaining time.
Bookings start and end on quarter hours.

```python
import plira as pla

m = pla.Model()
hours = m.parameter("hours")
request = m.parameter("request")
first = m.variable("first", ub=request, step=0.25)
second = m.variable("second", ub=hours, step=0.25)
m.constraint(first + second <= hours)
m.minimize(-first, -second)

solver = m.compile()
today = solver.solve(hours=4, request=1.5)
print(today[first, second])  # (1.5, 2.5)

tomorrow = solver.solve(hours=2, request=1.1)
print(tomorrow[first, second])  # (1.0, 1.0)
```

PLiRA minimizes the objectives from left to right.
Minimizing `-first` gives the first class as much time as its request allows.
Tomorrow, 1.25 hours would exceed the request, so the first class gets one hour.
The second objective assigns the remaining hour.

Earlier solutions keep their values, so `today[first + second]` still gives `4.0`.

## Examples

- [Book lab time](https://github.com/itesoro/plira/blob/master/examples/compiled.py) for several days with one solver.
- [Schedule jobs on servers](https://github.com/itesoro/plira/blob/master/examples/servers.py) by maximizing throughput first and minimizing energy use second.
- [Model uncertain quantities](https://github.com/itesoro/plira/blob/master/docs/usage.md#uncertain-quantities) with constraints that hold even if only part of each allocation is used.

## Which models work?

PLiRA supports linear costs and penalties such as `abs(x - 3)` and `pla.relu(x - 3)`.
Penalties involving several variables must use the same signed sum across all objectives.
You can also impose hard limits on disjoint parts of that sum.

Read each row independently. Variables range from 0 to 10 and are continuous unless specified.
Use `m.minimize(0)` in rows that specify only constraints.

| Given | Supported | Rejected by `m.compile()` |
| --- | --- | --- |
| A cost of `abs(x + y - 4)` | Add `pla.relu(x + y - 6)` | Add `pla.relu(y + z - 6)` |
| A cost of `abs(x + y + z - 8)` | Limit `x + y <= 4` | Add the penalty `pla.relu(x + y - 4)` |
| A total `x + y + z + w == 8` and a limit `x + y <= 5` | Limit `z + w <= 5` | Limit `y + z <= 5` |
| A weighted difference as the cost | `abs(2*x - 2*y)` | `abs(2*x - 3*y)` |
| A cost of `abs(x + 2*y - 6)` | `step=0.5` for `x`, `step=0.25` for `y` | `step=0.5` for both |
| `x + y == 5` with integer `x` | Integer `y` | Continuous `y` |

A shared sum requires equal coefficient magnitudes after accounting for the grid steps.
For `x + 2*y`, a step of 0.5 in `x` changes the sum by the same amount as a step of 0.25 in `y`.

The rejected models raise `pla.UnsupportedModel` before solving.
See the [full rules](https://github.com/itesoro/plira/blob/master/API.md#supported-models) and [how to compile variants](https://github.com/itesoro/plira/blob/master/docs/usage.md#compile-variants).

## Performance

On one Intel Xeon Platinum 8375C CPU core, scheduling jobs on four servers took **16–19 µs per call** from Python, including reading all four results.
The queue length and server capacities varied between calls.
The [benchmark](https://github.com/itesoro/plira/blob/master/benchmarks/README.md) includes the code, timings at larger sizes and the cost of building the input dictionary.
The first call also pays for Numba compilation, so measure cold starts separately if you solve only once.

After warm-up, a solve takes `O(p + N log N)` time for `p` input values and scalar operations and `N` entries in the compiled model.
The number of possible grid values does not affect that bound.

[Usage guide](https://github.com/itesoro/plira/blob/master/docs/usage.md) · [Public contract](https://github.com/itesoro/plira/blob/master/API.md) · [Algorithm](https://github.com/itesoro/plira/blob/master/ALGORITHM.md) · [Development](https://github.com/itesoro/plira/blob/master/docs/development.md)
