# PLiRA

[![CI](https://img.shields.io/github/actions/workflow/status/itesoro/plira/tests.yml?branch=master&event=push&label=CI)](https://github.com/itesoro/plira/actions/workflows/tests.yml)
[![Latest release](https://img.shields.io/github/v/release/itesoro/plira)](https://github.com/itesoro/plira/releases/latest)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://github.com/itesoro/plira/blob/master/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/itesoro/plira/blob/master/LICENSE)

**PLiRA is a Python solver for allocating scarce resources at minimum cost or maximum profit.**
It works best when you repeatedly solve the same model with one shared total and a linear or convex piecewise-linear cost for each choice.

For example, a warehouse must decide how many units of each of 10,000 products to send to each store.
If the products ship independently, compile one model and solve it for each product's available stock and demand forecasts.
If all products going to a store must also fit in one truck, the stock and truck limits overlap. That joint problem needs a more general solver.

## Performance

Each Python call split one product across four stores and returned all four shipment quantities.
Both libraries reused their models as stock and demand changed.

| Time per call after warm-up | PLiRA | CVXPY (`warm_start=True`) | Speedup on this model |
| --- | ---: | ---: | ---: |
| Whole units | **18.4 µs** | 5.96 ms with HiGHS | 324× |
| Continuous quantities | **17.9 µs** | 1.20 ms with Clarabel | 67× |

**For short runs, startup can outweigh the savings.** Building the integer model and solving it once took PLiRA 15.2 s with an empty Numba cache or 0.51 s with a populated cache.
On this workload the [estimated break-even point](https://github.com/itesoro/plira/blob/master/benchmarks/README.md#startup-cost) was about 2,600 calls with an empty cache and 82 with a populated cache.

[Supported models](https://github.com/itesoro/plira#which-models-work) · [Benchmark code and results](https://github.com/itesoro/plira/blob/master/benchmarks/README.md#comparison-with-cvxpy) · [API](https://github.com/itesoro/plira/blob/master/API.md)

## Quick start

Install the [v0.4.0 wheel](https://github.com/itesoro/plira/releases/tag/v0.4.0) with Python 3.10 or later.

```sh
uv add --raw 'plira @ https://github.com/itesoro/plira/releases/download/v0.4.0/plira-0.4.0-py3-none-any.whl'
```

<details>
<summary>Using <code>pip</code> or <code>setup.cfg</code></summary>

```sh
python -m pip install 'https://github.com/itesoro/plira/releases/download/v0.4.0/plira-0.4.0-py3-none-any.whl'
```

```ini
[options]
install_requires =
    plira @ https://github.com/itesoro/plira/releases/download/v0.4.0/plira-0.4.0-py3-none-any.whl
```

</details>

### Where should the next unit go?

A warehouse has eight units of a product left. Each store has two equally likely levels of demand.
Unsold units earn nothing.

| Store | Profit per sale | Low demand | High demand |
| --- | ---: | ---: | ---: |
| A | $6 | 3 | 9 |
| B | $4 | 5 | 8 |

A earns $6 on each of its first three units. Its fourth unit sells only half the time, so it earns $3 on average.
B can sell five units for a guaranteed $4 each. The best split is **3 to A and 5 to B**.

```python
import plira as pla

m = pla.Model()
stock = m.parameter("stock")
a = m.variable("a", ub=9, integer=True)
b = m.variable("b", ub=8, integer=True)
m.constraint(a + b <= stock)

# Each unit above the low forecast has a 50% chance of going unsold.
sales_a = a - 0.5 * pla.relu(a - 3)
sales_b = b - 0.5 * pla.relu(b - 5)
profit = 6 * sales_a + 4 * sales_b
m.minimize(-profit)

solver = m.compile()
print(solver.solve(stock=8)[a, b, profit])   # (3, 5, 38.0)
print(solver.solve(stock=10)[a, b, profit])  # (5, 5, 44.0)
```

Both extra units go to A. They have the same chance of selling at either store and A earns more per sale. The [full example](https://github.com/itesoro/plira/blob/master/examples/inventory.py) lets you change the forecasts for every product without recompiling.

## Which models work?

Variables can be continuous, integer or restricted to a fixed step such as `0.25`.
PLiRA supports linear costs and convex piecewise-linear penalties such as `abs(x - 3)` and `pla.relu(x - 3)`.
Several variables can share a signed total such as `x + y - z`.
You can put hard limits on disjoint groups within that total.
All penalties involving several variables must use the same total, up to scale and offset.
Quadratic costs such as `x**2` are outside the supported class.

`m.compile()` raises `pla.UnsupportedModel` for unsupported combinations of sums, group limits and grid steps.
There is no fallback to another optimizer.

<details>
<summary>Compare six pairs of supported and rejected models</summary>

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

</details>

For a compiled model, the worst-case solve time is [`O(p + N log N)`](https://github.com/itesoro/plira/blob/master/ALGORITHM.md#cost-of-one-solve) for `p` inputs and scalar operations and `N` entries in the compiled model.
The number of possible grid values does not affect that bound.

- [Check the exact modeling rules](https://github.com/itesoro/plira/blob/master/API.md#supported-models) or [compile separate variants](https://github.com/itesoro/plira/blob/master/docs/usage.md#compile-variants).
- [Honor existing orders before maximizing profit](https://github.com/itesoro/plira/blob/master/docs/usage.md#priorities-and-costs) with multiple objectives in priority order.
- [Keep a limit valid under partial use](https://github.com/itesoro/plira/blob/master/docs/usage.md#uncertain-quantities) with `robust=True`.

## Project status

We share PLiRA as is and have no plans for ongoing maintenance.
We do not provide user support or accept [external pull requests](https://github.com/itesoro/plira/blob/master/.github/CONTRIBUTING.md).

[Public API](https://github.com/itesoro/plira/blob/master/API.md) · [Examples](https://github.com/itesoro/plira/blob/master/docs/usage.md) · [Benchmarks](https://github.com/itesoro/plira/blob/master/benchmarks/README.md) · [Development](https://github.com/itesoro/plira/blob/master/docs/development.md)
