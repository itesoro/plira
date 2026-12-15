# PLiRA

[![CI](https://img.shields.io/github/actions/workflow/status/itesoro/plira/tests.yml?branch=master&event=push&label=CI)](https://github.com/itesoro/plira/actions/workflows/tests.yml)
[![Latest release](https://img.shields.io/github/v/release/itesoro/plira)](https://github.com/itesoro/plira/releases/latest)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://github.com/itesoro/plira/blob/master/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/itesoro/plira/blob/master/LICENSE)

**PLiRA is a Python solver for repeated optimization with one shared sum or balance.**

[Split stock between stores](https://github.com/itesoro/plira/blob/master/examples/inventory.py) (`sum(shipments) <= stock`) or [size two orders](https://github.com/itesoro/plira#size-two-orders-to-open-a-hedged-position) (`buy == sell`).
Use bounded quantities that vary continuously, in whole units or in fixed increments.
Each quantity can have its own linear or convex piecewise-linear cost, such as a higher price after the first three units.
Overlapping group limits or quadratic costs require a different solver.

Compile once, then call `solver.solve()` as prices, demand or limits change.
Our [four-store integer benchmark](https://github.com/itesoro/plira#performance) took **18.4 µs** per call after warm-up versus **5.96 ms** with CVXPY and HiGHS.
Building the PLiRA model and solving it once took **15.2 s** with an empty Numba cache or **0.51 s** with a populated cache.

[Check your model](https://github.com/itesoro/plira#which-models-work) · [Install](https://github.com/itesoro/plira#install) · [API reference](https://github.com/itesoro/plira/blob/master/API.md) · [Project status](https://github.com/itesoro/plira#project-status)

## Size two orders to open a hedged position

A strategy buys June futures and sells September futures on the same underlying.
With equal contract multipliers, equal quantities offset a common price move. The spread between the two prices can still change.

Each pair must offer a spread (sale price minus purchase price) **above 4 ticks** at the quoted prices. This threshold includes fees.
At most **5 contracts** may be unhedged, even if only one order fills.
Prices below are in ticks.

| Order | Best price | Next price |
| --- | --- | --- |
| Buy June | 3 at 1,000 | 2 more at 1,002 |
| Sell September | 2 at 1,008 | 4 more at 1,005 |

The first two pairs have a spread of 8 ticks each. The third offers 5 ticks and the fourth only 3.
The best order sizes at these prices are **buy 3, sell 3**.

```python
import plira as pla

m = pla.Model()
ask = m.parameter("ask")
bid = m.parameter("bid")
ask_qty = m.parameter("ask_qty")
bid_qty = m.parameter("bid_qty")
buy = m.variable("buy", ub=ask_qty + 2, integer=True)
sell = m.variable("sell", ub=bid_qty + 4, integer=True)

m.constraint(buy == sell)
m.constraint(buy - sell <= 5, sell - buy <= 5, robust=True)

# At the second level, buying costs 2 ticks more and selling brings in 3 ticks less.
cost = ask * buy + 2 * pla.relu(buy - ask_qty)
proceeds = bid * sell - 3 * pla.relu(sell - bid_qty)
surplus = proceeds - cost - 4 * buy
m.minimize(-surplus, buy)

solver = m.compile()
print(solver.solve(ask=1000, bid=1008, ask_qty=3, bid_qty=2)[buy, sell])  # (3, 3)
print(solver.solve(ask=1000, bid=1008, ask_qty=6, bid_qty=2)[buy, sell])  # (5, 5)
print(solver.solve(ask=1000, bid=1007, ask_qty=6, bid_qty=2)[buy, sell])  # (2, 2)
print(solver.solve(ask=1000, bid=1004, ask_qty=6, bid_qty=2)[buy, sell])  # (0, 0)
```

Each call supplies the best prices and quantities. The second level keeps the same price offset and quantity.
`pla.relu(x)` means `max(0, x)` and counts the contracts that use that second level.
The model maximizes total surplus assuming both orders fill at the quoted prices.
Only the five-contract limit uses `robust=True`, so it holds for any combination of partial fills.

- When six contracts are available at the best ask, six pairs beat the threshold. The risk limit caps both orders at five.
- At a bid of 1,007, pairs three through five add exactly zero surplus. The second objective, `buy`, breaks the tie in favor of two pairs.
- At 1,004, no pair beats the threshold. The strategy submits no orders.

## Which models work?

Use `ub` for the required upper bound. The lower bound `lb` defaults to zero.
Variables are continuous by default. Set `integer=True` for whole units or `step=0.25` for quarter units.
Minimize linear or convex piecewise-linear costs, including `abs(x - target)` and `pla.relu(x - cap)`.
To maximize concave piecewise-linear profit, use `m.minimize(-profit)`.

Several variables can share one signed sum, such as `x + y - z`.

- All variables in the sum must be continuous or all must be discrete.
- Continuous variables need coefficients of equal magnitude, so `2*x + 3*y <= budget` is unsupported. For discrete variables, one step in each variable must change the sum by the same absolute amount.
- One constraint or penalty must contain the full sum. You can also limit disjoint subtotals.
- All penalties involving several variables must use that same sum, up to scale and offset.

`m.compile()` raises `pla.UnsupportedModel` for unsupported combinations of sums, group limits and grid steps.
There is no fallback to another optimizer.

<details>
<summary>Compare seven pairs of supported and rejected models</summary>

Read each row independently. Variables range from 0 to 10 and are continuous unless specified.
Use `m.minimize(0)` in rows that specify only constraints.

| Given | Supported | Rejected by `m.compile()` |
| --- | --- | --- |
| A cost of `abs(x + y - 4)` | Add `pla.relu(x + y - 6)` | Add `pla.relu(y + z - 6)` |
| A cost of `abs(x + y + z - 8)` | Limit `x + y <= 4` | Add the penalty `pla.relu(x + y - 4)` |
| A total `x + y + z + w == 8` and a limit `x + y <= 5` | Limit `z + w <= 5` | Limit `y + z <= 5` |
| Group limits `a + b <= 5` and `c + d <= 6` | Add `a + b + c + d <= 11` | Leave out the shared total |
| A weighted difference as the cost | `abs(2*x - 2*y)` | `abs(2*x - 3*y)` |
| A cost of `abs(x + 2*y - 6)` | `step=0.5` for `x`, `step=0.25` for `y` | `step=0.5` for both |
| `x + y == 5` with integer `x` | Integer `y` | Continuous `y` |

A shared sum requires equal coefficient magnitudes after accounting for the grid steps.
For `x + 2*y`, a step of 0.5 in `x` changes the sum by the same amount as a step of 0.25 in `y`.

</details>

- [Check the exact modeling rules](https://github.com/itesoro/plira/blob/master/API.md#supported-models) or [compile separate variants](https://github.com/itesoro/plira/blob/master/docs/usage.md#compile-variants).
- [Honor existing orders before maximizing profit](https://github.com/itesoro/plira/blob/master/docs/usage.md#priorities-and-costs) with multiple objectives in priority order.
- [Keep a limit valid under partial use](https://github.com/itesoro/plira/blob/master/docs/usage.md#uncertain-quantities) with `robust=True`.

## Install

Run this inside a uv project with Python 3.10 or later. It selects the [latest release](https://github.com/itesoro/plira/releases/latest) and records the exact wheel URL and SHA-256 digest in `pyproject.toml`.

```sh
uv add --raw -r https://raw.githubusercontent.com/itesoro/plira/master/latest.txt
```

<details>
<summary>Using <code>pip</code> or <code>setup.cfg</code></summary>

```sh
python -m pip install -r https://raw.githubusercontent.com/itesoro/plira/master/latest.txt
```

For `setup.cfg`, copy the single line from [the requirements file](https://raw.githubusercontent.com/itesoro/plira/master/latest.txt) under `[options]` → `install_requires`.

</details>

## Performance

In the [inventory benchmark](https://github.com/itesoro/plira/blob/master/benchmarks/compare.py), each Python call split one product across four stores and returned all four shipment quantities.
Both libraries reused their models as stock and demand changed.

| Time per call after warm-up | PLiRA | CVXPY (`warm_start=True`) | Speedup on this model |
| --- | ---: | ---: | ---: |
| Whole units | **18.4 µs** | 5.96 ms with HiGHS | 324× |
| Continuous quantities | **17.9 µs** | 1.20 ms with Clarabel | 67× |

**For short runs, startup can outweigh the savings.** Building the integer model and solving it once took PLiRA 15.2 s with an empty Numba cache or 0.51 s with a populated cache.
On this workload the [estimated break-even point](https://github.com/itesoro/plira/blob/master/benchmarks/README.md#startup-cost) was about 2,600 calls with an empty cache and 82 with a populated cache.

On this model, a [short Python function](https://github.com/itesoro/plira/blob/master/benchmarks/compare.py#L35-L47) that sorts eight profit levels can be faster still.
Use PLiRA when you want to express group limits, priorities or fixed steps directly in the model.

[Reproduce the benchmark](https://github.com/itesoro/plira/blob/master/benchmarks/README.md#comparison-with-cvxpy) · [See how solve time scales](https://github.com/itesoro/plira/blob/master/benchmarks/README.md#scaling)

For a compiled model, the worst-case solve time is [`O(p + N log N)`](https://github.com/itesoro/plira/blob/master/ALGORITHM.md#cost-of-one-solve) for `p` inputs and scalar operations and `N` entries in the compiled model.
The number of possible grid values does not affect that bound.

## Project status

We share PLiRA as is and have no plans for ongoing maintenance.
We do not provide user support or accept [external pull requests](https://github.com/itesoro/plira/blob/master/.github/CONTRIBUTING.md).

[API reference](https://github.com/itesoro/plira/blob/master/API.md) · [Usage guide](https://github.com/itesoro/plira/blob/master/docs/usage.md) · [Benchmarks](https://github.com/itesoro/plira/blob/master/benchmarks/README.md) · [Algorithm](https://github.com/itesoro/plira/blob/master/ALGORITHM.md) · [Development](https://github.com/itesoro/plira/blob/master/docs/development.md)
