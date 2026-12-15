# PLiRA

[![CI](https://img.shields.io/github/actions/workflow/status/itesoro/plira/tests.yml?branch=master&event=push&label=CI)](https://github.com/itesoro/plira/actions/workflows/tests.yml)
[![Latest release](https://img.shields.io/github/v/release/itesoro/plira)](https://github.com/itesoro/plira/releases/latest)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**PLiRA (Piecewise Linear Resource Allocation)** minimizes linear and convex piecewise-linear costs in Python.
Each variable has bounds and can have its own cost. You can also put limits and costs on one shared sum, such as `x + y` or `x + y - z`.
PLiRA solves this [special case of the resource allocation problem (RAP)](#which-models-work) for continuous, integer and fixed-step variables.

Compile the model once with `m.compile()`, then call `solve()` as prices, demand or limits change.

- **18.4 µs per Python call** after warm-up on our [four-store integer benchmark](#performance), compared with **5.96 ms** for CVXPY with HiGHS (**324×**).
- [**`O(p + N log N)` worst-case time per solve**](docs/algorithm.md#cost-of-one-solve) after warm-up, including integer models. `N` counts compiled model entries such as variables, constraints and cost terms. `p` counts inputs and scalar operations. The bound is independent of the number of grid points.

In a fresh process, the first `solve()` compiles or loads the Numba kernel.
On that benchmark, building the model and solving once took **15.2 s** with an empty cache or **0.51 s** with a populated cache.

| For bounded continuous variables | Supported | Unsupported as written |
| --- | --- | --- |
| Cost | `3*x + abs(y - 4)` | `3*x + (y - 4)**2` |
| Limit | `x + y <= 10` | `2*x + 3*y <= 10` |
| Two limits | `x + y >= 4`, `x + y <= 10` | `x + y >= 4`, `y + z <= 10` |

[Install](#install) · [Meet a target at minimum cost](#meet-a-target-at-minimum-cost) · [Size two hedged orders](#size-two-hedged-orders) · [Documentation](#documentation)

## Install

In a [uv](https://docs.astral.sh/uv/) project with Python 3.10 or later, install the latest stable release.

```sh
uv add --raw https://github.com/itesoro/plira/archive/latest.zip
```

The `latest` tag moves with each stable release.
Replace `latest` with the [version tag](https://github.com/itesoro/plira/releases/latest) before locking your dependencies to a specific revision.
A lock for the moving tag can fail a hash check after a release.
For a fixed file and checksum, use the wheel from that release.

<details>
<summary>pip and setup.cfg</summary>

```sh
python -m pip install https://github.com/itesoro/plira/archive/latest.zip
```

```ini
[options]
install_requires =
    plira @ https://github.com/itesoro/plira/archive/latest.zip
```

</details>

## Meet a target at minimum cost

Two suppliers charge $3 and $5 per unit. They can deliver up to six units each, and the receiving dock can handle ten.
Get as close as possible to the requested quantity, then choose the cheapest order among equally good matches.

```python
import plira as pla

m = pla.Model()
target = m.parameter("target")
x = m.variable("x", ub=6, integer=True)
y = m.variable("y", ub=6, integer=True)
m.constraint(x + y <= 10)
cost = 3*x + 5*y
m.minimize(abs(x + y - target), cost)

solver = m.compile()
order = solver.solve(target=8)
print(order[x, y, cost])                     # (6, 2, 28.0)
print(solver.solve(target=12)[x, y, cost])  # (6, 4, 38.0)
```

The first objective minimizes the absolute difference from the target.
The second breaks ties by cost. Both orders use all six cheaper units.
When the target rises to 12, the dock limit leaves two units unfilled.
If no order satisfies the constraints, `solve()` raises [`pla.SolveError`](docs/api-reference.md#errors).

## Which models work?

Finding the cheapest way to [split an order for eight units between two suppliers](#meet-a-target-at-minimum-cost) is a classic resource allocation problem.
PLiRA [reduces supported models](docs/algorithm.md#reduction-to-one-equality) to a single-resource RAP with separable convex piecewise-linear costs and optional bounds on disjoint subtotals.

- Variables are continuous by default. Set an upper bound `ub` for each one. The lower bound `lb` defaults to zero. Use `integer=True` for whole units or `step=0.25` for quarter units.
- Use linear terms and nonnegative multiples of `abs(x - target)` or `pla.relu(x - cap)` in costs. `pla.relu(t)` means `max(0, t)`. To maximize concave piecewise-linear profit, minimize its negative.
- Write constraints as linear comparisons, including constants. For example, express a limit on absolute error as `m.constraint(x - target <= 5, target - x <= 5)`. An `abs` or `pla.relu` that depends on a variable belongs in the objective.
- Independent variables may have different steps or mix continuous and discrete values. Linear objective terms such as `3*x + 5*y` can always use different coefficients.

For continuous quantities, [specify the error you can accept](docs/usage-guide.md#continuous-tolerances) in the units of your model.

When several variables appear together in a constraint or inside one `abs` or `pla.relu` penalty, check the following rules.

1. One constraint or penalty must contain the full shared sum. Every penalty involving multiple variables must use that same sum, up to scale and offset.
2. Constraints can also limit disjoint subtotals. Given `x + y - z`, you can limit `x - z` but cannot change that subtotal to `x + z`.
3. Variables in the sum must be all continuous or all discrete. Continuous variables need coefficients of equal magnitude. For discrete variables, one step in each must change the sum by the same absolute amount.

For example, `x + 2*y` works with `step=0.5` for `x` and `step=0.25` for `y`. One step in either variable adds 0.5.
The [API reference](docs/api-reference.md#supported-models) gives the exact rules after fixing parameters and applying `robust=True`.
`m.compile()` raises `pla.UnsupportedModel` if the resulting sums or steps are incompatible. There is no fallback solver.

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

</details>

## Size two hedged orders

A strategy buys June futures and sells September futures on the same underlying.
With equal contract multipliers, equal quantities offset a common price move. The spread between the two prices can still change.

Open a pair only when its spread (sale price minus purchase price) is **above 4 ticks** at the quoted prices. This threshold includes fees.
At most **5 contracts** may be unhedged, even if only one order fills.
A tick is one price increment.

| Order | Best price in ticks | Next price in ticks |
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
buy = m.variable("buy", ub=ask_qty+2, integer=True)
sell = m.variable("sell", ub=bid_qty+4, integer=True)

m.constraint(buy == sell)
m.constraint(buy - sell <= 5, sell - buy <= 5, robust=True)

# Level two costs 2 ticks more to buy and pays 3 ticks less to sell.
cost = ask*buy + 2*pla.relu(buy - ask_qty)
proceeds = bid*sell - 3*pla.relu(sell - bid_qty)
surplus = proceeds - cost - 4*buy
m.minimize(-surplus, buy)

solver = m.compile()
sizes = (buy, sell)
print(solver.solve(ask=1000, bid=1008, ask_qty=3, bid_qty=2)[sizes])  # (3, 3)
print(solver.solve(ask=1000, bid=1008, ask_qty=6, bid_qty=2)[sizes])  # (5, 5)
print(solver.solve(ask=1000, bid=1007, ask_qty=6, bid_qty=2)[sizes])  # (2, 2)
print(solver.solve(ask=1000, bid=1004, ask_qty=6, bid_qty=2)[sizes])  # (0, 0)
```

Each call supplies the best buy and sell prices (`ask`, `bid`) and quantities at those prices (`ask_qty`, `bid_qty`).
The next price level keeps the same price offset and quantity.
The `pla.relu` terms count the contracts at the second level.

The objective assumes both orders fill at the quoted prices.
`buy == sell` applies to the submitted sizes. Only the five-contract limit uses `robust=True`, so it holds for any combination of partial fills.

- When six contracts are available at the best ask, six pairs beat the threshold. The risk limit caps both orders at five.
- At a bid of 1,007, pairs three through five add exactly zero surplus. The second objective, `buy`, breaks the tie in favor of two pairs.
- At 1,004, no pair beats the threshold. The strategy submits no orders.

## Performance

The [PLiRA model](examples/inventory.py) and the [CVXPY model](benchmarks/compare.py) split one product across four stores.
Each timed Python call includes updating the inputs, solving and reading all four quantities.
Both libraries reuse their models as stock and demand change.

| Time per call after warm-up | PLiRA | CVXPY (`warm_start=True`) | Speedup on this model |
| --- | ---: | ---: | ---: |
| Whole units | **18.4 µs** | 5.96 ms with HiGHS | 324× |
| Continuous quantities | **17.9 µs** | 1.20 ms with Clarabel | 67× |

Startup can outweigh those savings on short runs. On the integer workload, the [estimated break-even point](docs/benchmarks.md#startup-cost) was about 2,600 calls with an empty Numba cache and 82 with a populated cache.
[Reproduce the comparison](docs/benchmarks.md#reproduce-the-comparison) with the same package versions and inputs.

The [algorithm](docs/algorithm.md#marginal-costs) sorts intervals of constant marginal cost.
Raising an integer upper bound from 10 to 1,000,000 adds no model entries. Adding a new price tier does.
One solve uses `O(p + N)` space.
In a separate [scaling benchmark](docs/benchmarks.md#scaling) with fixed inputs and two penalties per variable, solving and reading all 2,048 integer variables took **1.72 ms** after warm-up.

## Documentation

- [Usage guide](docs/usage-guide.md) · [API reference](docs/api-reference.md) · [Benchmarks](docs/benchmarks.md) · [Algorithm](docs/algorithm.md)
- [Split inventory between stores](examples/inventory.py) · [Schedule lab time in 15-minute increments](examples/lab_time.py)
- [Development](docs/development.md) · [Releases](docs/releases.md) · [Agent instructions](AGENTS.md)

PLiRA is provided as is, without user support or a commitment to ongoing maintenance.
