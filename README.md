# PLiRA

[![CI](https://img.shields.io/github/actions/workflow/status/itesoro/plira/tests.yml?branch=master&event=push&label=CI)](https://github.com/itesoro/plira/actions/workflows/tests.yml)
[![Latest release](https://img.shields.io/github/v/release/itesoro/plira)](https://github.com/itesoro/plira/releases/latest)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**PLiRA** (**P**iecewise **Li**near **R**esource **A**llocation) minimizes linear and convex piecewise-linear costs on bounded variables in Python.
Variables can interact through **one shared sum** such as `x + y - z`, with optional limits on disjoint subtotals.
PLiRA solves this [special case of the resource allocation problem (RAP)](#which-models-work) for continuous, integer and fixed-step variables.

| Bounded continuous variables | Supported | Unsupported as written |
| --- | --- | --- |
| Cost | `3*x + abs(y - 4)` | `3*x + (y - 4)**2` |
| Limit | `x + y <= 10` | `2*x + 3*y <= 10` |
| Subtotals given `a + b + c + d == 8` | `a + b <= 5`, `c + d <= 5` | `a + b <= 5`, `b + c <= 5` |

## Performance

Compile once and call `solve()` as inputs change.
[**Worst-case time per solve is `O(p + N log N)`**](docs/algorithm.md#cost-of-one-solve) after warm-up, including integer models.
`N` counts compiled entries such as variables, constraints and cost terms. `p` counts inputs and scalar operations.
Wider integer bounds add no entries.

After warm-up, PLiRA's **speedup over CVXPY ranged from 6.3× to 266×** across [12 models with one sum limit](docs/benchmarks.md#comparison-with-cvxpy) on one logical CPU (Xeon Platinum 8375C).
Linear models varied only the sum limit. Models with two linear pieces also varied each variable's breakpoint and upper bound.

Both libraries reused their models. CVXPY used `enforce_dpp=True` and `warm_start=True` with Clarabel for continuous variables and HiGHS for integers.
Times are median batch averages per Python call, including parameter updates, solving and reading all variables. Parentheses show speedup over CVXPY.

| Variables | Cost per variable | Parameters | PLiRA continuous | PLiRA integer |
| ---: | --- | ---: | ---: | ---: |
| 4 | Linear | 1 | 13 µs (103×) | 14 µs (120×) |
| 4 | Two linear pieces | 9 | 28 µs (52×) | 25 µs (266×) |
| 32 | Linear | 1 | 25 µs (63×) | 27 µs (69×) |
| 32 | Two linear pieces | 65 | 106 µs (17×) | 112 µs (49×) |
| 256 | Linear | 1 | 96 µs (32×) | 85 µs (31×) |
| 256 | Two linear pieces | 513 | 816 µs (6.3×) | 844 µs (15×) |

**Short runs can favor CVXPY.** For 4 integer variables and 9 parameters, the first build and solve after importing both libraries took 27 ms with CVXPY and HiGHS.
PLiRA took 18 s with an empty Numba cache or 0.62 s with a populated one.
The [estimated break-even points](docs/benchmarks.md#startup-cost) for this model were 2,700 and 88 calls, respectively.

[Which models work?](#which-models-work) · [Meet a target at minimum cost](#meet-a-target-at-minimum-cost) · [Size two hedged orders](#size-two-hedged-orders)

## Install

Install the latest stable release in a [uv](https://docs.astral.sh/uv/) project.

```sh
uv add --raw https://github.com/itesoro/plira/archive/latest.zip
```

Replace `latest` with a [version tag](https://github.com/itesoro/plira/releases/latest) before locking dependencies. A new release moves `latest` and can invalidate the saved hash.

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

Two suppliers charge $3 and $5 per unit. Each can ship up to six units. The dock can receive ten.
Get as close to the target quantity as possible, then minimize cost.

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
print(order[x, y, cost])                    # (6, 2, 28.0)
print(solver.solve(target=12)[x, y, cost])  # (6, 4, 38.0)
```

`m.minimize` gives earlier objectives priority. The dock limit caps the order at ten even when the target is 12.
If no order satisfies the hard constraints, `solve()` raises [`pla.SolveError`](docs/api-reference.md#errors).

## Which models work?

- **Variables** are continuous by default. Set an upper bound `ub` for each one. The lower bound `lb` defaults to zero. Use `integer=True` for whole units or `step=0.25` for quarter units.
- **Costs** can combine linear terms and nonnegative multiples of `abs(t)` and `pla.relu(t)` (`max(0, t)`) for affine `t`. To maximize concave piecewise-linear profit, minimize its negative.
- **Constraints** must be linear comparisons. Express `abs(x - target) <= 5` as `m.constraint(x - target <= 5, target - x <= 5)`. For continuous quantities, [include any tolerance in the bounds](docs/usage-guide.md#continuous-tolerances).

`m.compile()` first substitutes fixed parameters and simplifies `robust=True` constraints.
If a constraint or penalty (`abs` or `pla.relu`) still involves multiple variables, these rules apply.

1. At least one constraint or penalty must contain the full sum. Every penalty involving several variables must use that sum up to scale and offset.
2. Limits on disjoint subtotals must preserve the relative signs. Given `x + y - z`, you can limit `x - z` but cannot switch to `x + z`.
3. Variables in the sum must be all continuous or all discrete. Continuous variables need coefficients of equal magnitude. For discrete variables, one step in each must change the sum by the same absolute amount. In `x + 2*y`, steps of 0.5 for `x` and 0.25 for `y` both contribute 0.5.

Independent variables may mix types and steps.
`m.compile()` raises `pla.UnsupportedModel` for [incompatible sums or steps](docs/api-reference.md#supported-models). There is no fallback solver.

<details>
<summary>Compare supported and rejected models</summary>

Read each row independently. Variables range from 0 to 10 and are continuous unless specified.
Use `m.minimize(0)` in rows that specify only constraints.

| Given | Supported | Rejected by `m.compile()` |
| --- | --- | --- |
| A cost of `abs(x + y - 4)` | Add `pla.relu(x + y - 6)` | Add `pla.relu(y + z - 6)` |
| A cost of `abs(x + y + z - 8)` | Limit `x + y <= 4` | Add the penalty `pla.relu(x + y - 4)` |
| A limit of `x + y <= 10` | Add `x + y >= 4` | Add `y + z <= 10` |
| Group limits `a + b <= 5` and `c + d <= 6` | Add `a + b + c + d <= 11` | Leave out the shared total |
| A weighted difference as the cost | `abs(2*x - 2*y)` | `abs(2*x - 3*y)` |
| A cost of `abs(x + 2*y - 6)` | `step=0.5` for `x`, `step=0.25` for `y` | `step=0.5` for both |
| `x + y == 5` with integer `x` | Integer `y` | Continuous `y` |

</details>

## Size two hedged orders

Use `buy == sell` for equal order sizes and `robust=True` to cap the unhedged quantity even if only one order fills.

<details>
<summary>Compute both order sizes with two price levels and a five-contract limit</summary>

Buy June futures and sell September futures on the same underlying with equal contract multipliers.
Assume each pair costs 4 ticks to trade. Open it only if the spread (sale price minus purchase price) **exceeds 4 ticks**. A tick is one price increment.
Equal quantities offset a common price move, but the spread between the two contracts can still change.

| Order | Best price in ticks | Next price in ticks |
| --- | --- | --- |
| Buy June | 3 at 1,000 | 2 more at 1,002 |
| Sell September | 2 at 1,008 | 4 more at 1,005 |

The first four spreads are 8, 8, 5 and 3 ticks. Only three clear the threshold.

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

`ask` and `bid` are the best buy and sell prices, with `ask_qty` and `bid_qty` available at those prices.
The second level keeps its price offset and quantity. The `pla.relu` terms count contracts at that level.
The objective assumes full fills. Only the five-contract limit applies to every partial fill.

- With six contracts at the best ask, six pairs clear the threshold but only five fit the limit.
- At a bid of 1,007, pairs three through five have a spread of exactly 4 ticks. Minimizing `buy` breaks the tie in favor of two pairs.
- At 1,004, no pair clears the threshold.

</details>

## Documentation

[Usage guide](docs/usage-guide.md) · [API reference](docs/api-reference.md) · [Benchmarks](docs/benchmarks.md) · [Algorithm](docs/algorithm.md)

[Split inventory between stores](examples/inventory.py) · [Schedule lab time in 15-minute increments](examples/lab_time.py)

PLiRA is provided as is, without user support or a commitment to ongoing maintenance.
