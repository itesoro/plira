"""Direct objective evaluation and exhaustive search on small grids."""

from itertools import product
from random import Random

import pytest

from plira import INFEASIBLE, Model, SolveError, relu


def compare(solver, variables, params, feasible):
    if not feasible:
        with pytest.raises(SolveError) as failure:
            solver.solve(**params)
        assert failure.value.status == INFEASIBLE
    else:
        solution = solver.solve(**params)[variables]
        assert solution in feasible, (solution, params)
        best = min(feasible.values())
        assert feasible[solution] == best, (solution, feasible[solution], best, params)


@pytest.mark.parametrize("seed", range(16))
def test_grid_optimum_including_fractional_kinks(seed):
    rng = Random(469 * seed + 92)
    for _ in range(10):
        n = rng.randrange(1, 5)
        bounds = [(rng.randrange(-3, 1), rng.randrange(0, 4)) for i in range(n)]
        signs = [rng.choice((-1, 1, 0)) for i in range(n)]
        costs = [rng.randrange(-6, 7) for i in range(n)]
        m = Model()
        a, b, c, low, high, weight = [
            m.parameter(k) for k in ("a", "b", "c", "low", "high", "weight")
        ]
        xs = [m.variable(f"x{i}", lb=v, ub=u, integer=True) for i, (v, u) in enumerate(bounds)]
        total = sum(v * x for v, x in zip(signs, xs, strict=True))
        m.constraint(total <= high, total >= low, xs[0] >= -2)
        m.minimize(
            sum(v * x for v, x in zip(costs, xs, strict=True))
            + weight * abs(2 * (a - total))
            + 4 * relu(b - total)
            + relu(total - b)
            + relu(c - xs[0])
            + 2 * abs(b - xs[-1])
            + 3 * relu(-xs[-1] + c)
            + relu(-5 * xs[-1] - a)
        )
        s = m.compile()
        grid = list(product(*(range(v, u + 1) for v, u in bounds)))
        for _ in range(20):
            av, bv, cv = [rng.randrange(-16, 17) / 4 for _ in range(3)]
            w = rng.randrange(5)
            lo, hi = sorted([rng.randrange(-20, 21) / 4 for _ in range(2)])
            params = dict(a=av, b=bv, c=cv, low=lo, high=hi, weight=w)
            feasible = {}
            for t in grid:
                z = sum(v * x for v, x in zip(signs, t, strict=True))
                if not lo <= z <= hi or t[0] < -2:
                    continue
                feasible[t] = (
                    sum(v * x for v, x in zip(costs, t, strict=True))
                    + w * abs(2 * (av - z))
                    + 4 * max(0, bv - z)
                    + max(0, z - bv)
                    + max(0, cv - t[0])
                    + 2 * abs(bv - t[-1])
                    + 3 * max(0, cv - t[-1])
                    + max(0, -5 * t[-1] - av)
                )
            compare(s, tuple(xs), params, feasible)


@pytest.mark.parametrize("step", [0.125, 0.25, 1])
def test_equal_ticks_after_scaling(step):
    m = Model()
    cap = m.parameter("cap")
    a = m.parameter("a")
    x = m.variable("x", lb=-4 * step, ub=3 * step, step=step)
    y = m.variable("y", lb=-2 * step, ub=2 * step, step=step / 2)
    s = x - 2 * y
    m.constraint(s <= cap, -s <= 2 * step)
    m.minimize(abs(x - a) + 3 * relu(2 * y - a) + 2 * abs(s - step) + relu(-s + cap) - y)
    solver = m.compile()
    for i, j in product(range(-6, 7), range(-12, 13)):
        params = dict(cap=i * step / 2, a=j * step / 4)
        limit, val = params.values()
        feasible = {}
        for u, v in product(range(-4, 4), range(-4, 5)):
            xx, yy, z = u * step, v * step / 2, (u - v) * step
            if -2 * step <= z <= limit:
                feasible[xx, yy] = (
                    abs(xx - val)
                    + 3 * max(0, 2 * yy - val)
                    + 2 * abs(z - step)
                    + max(0, limit - z)
                    - yy
                )
        compare(solver, (x, y), params, feasible)


def test_one_variable_many_unsorted_and_coincident_kinks():
    rng = Random(447)
    m = Model()
    x = m.variable("x", lb=-20, ub=20, integer=True)
    offsets = [rng.randint(-80, 80) / 4 for _ in range(800)]
    m.minimize(sum(relu(x - t) + 2 * relu(t - x) for t in offsets))
    solver = m.compile()
    compare(
        solver,
        (x,),
        {},
        {(v,): sum(max(0, v - t) + 2 * max(0, t - v) for t in offsets) for v in range(-20, 21)},
    )


def test_many_terms_on_shared_axis_and_independent_terms():
    rng = Random(851)
    m = Model()
    x, y, z = [m.variable(k, lb=-4, ub=4, step=1) for k in "xyz"]
    t = x - y
    centers = [rng.randint(-16, 16) / 4 for _ in range(110)]
    m.minimize(
        2 * x - y + sum(abs(t - c) + relu(c - z) + 2 * relu(z - c) + relu(-t + c) for c in centers)
    )
    compare(
        m.compile(),
        (x, y, z),
        {},
        {
            (i, j, k): 2 * i
            - j
            + sum(
                abs(i - j - c) + max(0, c - k) + 2 * max(0, k - c) + max(0, j - i + c)
                for c in centers
            )
            for i, j, k in product(range(-4, 5), repeat=3)
        },
    )


def test_box_with_multiple_independent_variables_and_scales():
    m = Model()
    a = m.variable("a", lb=-6, ub=3, integer=True)
    b = m.variable("b", lb=-3, ub=4)
    c = m.variable("c", lb=-1, ub=1, step=0.125)
    m.minimize(abs(a + 4.4) + relu(a) + 2 * abs(b - 3.1) + 3 * abs(c + 0.365))
    s = m.compile()
    assert s.solve()[a, b, c] == (-4, 3.1, -0.375)


@pytest.mark.parametrize("n", [2, 3, 7, 8, 17, 33, 65, 123, 128, 255, 257])
def test_allocate_to_cheapest_variables_with_repeated_and_reordered_costs(n):
    m = Model()
    prices = [m.parameter(f"price{i}") for i in range(n)]
    xs = [m.variable(f"x{i}", ub=1, integer=True) for i in range(n)]
    m.constraint(sum(xs) == n // 2)
    m.minimize(sum(p * x for p, x in zip(prices, xs, strict=True)))
    solver = m.compile()
    rng = Random(815 + n)
    repeated = [rng.randint(-7, 7) for _ in xs]
    for costs in (repeated, sorted(repeated), sorted(repeated, reverse=True), [1] * n):
        got = solver.solve(**{f"price{i}": price for i, price in enumerate(costs)})[tuple(xs)]
        assert all(x in (0, 1) for x in got)
        assert sum(got) == n // 2
        total = sum(price * x for price, x in zip(costs, got, strict=True))
        assert total == sum(sorted(costs)[: n // 2])


def test_many_signed_variables_with_fractional_targets():
    m = Model()
    xs = [m.variable(f"x{i}", lb=-10, ub=10, integer=True) for i in range(127)]
    z = sum(xs)
    m.minimize(sum(abs(x - 2.25) + relu(-x - 3.5) for x in reversed(xs)) + abs(z - 254.25))
    assert m.compile().solve()[tuple(xs)] == (2,) * len(xs)
