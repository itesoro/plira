"""Bounds on disjoint subtotals, including reversed directions and shared budgets."""

from itertools import product
from random import Random

import numpy as np
import pytest

from plira import (
    INFEASIBLE,
    Model,
    SolveError,
    UnsupportedModel,
    relu,
)


def score(point, sign, t, lex):
    x, y, z, w = point
    d = x - y + sign * (z + w)
    first = abs(d - t) + max(0, 0.25 - x) + max(0, z - 1.5)
    second = abs(w + 0.5) + 2 * abs(y - 1) - 0.5 * z
    return (first, second, w - x) if lex else first + second


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("lex", [True, False])
def test_signed_subtotals_and_shared_budget_against_enumeration(sign, lex):
    rng = Random(76501 + sign)
    m = Model()
    x, y, z, w = [m.variable(k, lb=-2, ub=2, integer=True) for k in "xyzw"]
    a, b, c, e, f, g, t = [m.parameter(k) for k in "abcefgt"]
    total = x - y + sign * (z + w)
    m.constraint(x - y >= a, -2 * (x - y) >= -2 * b, z + w >= c, z + w <= e, total >= f, total <= g)
    first = abs(total - t) + relu(0.25 - x) + relu(z - 1.5)
    second = abs(w + 0.5) + 2 * abs(y - 1) - 0.5 * z
    if lex:
        m.minimize(first, second, w - x)
    else:
        m.minimize(first + second)
    solver = m.compile()
    grid = list(product(range(-2, 3), repeat=4))
    for _ in range(120):
        lo, hi = sorted((rng.randint(-5, 5), rng.randint(-5, 5)))
        low, high = sorted((rng.randint(-5, 5), rng.randint(-5, 5)))
        floor, cap = sorted((rng.randint(-8, 8), rng.randint(-8, 8)))
        target = rng.randint(-16, 16) / 4
        args = dict(a=lo, b=hi, c=low, e=high, f=floor, g=cap, t=target)
        feasible = [
            (i, j, k, r)
            for i, j, k, r in grid
            if lo <= i - j <= hi and low <= k + r <= high and floor <= i - j + sign * (k + r) <= cap
        ]
        if not feasible:
            with pytest.raises(SolveError) as err:
                solver.solve(**args)
            assert err.value.status == INFEASIBLE
            continue
        got = solver.solve(**args)[x, y, z, w]
        assert got in feasible, (args, got)
        assert score(got, sign, target, lex) == min(
            score(q, sign, target, lex) for q in feasible
        ), (args, got)


def test_continuous_subtotals_against_a_separate_linear_program():
    optimize = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(411)
    m = Model()
    x = [m.variable(f"x{i}", lb=-2, ub=3) for i in range(6)]
    p = [m.parameter(f"p{i}") for i in range(6)]
    total = x[0] - x[1] - x[2] - x[3] + x[4] + x[5]
    m.constraint(x[0] - x[1] <= p[0], x[0] - x[1] >= p[1], x[2] + x[3] == p[2], total == p[3])
    m.minimize(2 * abs(x[0] - p[4]) + relu(p[5] - x[3]) + x[1] - 0.3 * x[2] + 0.5 * x[5])
    s = m.compile()
    cost = [0, 1, -0.3, 0, 0, 0.5, 2, 1]
    eq = np.array([[0, 0, 1, 1, 0, 0, 0, 0], [1, -1, -1, -1, 1, 1, 0, 0]])
    inequal = [
        [1, -1, 0, 0, 0, 0, 0, 0],
        [-1, 1, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, -1, 0],
        [-1, 0, 0, 0, 0, 0, -1, 0],
        [0, 0, 0, -1, 0, 0, 0, -1],
    ]
    for _ in range(72):
        point = rng.uniform(-2, 3, size=6)
        sub = point[0] - point[1]
        rhs = eq[:, :6] @ point
        upper, lower = sub + rng.random(), sub - rng.random()
        a, b = rng.uniform(-3, 4, size=2)
        ref = optimize.linprog(
            cost,
            A_ub=inequal,
            b_ub=[upper, -lower, a, -a, -b],
            A_eq=eq,
            b_eq=rhs,
            bounds=[(-2, 3)] * 6 + [(0, None)] * 2,
            method="highs",
        )
        if not ref.success:
            pytest.skip(f"Reference optimizer unavailable: {ref.message}")
        args = dict(p0=upper, p1=lower, p2=rhs[0], p3=rhs[1], p4=a, p5=b)
        result = s.solve(**args)[tuple(x)]
        assert min(result) >= -2 and max(result) <= 3
        assert lower - 1e-10 <= result[0] - result[1] <= upper + 1e-10
        np.testing.assert_allclose(eq[:, :6] @ result, rhs, rtol=0, atol=1e-10)
        value = (
            result[1]
            - 0.3 * result[2]
            + 0.5 * result[5]
            + 2 * abs(result[0] - a)
            + max(0, b - result[3])
        )
        assert value == pytest.approx(ref.fun, rel=0, abs=1e-10)


def test_independent_scaling_gives_two_disjoint_subtotal_limits():
    m = Model()
    a, b, c, d = [m.variable(k, ub=5, integer=True) for k in "abcd"]
    v = a + b - c - d
    m.constraint(v == 4)
    m.constraint(v >= -3, v <= 7, robust=True)
    m.minimize(-b, -c, -a, -d)
    assert m.compile().solve()[a, b, c, d] == (2, 5, 3, 0)


@pytest.mark.parametrize("bad", ["overlap", "orientation", "penalty", "outside"])
def test_unrecognized_additional_relations_fail_before_solve(bad):
    m = Model()
    x, y, z, t = [m.variable(k, ub=3) for k in "xyzt"]
    s = x + y - z
    m.constraint(x + y <= 3)
    if bad == "overlap":
        m.constraint(y - z <= 1)
    if bad == "orientation":
        m.constraint(x - y >= 1)
    if bad == "outside":
        m.constraint(z + t <= 1)
    m.minimize(abs(s - 1), abs(x + y - 2) if bad == "penalty" else -x)
    with pytest.raises(UnsupportedModel):
        m.compile()


def test_changing_subtotal_limit_and_recovery_with_one_solver():
    m = Model()
    cap = m.parameter("cap")
    x, y, z = [m.variable(k, ub=3) for k in "xyz"]
    m.constraint(x + y <= cap)
    m.minimize(abs(x + y - z), -z, -x)
    solver = m.compile()
    for value in (1, 4, -1, 0, 2):
        if value < 0:
            with pytest.raises(SolveError) as err:
                solver.solve(cap=value)
            assert err.value.status == INFEASIBLE
        else:
            best = min(value, 3)
            assert solver.solve(cap=value)[x, y, z] == (best, 0, best)
