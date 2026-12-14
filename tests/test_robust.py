"""Robust comparisons must hold under independent scaling of each variable."""

import itertools

import pytest

from plira import INFEASIBLE, Model, SolveError, relu


def sizes(*, robust):
    m = Model()
    current = m.parameter("current")
    x = m.variable("x", ub=6, integer=True)
    y = m.variable("y", ub=6, integer=True)
    level = current + x - y
    m.constraint(level <= 10, level >= -10, robust=robust)
    m.minimize(-x - y)
    return m.compile(), x, y


def test_independent_scaling_and_unscaled_bounds():
    full, x, y = sizes(robust=False)
    assert full.solve(current=8)[x, y] == (6, 6)
    s, x, y = sizes(robust=True)
    assert s.solve(current=8)[x, y] == (2, 6)
    assert s.solve(current=-8)[x, y] == (6, 2)
    with pytest.raises(SolveError) as err:
        s.solve(current=11)
    assert err.value.status == INFEASIBLE


def test_robust_bound_from_a_scalar_expression():
    m = Model()
    n = m.parameter("n")
    x = m.variable("x", ub=8, integer=True)
    y = m.variable("y", ub=8, integer=True)
    m.constraint(x + y <= 2 + relu(n - 5), robust=True)
    m.minimize(-x, -y)
    s = m.compile()
    assert s.solve(n=3)[x, y] == (2, 0)
    assert s.solve(n=7)[x, y] == (4, 0)
    assert s.solve(n=13)[x, y] == (8, 2)


def test_repeated_variables_share_the_same_scaling():
    m = Model()
    x = m.variable("x", ub=8)
    y = m.variable("y", ub=8)
    m.constraint(3 * x - 2 * x - y <= 2, robust=True)
    m.minimize(-x - y)
    assert m.compile().solve()[x, y] == (2.0, 8.0)


def test_dynamic_sign_and_constant_rows():
    m = Model()
    a = m.parameter("a")
    x = m.variable("x", ub=5)
    m.constraint(a * x <= 4, robust=True)
    m.minimize(-x)
    s = m.compile()
    assert s.solve(a=1)[x] == 4.0
    assert s.solve(a=2)[x] == 2.0
    assert s.solve(a=-3)[x] == 5.0
    assert s.solve(a=0)[x] == 5.0


def test_robust_equality_under_independent_scaling():
    m = Model()
    x = m.variable("x", ub=2)
    y = m.variable("y", ub=1)
    m.constraint(x - y == 0, robust=True)
    m.minimize(-x - y)
    assert m.compile().solve()[x, y] == (0.0, 0.0)


def test_every_integer_fraction_including_zero_respects_the_bounds():
    s, x, y = sizes(robust=True)
    for initial in range(-10, 11):
        u, v = s.solve(current=initial)[x, y]
        outcomes = [initial + i - j for i, j in itertools.product(range(u + 1), range(v + 1))]
        assert min(outcomes) >= -10 and max(outcomes) <= 10
        assert u == min(6, 10 - initial) and v == min(6, 10 + initial)
