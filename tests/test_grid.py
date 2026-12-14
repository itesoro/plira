"""Grid, cancellation, ULP boundaries and step-scaled coefficients."""

import math
from decimal import Decimal
from random import Random

import numpy as np
import pytest

from plira import INFEASIBLE, NUMERICAL, Model, SolveError, relu


def grid(step, k):
    return float(Decimal(str(step)) * k)


@pytest.mark.parametrize("step", [1.0, 0.1, 0.01, 0.001, 0.025, 0.000005, 2.5, 1.25])
def test_predecessor_and_successor_of_integer_endpoints(step):
    m = Model()
    cap = m.parameter("cap")
    x = m.variable("x", lb=-10000 * step, ub=cap, step=step)
    y = m.variable("y", lb=cap, ub=10000 * step, step=step)
    m.minimize(y - x)
    s = m.compile()
    for i in [-999, -41, -3, -1, 0, 1, 3, 7, 9, 13, 57, 120, 501, 1003]:
        v = grid(step, i)
        assert s.solve(cap=v)[x, y] == (v, v)
        assert s.solve(cap=math.nextafter(v, -math.inf))[x, y] == (grid(step, i - 1), v)
        assert s.solve(cap=math.nextafter(v, math.inf))[x, y] == (v, grid(step, i + 1))


@pytest.mark.parametrize("step", [1.0, 0.1, 0.01, 0.001, 0.025, 1.25])
def test_equality_on_grid(step):
    m = Model()
    p = m.parameter("p")
    x = m.variable("x", lb=-100 * step, ub=100 * step, step=step)
    y = m.variable("y", lb=-100 * step, ub=100 * step, step=step)
    m.constraint(x + y == p)
    m.minimize(abs(x) + abs(y))
    s = m.compile()
    for k in (-19, -3, 0, 3, 61):
        v = grid(step, k)
        result = s.solve(p=v)
        assert Decimal(str(result[x])) + Decimal(str(result[y])) == Decimal(str(step)) * k
        for direction in (-math.inf, math.inf):
            with pytest.raises(SolveError) as error:
                s.solve(p=math.nextafter(v, direction))
            assert error.value.status == INFEASIBLE


def test_signed_integer_and_step_outputs_have_documented_types():
    m = Model()
    a = m.variable("a", lb=-0.9, ub=0.9, step=0.3)
    b = m.variable("b", lb=0, ub=2.2, integer=True)
    c = m.variable("c", lb=-1, ub=1)
    m.minimize(a - b + abs(0.3 - c))
    s = m.compile()
    assert s.solve()[a, b, c] == (-0.9, 2, 0.3)
    assert tuple(map(type, s.solve()[a, b, c])) == (float, int, float)


def test_one_tick_does_not_disappear_when_the_expression_cancels():
    m = Model()
    cap, used = m.parameter("cap"), m.parameter("used")
    x = m.variable("x", ub=2, step=0.001)
    m.constraint(x + used <= cap)
    m.minimize(-x)
    solver = m.compile()
    assert solver.solve(cap=0.12, used=0.07)[x] == 0.05
    assert solver.solve(cap=math.nextafter(0.12, 0), used=0.07)[x] == 0.049
    assert solver.solve(cap=0.12, used=0.12)[x] == 0


@pytest.mark.parametrize("step", [1.0, 0.1, 0.01, 0.001, 0.025, 1e-5])
def test_grid_allocation_matches_the_integer_formula(step):
    m = Model()
    budget, reserved = m.parameter("budget"), m.parameter("reserved")
    cap_a, cap_b = m.parameter("a"), m.parameter("b")
    active = m.parameter("active")
    x = m.variable("x", ub=active * cap_a, step=step)
    y = m.variable("y", ub=cap_b, step=step)
    m.constraint(reserved + x + y <= budget)
    m.minimize(-x, -y)
    solver = m.compile()
    rng = Random(631)
    for _ in range(1500):
        a, b = rng.randint(0, 500000), rng.randint(0, 500000)
        used, free = rng.randint(0, 500000), rng.randint(0, 500000)
        on = rng.choice((0, 1))
        first = min(on * a, free)
        second = min(b, free - first)
        point = solver.solve(
            budget=grid(step, used + free),
            reserved=grid(step, used),
            a=grid(step, a),
            b=grid(step, b),
            active=on,
        )
        assert point[x, y] == (grid(step, first), grid(step, second))


def test_small_offset_survives_cancellation_of_much_larger_terms():
    m = Model()
    a = m.parameter("a")
    b = m.parameter("b")
    x = m.variable("x", ub=2.0)
    m.constraint(a + x - b + a <= 0)
    m.minimize(-x)
    s = m.compile()
    assert s.solve(a=2**40, b=2**41 + 0.5)[x] == 0.5
    m = Model()
    a = m.parameter("a")
    b = m.parameter("b")
    x = m.variable("x", ub=2.0)
    m.constraint(x <= a + b - a)
    m.minimize(-x)
    assert m.compile().solve(a=2**50, b=0.07)[x] == 0.07


def test_reuse_solver_across_small_and_large_tick_counts():
    m = Model()
    limit = m.parameter("limit")
    x = m.variable("x", ub=limit, step=1.0e-6)
    y = m.variable("y", ub=limit, step=1.0e-6)
    m.constraint(x + y <= limit)
    m.minimize(2 * relu(limit - x) + abs(limit - y))
    s = m.compile()
    for v in (1, 100, 1_000_000, 100_000_000):
        assert s.solve(limit=v)[x, y] == (v, 0)
    with pytest.raises(SolveError) as error:
        s.solve(limit=1e16)
    assert error.value.status == NUMERICAL


def test_floor_does_not_work_for_nonmonotone_cost():
    m = Model()
    x = m.variable("x", ub=20, integer=True)
    m.minimize(abs(10.75 - x))
    assert m.compile().solve()[x] == 11


@pytest.mark.parametrize("slope", [1.0, -1.0, 2.0, -2.0, 0.5, -0.5])
def test_breakpoint_at_fractional_and_exact_negative_ticks(slope):
    m = Model()
    t = m.parameter("t")
    x = m.variable("x", lb=-15.0, ub=15.0, integer=True)
    m.minimize(abs(slope * x - t))
    solver = m.compile()
    for v in np.arange(-12, 12, 0.125):
        got = solver.solve(t=v)[x]
        assert abs(slope * got - v) == min(abs(slope * k - v) for k in range(-15, 16))


@pytest.mark.parametrize("factor", [1, 3, 7, 9, 13, 257])
def test_constant_multiplier_and_step_have_a_common_decimal_boundary(factor):
    m = Model()
    cap = m.parameter("cap")
    x = m.variable("x", step=0.1, ub=1)
    m.constraint(factor * x <= cap)
    m.minimize(-x)
    s = m.compile()
    assert s.solve(cap=factor / 10.0)[x] == 0.1
    assert s.solve(cap=math.nextafter(factor / 10.0, 0.0))[x] == 0.0


@pytest.mark.parametrize("step", [1.0, 0.125, 0.1, 0.01, 0.001, 0.025])
def test_flat_tail_starts_at_first_point_on_or_above_kink(step):
    m = Model()
    t = m.parameter("t")
    x = m.variable("x", ub=1000, step=step)
    m.minimize(relu(t - x), x)
    s = m.compile()
    for v in (0.3, 0.1, 0.07, 0.29, 0.125, 0.23, 0.071, 0.85, 0.2, 0.20001):
        expected = math.ceil(Decimal(str(v)) / Decimal(str(step)))
        assert s.solve(t=v)[x] == grid(step, expected)
