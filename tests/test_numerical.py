"""Numerical failure modes, parameter-only arithmetic and exact grid boundaries."""

import math

import numpy as np
import pytest

from plira import (
    INFEASIBLE,
    INVALID,
    NUMERICAL,
    Model,
    SolveError,
    UnsupportedModel,
    relu,
)


@pytest.mark.parametrize("factor", [1, 3, 7, 9, 13, 257, 5123])
@pytest.mark.parametrize("shared", [False, True])
def test_dynamic_step_boundaries(factor, shared):
    m = Model()
    price = m.parameter("price")
    cap = m.parameter("cap")
    x = m.variable("x", step=0.1, ub=10)
    expr = x
    if shared:
        y = m.variable("y", step=0.1, ub=10)
        expr = x - y
    m.constraint(price * expr <= cap)
    m.minimize(-price * expr)
    s = m.compile()
    for sign in (-1, 1) if shared else (1,):
        for k in (1, 2, 3, 7, 19, 53):
            boundary = k * factor / 10
            for v, expected in (
                (math.nextafter(boundary, 0), k - 1),
                (boundary, k),
                (math.nextafter(boundary, math.inf), k),
            ):
                result = s.solve(price=sign*factor, cap=v)
                assert result[expr] == sign * expected / 10, (v, result[expr])


def test_kink_with_dynamic_multiplier_is_on_a_whole_step():
    m = Model()
    a, t = m.parameter("a"), m.parameter("t")
    x = m.variable("x", ub=20, step=0.1)
    m.minimize(relu(t - a*x), x)
    s = m.compile()
    for factor in [1, 3, 7, 9, 13, 257, 5123]:
        for k in range(1, 100):
            v = factor * k / 10
            assert s.solve(a=factor, t=v)[x] == k / 10
            assert s.solve(a=factor, t=math.nextafter(v, 0))[x] == k / 10
            assert s.solve(a=factor, t=math.nextafter(v, math.inf))[x] == (k+1) / 10


def test_unused_division_by_zero_does_not_affect_a_solution():
    m = Model()
    p = m.parameter("p")
    unused = 1 / p
    x = m.variable("x", ub=4)
    m.minimize(-x)
    s = m.compile()
    assert s.solve(p=0)[x] == 4.0
    m.constraint(x <= unused)
    with pytest.raises(SolveError) as err:
        m.compile().solve(p=0)
    assert err.value.status == INVALID
    assert s.solve(p=0)[x] == 4.0


def test_constant_numerator_and_arithmetic_failures():
    m = Model()
    p, q = m.parameter("p"), m.parameter("q")
    x = m.variable("x", ub=5/p)
    with pytest.raises(TypeError):
        _ = 1 / x
    m.minimize((q / p) * x)
    s = m.compile()
    assert s.solve(p=2, q=-3)[x] == 2.5
    with pytest.raises(SolveError) as err, np.errstate(under="ignore"):
        s.solve(p=1e200, q=-1e-200)
    assert err.value.status == NUMERICAL


def test_change_of_scale_cannot_silently_discard_a_cost():
    m = Model()
    p = m.parameter("p")
    x = m.variable("x", ub=1e-20, step=1e-20)
    m.minimize(p * x)
    with pytest.raises(SolveError) as err, np.errstate(under="ignore"):
        m.compile().solve(p=1e-310)
    assert err.value.status == NUMERICAL
    m = Model()
    x = m.variable("x", ub=1e-20, step=1e-20)
    m.minimize(-1e-310 * x)
    with pytest.raises(UnsupportedModel):
        m.compile()


def test_large_aggregate_tick_count_fails_even_with_small_individual_counts():
    m = Model()
    x = m.variable("x", ub=2**50, integer=True)
    y = m.variable("y", ub=1, integer=True)
    m.minimize(abs(x + y))
    with pytest.raises(SolveError) as err:
        m.compile().solve()
    assert err.value.status == NUMERICAL


@pytest.mark.parametrize("subtotal", [False, True])
def test_explicit_tolerance_on_continuous_sum(subtotal):
    m = Model()
    eps = m.parameter("eps")
    x = m.variable("x", lb=0.1, ub=0.1)
    y = m.variable("y", lb=0.2, ub=0.2)
    z = m.variable("z", lb=0.3, ub=0.3)
    difference = x + y - z
    if subtotal:
        w = m.variable("w", ub=1)
        m.constraint(w == 0, difference <= 1)
        difference += w
    m.constraint(difference >= -eps, difference <= eps)
    m.minimize(0)
    assert m.compile().solve(eps=1e-6)[x, y, z] == (0.1, 0.2, 0.3)


def test_continuous_allowance_changes_the_optimal_cost():
    m = Model()
    x = m.variable("x", ub=0.6)
    y = m.variable("y", ub=1)
    eps = m.parameter("eps")
    m.constraint(x + y >= 1 - eps, x + y <= 1 + eps)
    m.minimize(2*x + 3*y)
    solver = m.compile()
    assert solver.solve(eps=0.001)[x, y] == pytest.approx((0.6, 0.399))
    assert solver.solve(eps=0.01)[x, y] == pytest.approx((0.6, 0.39))
    with pytest.raises(SolveError) as err:
        solver.solve(eps=-0.001)
    assert err.value.status == INFEASIBLE


@pytest.mark.parametrize("bounds", [True, False])
def test_rounded_boundary_does_not_affect_later_solves(bounds):
    m = Model()
    limit = m.parameter("limit")
    if bounds:
        x = m.variable("x", lb=0.1+0.2, ub=limit)
    else:
        x = m.variable("x", ub=1)
        m.constraint(x >= 0.1 + 0.2, x <= limit)
    m.minimize(-x)
    solver = m.compile()
    # Feasibility at this rounded boundary can depend on the formulation.
    try:
        point = solver.solve(limit=0.3)
    except SolveError as exc:
        assert exc.status in (INFEASIBLE, NUMERICAL)
    else:
        assert point[x] == pytest.approx(0.3)
    assert solver.solve(limit=0.5)[x] == 0.5


@pytest.mark.parametrize("scale", [1, 128, 16384, 2**30])
def test_almost_cancelling_large_terms(scale):
    # Binary fractions keep sums of up to 127 terms exactly representable.
    unit = scale / 2**40
    eps = 128 * unit
    rng = np.random.default_rng(1284)
    for n in (2, 3, 32, 127):
        m = Model()
        cap = m.parameter("s")
        targets = [m.parameter(f"t{i}") for i in range(n)]
        xs = [m.variable(f"x{i}", lb=-scale, ub=scale) for i in range(n)]
        total = sum(xs)
        m.constraint(total >= cap - eps, total <= cap + eps)
        m.minimize(
            sum((1+i) * abs(x - t) for i, (x, t) in enumerate(zip(xs, targets, strict=True)))
        )
        solver = m.compile()
        for _ in range(10):
            target = round(rng.uniform(0, 0.1) / unit) * unit
            values = rng.integers(-(2**40), 2**40, size=n) * unit
            kwargs = {f"t{i}": value for i, value in enumerate(values)}
            result = solver.solve(s=target, **kwargs)[tuple(xs)]
            assert abs(math.fsum(result) - target) <= eps
            assert all(-scale <= x <= scale for x in result)


def test_tiny_continuous_infeasibility_does_not_disappear():
    m = Model()
    x = m.variable("x", lb=0, ub=1e-19)
    y = m.variable("y", lb=0, ub=1e-19)
    m.constraint(x + y >= 3e-19)
    m.minimize(-x - y)
    with pytest.raises(SolveError) as err:
        m.compile().solve()
    assert err.value.status == INFEASIBLE


def test_positive_negative_and_zero_divisors():
    m = Model()
    p = m.parameter("p")
    u = m.variable("u", ub=2)
    v = m.variable("v", ub=8)
    m.constraint((u+v) / p <= 2)
    m.minimize((0.5*4)*u/2 - v)
    solver = m.compile()
    assert solver.solve(p=3)[u, v] == (0.0, 6.0)
    assert solver.solve(p=-1)[u, v] == (0.0, 8.0)
    with pytest.raises(SolveError) as err:
        solver.solve(p=0)
    assert err.value.status == INVALID


def test_objective_scale_overflow():
    m = Model()
    p = m.parameter("p")
    x = m.variable("x", step=100, ub=100)
    m.minimize(p * x)
    solver = m.compile()
    with pytest.raises(SolveError) as err, np.errstate(over="ignore"):
        solver.solve(p=-1e307)
    assert err.value.status == NUMERICAL
    assert solver.solve(p=-2)[x] == 100.0


@pytest.mark.parametrize("value", [10**400, -(10**400)])
def test_integer_constants_outside_float64_range(value):
    with pytest.raises(ValueError):
        relu(value)
    with pytest.raises(ValueError):
        Model().variable("x", ub=value)


@pytest.mark.parametrize("count", [1, 2])
def test_large_intervals_return_a_valid_optimum_or_report_numerical_failure(count):
    m = Model()
    bound = m.parameter("bound")
    xs = tuple(m.variable(str(i), lb=-bound, ub=bound) for i in range(count))
    m.minimize(abs(sum(xs)))
    solver = m.compile()
    # The endpoints are finite, but the width of the attainable sum can overflow.
    with np.errstate(over="ignore", invalid="ignore"):
        try:
            point = solver.solve(bound=1e308/count)
        except SolveError as err:
            assert err.status == NUMERICAL
        else:
            assert point[xs] == (0,) * count
    assert solver.solve(bound=1)[xs] == (0,) * count


@pytest.mark.parametrize(
    ("cost", "expected"),
    [
        (lambda w, x: w * abs(2*x - 1), 0.5),
        (lambda w, x: w*abs(x) + w*abs(x - 1), 0),
        (lambda w, x: w*relu(x) + w*relu(x - 1), 0),
    ],
)
def test_extreme_penalties_preserve_optimality_or_report_numerical_failure(cost, expected):
    m = Model()
    weight = m.parameter("weight")
    x = m.variable("x", lb=-2, ub=2)
    m.minimize(cost(weight, x))
    solver = m.compile()
    with np.errstate(over="ignore", invalid="ignore"):
        try:
            point = solver.solve(weight=1e308)
        except SolveError as err:
            assert err.status == NUMERICAL
        else:
            assert point[x] == expected
    assert solver.solve(weight=1)[x] == expected


def test_unattainable_subtotal_with_a_tiny_coefficient():
    m = Model()
    price = m.parameter("price")
    x, y, z = [m.variable(name, ub=2) for name in "xyz"]
    m.constraint(price * (x+y) >= 1e200)
    m.minimize(x + y + z + abs(x + y + z))
    solver = m.compile()
    # The required subtotal would exceed even the largest finite float64.
    with pytest.raises(SolveError) as err, np.errstate(over="ignore"):
        solver.solve(price=1e-200)
    assert err.value.status in (INFEASIBLE, NUMERICAL)
    assert solver.solve(price=1e200)[x + y, z] == pytest.approx((1, 0))


@pytest.mark.parametrize("kind", ["cap", "target"])
def test_overflow_near_a_grid_boundary_never_returns_the_wrong_tick(kind):
    m = Model()
    p, t = m.parameter("price"), m.parameter("target")
    x = m.variable("x", ub=2, step=0.1)
    if kind == "cap":
        m.constraint(p * x <= t)
        m.minimize(-x)
    else:
        m.minimize(abs(p*x - t))
    solver = m.compile()
    # The grid boundary at tick 15 requires a product outside float64 range.
    with np.errstate(over="ignore", invalid="ignore"):
        try:
            point = solver.solve(price=1e308, target=1.5e308)
        except SolveError as err:
            assert err.status == NUMERICAL
        else:
            assert point[x] == 1.5
    assert solver.solve(price=1, target=1.5)[x] == 1.5


def test_extreme_bound_on_a_signed_sum_cannot_displace_the_zero_optimum():
    m = Model()
    cap = m.parameter("cap")
    x, y = [m.variable(name, lb=-5e307, ub=5e307) for name in "xy"]
    m.constraint(x - y >= 0, x - y <= cap)
    m.minimize(abs(x - y))
    solver = m.compile()
    with np.errstate(over="ignore", invalid="ignore"):
        try:
            point = solver.solve(cap=9e307)
        except SolveError as err:
            assert err.status == NUMERICAL
        else:
            assert point[x, y] == (0, 0)
    assert solver.solve(cap=1)[x, y] == (0, 0)


def test_overflow_between_neighboring_ticks_cannot_change_the_nearest_point():
    m = Model()
    price, target = m.parameter("price"), m.parameter("target")
    x = m.variable("x", ub=2, integer=True)
    m.minimize(abs(price*x - target))
    solver = m.compile()
    # Only the cost at the second tick requires an overflowing product.
    with np.errstate(over="ignore", invalid="ignore"):
        try:
            point = solver.solve(price=1e308, target=1.25e308)
        except SolveError as err:
            assert err.status == NUMERICAL
        else:
            assert point[x] == 1
    assert solver.solve(price=1, target=1.25)[x] == 1


def test_tiny_subtotal_gap_is_not_masked_by_unrelated_large_bounds():
    m = Model()
    x, y = [m.variable(name, lb=1e-19, ub=1) for name in "xy"]
    z = m.variable("z", ub=1)
    cap = m.parameter("cap")
    m.constraint(x + y <= cap)
    m.minimize(abs(x + y + z))
    s = m.compile()
    with pytest.raises(SolveError) as err:
        s.solve(cap=1e-19)
    assert err.value.status in (INFEASIBLE, NUMERICAL)
    assert s.solve(cap=2e-19)[x, y, z] == pytest.approx((1e-19, 1e-19, 0), abs=0, rel=1e-14)
