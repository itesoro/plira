"""Compile several independent, checked variants from one symbolic model."""

import math

import pytest

from plira import INVALID, Model, SolveError, UnsupportedModel, relu


def test_binding_keeps_free_parameter_order_and_existing_solvers():
    m = Model()
    p, q, r, s = [m.parameter(k) for k in ("p", "q", "r", "s")]
    x = m.variable("x", ub=relu(2 * p + q))
    m.minimize(abs(x - r / s))
    generic = m.compile()
    fixed = m.compile(p=2, r=10)
    other = m.compile(s=4, r=4, q=3, p=2)
    assert fixed.parameters == ("q", "s")
    assert other.parameters == ()
    assert fixed.solve(q=1, s=2)[x] == 5
    assert fixed.solve(q=0, s=1)[x] == 4
    assert other.solve()[x] == 1
    assert generic.solve(p=3, q=2, r=15, s=3)[x] == 5
    with pytest.raises(TypeError):
        fixed.solve(q=1, r=10, s=1)
    assert other.solve()[x] == 1


def test_zero_weight_allows_each_single_direction_to_compile():
    m = Model()
    first = m.parameter("pair:x-z")
    second = m.parameter("pair:y-z")
    t = m.parameter("t")
    x, y, z = (m.variable(name, ub=10, step=0.1) for name in "xyz")
    m.minimize(
        first * abs(x - z - t) + relu(2 * second - 1) * abs(y - z - t),
        x + y + z,
    )
    with pytest.raises(UnsupportedModel):
        m.compile()

    def variant(a, b):
        return m.compile(**{"pair:x-z": a, "pair:y-z": b})

    left, right, off = variant(1, 0), variant(0, 1), variant(0, 0)
    with pytest.raises(UnsupportedModel):
        variant(1, 1)
    assert left.parameters == right.parameters == off.parameters == ("t",)
    assert left.variables == right.variables == off.variables == ("x", "y", "z")
    for t in (0.0, 0.3, 5.2, 1.7):
        assert left.solve(t=t)[x, y, z] == (t, 0, 0)
        assert right.solve(t=t)[x, y, z] == (0, t, 0)
        assert off.solve(t=t)[x, y, z] == (0, 0, 0)


def test_fixed_zero_variables_remain_queryable_and_respect_constraints():
    m = Model()
    gate, size, factor = [m.parameter(k) for k in ("gate", "size", "factor")]
    x = m.variable("x", ub=gate * size)
    y = m.variable("y", ub=(1 - gate) * size)
    z = m.variable("z", ub=size)
    m.constraint(factor * x + 2 * y + z <= 12, robust=True)
    m.minimize(abs(x + z - 12) + abs(y + z - 6), -z)
    with pytest.raises(UnsupportedModel):
        m.compile()
    s = m.compile(gate=1, factor=1)
    assert s.solve(size=8)[x, y, z] == (6, 0, 6)
    with pytest.raises(UnsupportedModel):
        m.compile(gate=0, factor=1)


def test_disabled_term_tolerates_a_zero_denominator():
    m = Model()
    gate = m.parameter("gate")
    p = m.parameter("p")
    x = m.variable("x", ub=5)
    m.minimize(gate * abs(x / p - 2) - x)
    with pytest.raises(ZeroDivisionError):
        m.compile(gate=1, p=0)
    assert m.compile(gate=0, p=0).solve()[x] == 5
    disabled = m.compile(gate=0)
    assert disabled.solve(p=0)[x] == 5
    with pytest.raises(SolveError) as failure:
        m.compile(gate=1).solve(p=0)
    assert failure.value.status == INVALID
    # A per-call weight cannot remove a required divisor from the compiled problem.
    with pytest.raises(SolveError) as failure:
        m.compile().solve(gate=0, p=0)
    assert failure.value.status == INVALID


def test_binding_rejects_bad_names_and_values():
    m = Model()
    gate = m.parameter("gate")
    x = m.variable("x", ub=3)
    m.minimize(gate * abs(x))
    for name in ("unknown", "x"):
        with pytest.raises(ValueError):
            m.compile(**{name: 0})
    for value in (float("nan"), math.inf, -math.inf):
        with pytest.raises(ValueError):
            m.compile(gate=value)
    with pytest.raises(ValueError):
        m.compile(gate=-1)
    with pytest.raises(TypeError):
        m.compile(gate="0")


@pytest.mark.parametrize("name", ["self", "backend", "fixed"])
def test_parameter_names_are_not_reserved_by_compile(name):
    m = Model()
    p = m.parameter(name)
    x = m.variable("x", ub=p)
    m.minimize(-x)
    assert m.compile(**{name: 6}).solve()[x, p] == (6, 6)
    assert m.compile().solve(**{name: 3})[x, p] == (3, 3)


def test_only_compile_time_zeros_can_remove_a_second_sum():
    m = Model()
    gate = m.parameter("gate")
    x, y, z = (m.variable(name, ub=2, integer=True) for name in "xyz")
    m.minimize(abs(x + y - 2) + gate * abs(y + z - 1), x + z)
    with pytest.raises(UnsupportedModel):
        m.compile()
    assert m.compile(gate=0).solve()[x, y, z] == (0, 2, 0)


def _all_bindings(model, values, *variables):
    """Vary only which inputs arrive before compilation."""
    keys = tuple(values)
    for mask in range(1 << len(keys)):
        fixed = {k: values[k] for i, k in enumerate(keys) if mask & (1 << i)}
        active = {k: values[k] for k in keys if k not in fixed}
        yield fixed, model.compile(**fixed).solve(**active)[variables]


def test_bind_every_subset_preserves_grid_boundaries():
    m = Model()
    high, low = m.parameter("high"), m.parameter("low")
    x = m.variable("x", ub=high - low, step=0.001)
    m.minimize(-x)
    for fixed, result in _all_bindings(m, dict(high=0.12, low=0.07), x):
        assert result == (0.05,), fixed


def test_partial_binding_preserves_small_terms_after_cancellation():
    m = Model()
    a, b, c, identity = [m.parameter(key) for key in ("a", "b", "c", "identity")]
    term = relu(identity * (a + b) / identity)
    x = m.variable("x", ub=term - c)
    m.minimize(-x)
    params = dict(a=2**50, b=0.07, c=2**50, identity=1)
    for fixed, result in _all_bindings(m, params, x):
        assert result == (0.07,), fixed


def test_boolean_flags_bind_the_same_way_as_zero_and_one_at_runtime():
    m = Model()
    gate = m.parameter("gate")
    x = m.variable("x", ub=4)
    m.minimize(gate * abs(x - 1), -x)
    s = m.compile()
    for flag, expected in ((True, (1,)), (False, (4,))):
        assert m.compile(gate=flag).solve()[x,] == s.solve(gate=flag)[x,] == expected


@pytest.mark.parametrize("step", [None, 0.1, 0.001, 0.025])
def test_scalar_arithmetic_agrees_for_every_binding(step):
    m = Model()
    a, b, weight, divisor = [m.parameter(k) for k in ("a", "b", "weight", "divisor")]
    size = relu(abs(a - b) * weight / divisor)
    x = m.variable("x", ub=2, step=step)
    y = m.variable("y", ub=size, step=step)
    m.constraint(x + y <= 2 * size)
    m.minimize(abs(x - size), -y, x)
    for av, bv in [(0.12, 0.07), (0.07, 0.12), (0.33, 0.2), (1.0, 0.7), (1.25, 0.625)]:
        for w, d in ((-1, -1), (0, 1), (3, 4), (1, 1), (1, -1)):
            values = dict(a=av, b=bv, weight=w, divisor=d)
            variants = _all_bindings(m, values, x, y)
            _, reference = next(variants)
            for fixed, result in variants:
                assert result == reference, (values, fixed, result, reference)


@pytest.mark.parametrize("step", [0.001, 0.025, 0.1, 0.5])
def test_bound_and_breakpoint_at_the_same_tick_after_binding(step):
    m = Model()
    p, t = m.parameter("p"), m.parameter("t")
    x = m.variable("x", ub=2, step=step)
    y = m.variable("y", ub=2, step=step)
    m.constraint(p * x <= t)
    m.minimize(relu(t - p * y), -x + y)
    num, den = {0.001: (1, 1000), 0.025: (1, 40), 0.1: (1, 10), 0.5: (1, 2)}[step]
    for factor in (0.7, 1.3, 1.0, 3.0, 257.0):
        for k in (1, 2, 3):
            boundary = (k * (num * factor)) / den
            for value, expected in (
                (math.nextafter(boundary, 0), (k - 1, k)),
                (boundary, (k, k)),
                (math.nextafter(boundary, math.inf), (k, k + 1)),
            ):
                for fixed, result in _all_bindings(m, dict(p=factor, t=value), x, y):
                    assert result == tuple(i * num / den for i in expected), (
                        fixed,
                        step,
                        factor,
                        value,
                        result,
                        expected,
                    )


def test_compile_and_solve_reject_the_same_inexact_integers():
    m = Model()
    a = m.parameter("a")
    x = m.variable("x", ub=a)
    m.minimize(-x)
    s = m.compile()
    for value in (2**53 + 1, 2**53 + 2, -(2**53 + 2)):
        for f in (m.compile, s.solve):
            with pytest.raises(ValueError):
                f(a=value)


def test_opposite_terms_cancel_before_structural_checks():
    m = Model()
    p = m.parameter("p")
    x, y, z = [m.variable(name, ub=5, integer=True) for name in "xyz"]
    m.minimize(abs(x + y - 4) + (p - p) * abs(y + z - 2), x + z)
    solver = m.compile()
    assert solver.parameters == ("p",)
    with pytest.raises(SolveError) as err:
        solver.solve(p=math.nan)
    assert err.value.status == INVALID
    assert solver.solve(p=7)[x, y, z, p] == (0, 4, 0, 7)


def test_common_factor_survives_sign_changes_and_swapped_operands():
    m = Model()
    a = m.parameter("a")
    x, y = [m.variable(name, ub=3, integer=True) for name in "xy"]
    m.minimize(abs(2 * a * x - (a * 2) * y - 4), x + y)
    solver = m.compile()
    for factor, expected in ((1, (2, 0)), (-2, (0, 1)), (0, (0, 0))):
        assert solver.solve(a=factor)[x, y] == expected
        assert m.compile(a=factor).solve()[x, y] == expected
