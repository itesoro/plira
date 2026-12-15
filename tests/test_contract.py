"""Public interface, diagnostics and the structural acceptance boundary."""

import math

import numpy as np
import pytest

from plira import INFEASIBLE, INVALID, NUMERICAL, Model, SolveError, UnsupportedModel, relu


def test_freeze_and_reuse_without_aliases():
    m = Model()
    b = m.parameter("budget")
    t = m.parameter("target")
    x = m.variable("x", ub=8, integer=True)
    y = m.variable("y", ub=10, integer=True)
    m.constraint(x + y <= b)
    m.minimize(2*relu(t - x) + abs(7 - y))
    s = m.compile()
    assert s.parameters == ("budget", "target")
    assert s.variables == ("x", "y")
    first = s.solve(target=6, budget=10)
    assert first[x, y] == (6, 4)
    assert s.solve(budget=5, target=3)[x, y] == (3, 2)
    assert first[x, y] == (6, 4)
    m.constraint(x <= 3)
    z = m.variable("z", ub=5)
    new = m.compile()
    point = new.solve(budget=10, target=6)
    assert point[x, y] == (3, 7)
    assert 0 <= point[z] <= 5
    assert s.solve(budget=10, target=6)[x, y] == first[x, y]


def test_shared_bounds_apply_to_each_expression():
    m = Model()
    target = m.parameter("target")
    direction = m.parameter("direction")
    x, y = [m.variable(name, ub=20, integer=True) for name in "xy"]
    result = m.constraint(x - target, y - target, lb=-5, ub=5)
    assert result is None
    m.minimize(direction * (x - y))
    solver = m.compile()
    assert solver.solve(target=10, direction=1)[x, y] == (5, 15)
    assert solver.solve(target=12, direction=-1)[x, y] == (17, 7)


def test_one_sided_bounds_leave_the_other_side_unrestricted():
    m = Model()
    direction = m.parameter("direction")
    x, y = [m.variable(name, lb=-5, ub=5) for name in "xy"]
    m.constraint(x, lb=None, ub=0)
    m.constraint(y, lb=0, ub=None)
    m.minimize(direction * (x - y))
    solver = m.compile()
    assert solver.solve(direction=1)[x, y] == (-5, 5)
    assert solver.solve(direction=-1)[x, y] == (0, 0)


def test_parameter_bounds_can_coincide_or_be_infeasible():
    m = Model()
    a, b = [m.parameter(name) for name in "ab"]
    x = m.variable("x", ub=10, step=0.25)
    m.constraint(x, lb=a+1, ub=b-1)
    m.minimize(-x)
    solver = m.compile(a=1)
    assert solver.solve(b=3)[x] == 2
    with pytest.raises(SolveError) as err:
        solver.solve(b=2)
    assert err.value.status == INFEASIBLE
    assert solver.solve(b=3.4)[x] == 2.25


def test_rejected_constraints_preserve_the_model():
    m = Model()
    p = m.parameter("p")
    x = m.variable("x", ub=2)
    m.minimize(-x)
    assert m.compile(p=-1e308).solve()[x] == 2

    # Evaluating the rejected lower bound at p = -1e308 would overflow.
    with pytest.raises(TypeError):
        m.constraint(p, x <= 1, lb=1e308)
    assert m.compile(p=-1e308).solve()[x] == 2


def test_constraint_overflow_leaves_no_partial_bounds():
    m = Model()
    p = m.parameter("p")
    x = m.variable("x", ub=2)
    m.minimize(-x)

    # Comparing -1e308 with 1e308 by subtraction can overflow.
    try:
        m.constraint(p, 0*x - 1e308, lb=1e308)
    except ValueError:
        assert m.compile(p=-1e308).solve()[x] == 2
        m.constraint(p, lb=3)
        with pytest.raises(SolveError) as err:
            m.compile(p=2).solve()
        assert err.value.status == INFEASIBLE
        assert m.compile(p=3).solve()[x] == 2
    else:
        # A deferred comparison must still prevent a solution.
        with pytest.raises((ValueError, SolveError)) as err:
            m.compile(p=1e308).solve()
        if isinstance(err.value, SolveError):
            assert err.value.status in (INFEASIBLE, NUMERICAL)


def test_mixed_arguments_are_rejected_before_bound_arithmetic():
    m = Model()
    x = m.variable("x", ub=2)
    expr = 0*x - 1e308
    with pytest.raises(TypeError):
        m.constraint(expr, x <= 1, lb=1e308)
    with pytest.raises(TypeError):
        m.constraint(x <= 1, expr, lb=1e308)


def test_rejected_bound_preserves_expressions_created_during_conversion():
    m = Model()
    p = m.parameter("p")
    x = m.variable("x", ub=2)
    m.minimize(-x)
    solution = m.compile(p=2).solve()
    expressions = []

    class Bound(float):
        def __float__(self):
            expressions.append(p + 8)
            return super().__float__()

    with pytest.raises(ValueError):
        m.constraint(x, lb=Bound(math.inf))
    assert solution[p + 100] == 102
    for expr in expressions:
        assert solution[expr] == 10


def test_failed_edits_leave_declarations_and_constraints_usable():
    m = Model()
    with pytest.raises(ValueError):
        m.variable("x", ub=math.inf)
    x, y = [m.variable(name, ub=5) for name in "xy"]
    m.constraint(x - y, y - x, ub=2, robust=True)
    with pytest.raises(TypeError):
        m.constraint(x, y, ub=x)
    with pytest.raises(TypeError):
        m.constraint(x <= 1, y)
    with pytest.raises(ValueError):
        m.minimize(x, Model().parameter("p"))
    m.minimize(-x - y)
    assert m.compile().solve()[x, y] == (2, 2)


def test_invalid_constraint_bounds_and_arguments():
    m = Model()
    x = m.variable("x", ub=5)
    foreign = Model().parameter("p")
    with pytest.raises(ValueError):
        m.constraint(lb=0)
    with pytest.raises(ValueError):
        m.constraint(foreign, ub=1)
    with pytest.raises(ValueError):
        m.constraint(x, lb=foreign)
    with pytest.raises(ValueError):
        m.constraint(x, ub=math.inf)
    with pytest.raises(TypeError):
        m.constraint(x, lb=None, ub=None)
    with pytest.raises(TypeError):
        m.constraint(x, x <= 2, lb=1)
    with pytest.raises(TypeError):
        m.constraint(x <= 2, ub=2)
    with pytest.raises(TypeError):
        m.constraint(x, 0, 1)
    with pytest.raises(TypeError):
        m.constraint(1, ub=2)
    with pytest.raises(TypeError):
        m.constraint(x, lb=x)
    with pytest.raises(TypeError):
        m.constraint(x, ub=True)


def test_bounds_still_require_affine_expressions_at_compilation():
    m = Model()
    x = m.variable("x", ub=5)
    m.constraint(abs(x - 2), ub=1)
    m.minimize(x)
    with pytest.raises(TypeError):
        m.compile()


def test_parameter_arithmetic_and_runtime_sign_changes():
    m = Model()
    a, b, p = [m.parameter(k) for k in ("a", "b", "p")]
    x = m.variable("x", lb=-3, ub=2+abs(a))
    y = m.variable("y", lb=-4, ub=6)
    m.constraint(p * (x-y) <= a / b)
    m.minimize(abs(x - b) + 2*abs(y + 0.5) + relu(2*(y-x) - b))
    solver = m.compile()
    assert solver.solve(a=1, b=2, p=1)[x, y] == (0.0, -0.5)
    assert solver.solve(a=1, b=2, p=-1)[x, y] == (2.0, -0.5)
    assert solver.solve(a=1, b=2, p=0)[x, y] == (2.0, -0.5)
    with pytest.raises(SolveError) as err:
        solver.solve(a=1, b=0, p=1)
    assert err.value.status == INVALID
    with pytest.raises(SolveError) as err:
        solver.solve(a=-1, b=1, p=0)
    assert err.value.status == INFEASIBLE


def test_parameter_named_self_and_names_with_spaces():
    m = Model()
    a = m.parameter("self")
    b = m.parameter("expected value")
    x = m.variable("x[0]", ub=a)
    m.minimize(abs(b - x))
    assert m.compile().solve(**{"self": 4, "expected value": np.float64(3.2)})[x] == 3.2


def test_errors_on_bad_parameters_are_recoverable():
    m = Model()
    a = m.parameter("a")
    x = m.variable("x", ub=3)
    m.minimize(a * abs(x - 2))
    s = m.compile()
    for params in ({}, {"other": 1}, {"a": 1, "b": 1}, {"a": "1"}):
        with pytest.raises(TypeError):
            s.solve(**params)
    with pytest.raises(ValueError):
        s.solve(a=(2**53 + 1))
    for v in [math.inf, -math.inf, math.nan, -1]:
        with pytest.raises(SolveError) as err:
            s.solve(a=v)
        assert err.value.status == INVALID
        assert s.solve(a=1)[x] == 2.0


def test_overflow_in_dynamic_coefficients():
    m = Model()
    a = m.parameter("a")
    x = m.variable("x", ub=1)
    m.minimize((a * a) * x)
    s = m.compile()
    for v in [1e-250, 1e300]:
        with pytest.raises(SolveError) as err, np.errstate(over="ignore", under="ignore"):
            s.solve(a=v)
        assert err.value.status == NUMERICAL
    assert s.solve(a=-3)[x] == 0.0


@pytest.mark.parametrize("value", [-1, 0, math.nan, math.inf, -math.inf])
def test_bad_step(value):
    with pytest.raises(ValueError):
        Model().variable("x", ub=10, step=value)


def test_invalid_expressions_and_arguments():
    m = Model()
    with pytest.raises(ValueError):
        m.compile()
    with pytest.raises(ValueError):
        m.parameter("")
    with pytest.raises(ValueError):
        m.parameter(0)
    with pytest.raises(TypeError):
        m.variable("a", ub=1, integer=1)
    with pytest.raises(TypeError):
        m.variable("a", ub=True)
    with pytest.raises(ValueError):
        m.variable("a", ub=(2**53 + 1))
    with pytest.raises(ValueError):
        m.variable("a", ub=1, integer=True, step=2)
    p = m.parameter("p")
    x = m.variable("x", ub=1)
    y = m.variable("y", ub=p)
    with pytest.raises(ValueError):
        m.parameter("p")
    with pytest.raises(ValueError):
        m.variable("p", ub=2)
    with pytest.raises(TypeError):
        m.variable("q", ub=x)
    with pytest.raises(TypeError):
        m.variable("q", ub=1, step=p)
    with pytest.raises(TypeError):
        m.constraint(x)
    with pytest.raises(TypeError):
        m.constraint(x <= 1, robust="yes")
    with pytest.raises(ValueError):
        m.constraint()
    with pytest.raises(TypeError):
        bool(x)
    with pytest.raises(TypeError):
        bool(0 <= x <= 1)
    with pytest.raises(TypeError):
        _ = x * y
    with pytest.raises(TypeError):
        _ = x / y
    with pytest.raises(ZeroDivisionError):
        _ = x / 0
    with pytest.raises(ZeroDivisionError):
        _ = p / 0
    with pytest.raises(TypeError):
        _ = abs(x) * relu(y)
    with pytest.raises(ValueError):
        _ = x + Model().parameter("x")
    with pytest.raises(TypeError):
        m.constraint(Model().parameter("x") <= 1)
    with pytest.raises(ValueError):
        m.compile()
    m.minimize(2 * x)
    with pytest.raises(ValueError):
        m.minimize(y)
    assert m.compile().solve(p=1)[x, y] == (0.0, 0.0)


@pytest.mark.parametrize(
    "expr",
    [
        lambda x: -abs(x),
        lambda x: -relu(x),
        lambda x: -2 * (relu(x)+5),
    ],
)
def test_reject_negative_weight(expr):
    m = Model()
    x = m.variable("x", ub=1)
    m.minimize(expr(x))
    with pytest.raises(ValueError):
        m.compile()


def test_reject_nonlinear_rows_or_nested_penalties():
    m = Model()
    x = m.variable("x", ub=2)
    m.constraint(abs(x) <= 1)
    m.minimize(x)
    with pytest.raises(TypeError):
        m.compile()
    m = Model()
    x = m.variable("x", ub=2)
    m.minimize(relu(abs(x) - 1))
    with pytest.raises(TypeError):
        m.compile()


def test_equal_objectives_prefer_zero_instead_of_gratuitous_motion():
    m = Model()
    a = m.parameter("a")
    x = m.variable("x", lb=-1, ub=10)
    y = m.variable("y", lb=-1, ub=5)
    m.minimize(abs(x - y) + a*(x-y))
    s = m.compile()
    assert s.solve(a=0)[x, y] == (0.0, 0.0)
    assert s.solve(a=1)[x, y] == (0.0, 0.0)


def test_two_shared_directions_fail_before_solving():
    m = Model()
    x, y, z = [m.variable(k, ub=1) for k in "xyz"]
    m.minimize(abs(x + y - z) + relu(x + z))
    with pytest.raises(UnsupportedModel):
        m.compile()


def test_unequal_steps_require_equal_impact():
    m = Model()
    x = m.variable("x", step=0.01, ub=0.1)
    y = m.variable("y", step=0.02, ub=0.2)
    m.minimize(abs(x + y))
    with pytest.raises(UnsupportedModel):
        m.compile()


def test_mixed_shared_variables():
    m = Model()
    x = m.variable("x", ub=1, integer=True)
    y = m.variable("y", ub=2)
    m.constraint(x + y == 1)
    m.minimize(-x)
    with pytest.raises(UnsupportedModel):
        m.compile()


def test_static_negative_lower_robust_variables_are_rejected():
    m = Model()
    x = m.variable("x", lb=-1, ub=1)
    m.constraint(x <= 0, robust=True)
    m.minimize(-x)
    with pytest.raises(ValueError):
        m.compile()


def test_scalar_constraints_and_constant_results():
    m = Model()
    p = m.parameter("p")
    v = m.variable("v", lb=1, ub=3)
    m.constraint(p >= 0, v - v == 0)
    m.minimize(relu(-2) + abs(-p))
    s = m.compile()
    assert 1.0 <= s.solve(p=1)[v] <= 3.0
    with pytest.raises(SolveError) as err:
        s.solve(p=-1)
    assert err.value.status == INFEASIBLE


def test_equality_compiling_twice_is_stable():
    m = Model()
    x = m.variable("x", ub=5, integer=True)
    y = m.variable("y", ub=5, integer=True)
    total = m.parameter("total")
    m.constraint(x + y == total)
    m.minimize(x)
    s0 = m.compile()
    s1 = m.compile()
    for value in (6, 0, 10, 4, 6):
        expected = (max(0, value - 5), min(5, value))
        assert s0.solve(total=value)[x, y] == s1.solve(total=value)[x, y] == expected


def test_long_expression_with_a_shared_total():
    m = Model()
    xs = [m.variable(f"x{i}", ub=1000, integer=True) for i in range(4096)]
    m.constraint(sum(xs) == 2 * len(xs))
    m.minimize(sum(abs(x - 2) + relu(x - 3) for x in reversed(xs)))
    assert m.compile().solve()[tuple(xs)] == (2,) * len(xs)


def test_invalid_penalty_weights_do_not_poison_later_solves():
    m = Model()
    p = m.parameter("p")
    x = m.variable("x", ub=10)
    m.minimize(p * abs(x - 3))
    s = m.compile()
    for value in (-1, float("nan")):
        with pytest.raises(SolveError) as err:
            s.solve(p=value)
        assert err.value.status == INVALID
    assert s.solve(p=2)[x] == 3.0


def test_no_penalty_and_no_constraints():
    m = Model()
    x = m.variable("x", lb=-1, ub=2.75, integer=True)
    m.minimize(-x)
    assert m.compile().solve()[x] == 2


def test_direct_bounds_can_exclude_whole_grid():
    m = Model()
    x = m.variable("x", lb=1.5, ub=1.75, integer=True)
    m.minimize(-x)
    with pytest.raises(SolveError) as err:
        m.compile().solve()
    assert err.value.status == INFEASIBLE
