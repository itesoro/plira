"""Compile-time structure checks and runtime feasibility are independent."""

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


@pytest.mark.parametrize("step", [None, 0.25])
def test_overlapping_penalty_arguments_need_different_sums(step):
    m = Model()
    x, y, z = [m.variable(k, ub=6, step=step) for k in "xyz"]
    m.minimize(relu(x + y - 4) + abs(y + z - 7))
    with pytest.raises(UnsupportedModel):
        m.compile()


class Name(str):
    __hash__ = str.__hash__

    def __eq__(self, other):
        return type(other) is type(self) and super().__eq__(other)

    def __repr__(self):
        raise RuntimeError("redacted")


def test_custom_string_names_work_at_compile_and_solve_time():
    m = Model()
    name = Name("budget")
    budget = m.parameter(name)
    x = m.variable("x", ub=budget)
    m.minimize(-x)
    inputs = {name: 5}
    assert m.compile(**inputs).solve()[x, budget] == (5, 5)
    assert m.compile().solve(**inputs)[x, budget] == (5, 5)


def test_parameter_errors_with_custom_string_names():
    m = Model()
    budget = m.parameter(Name("budget"))
    x = m.variable("x", ub=budget)
    m.minimize(-x)
    with pytest.raises(ValueError):
        m.compile(**{Name("other"): 1})
    with pytest.raises(TypeError):
        m.compile(**{Name("budget"): None})
    solver = m.compile()
    with pytest.raises(TypeError):
        solver.solve(**{Name("budget"): 1, "budget": 2})
    with pytest.raises(TypeError):
        solver.solve()
    with pytest.raises(TypeError):
        solver.solve(**{Name("other"): 1})
    with pytest.raises(TypeError):
        solver.solve(budget=None)
    with pytest.raises(ValueError):
        solver.solve(budget=(2**53 + 1))
    assert solver.solve(budget=3)[x] == 3


def test_conflicting_sums_with_custom_string_names():
    m = Model()
    x, y, z, w = [m.variable(Name(c), ub=2) for c in "xyzw"]
    m.constraint(x + y <= 1, y + z <= 1)
    m.minimize(0)
    with pytest.raises(UnsupportedModel):
        m.compile()
    m.constraint(x + y + z + w <= 2)
    with pytest.raises(UnsupportedModel):
        m.compile()


def test_unequal_coefficients_on_a_common_grid():
    m = Model()
    x, y = [m.variable(k, ub=4, step=0.25) for k in "xy"]
    m.minimize(abs(2*x + 3*y - 5))
    with pytest.raises(UnsupportedModel):
        m.compile()


def test_a_subtotal_can_have_a_limit_but_cannot_have_a_separate_penalty():
    m = Model()
    x, y, z = [m.variable(k, ub=4) for k in "xyz"]
    m.constraint(x + y <= 3, x + y + z <= 8)
    m.minimize(abs(x + y + z - 6), relu(x + y - 2))
    with pytest.raises(UnsupportedModel):
        m.compile()


def test_solver_reports_each_failure_and_recovers():
    m = Model()
    cap, total = m.parameter("cap"), m.parameter("total")
    x, y = [m.variable(k, ub=cap, integer=True) for k in "xy"]
    m.constraint(x + y == total)
    m.minimize(-x)
    solver = m.compile()
    for cap_value, requested, status in (
        (2, 5, INFEASIBLE),
        (2, float("nan"), INVALID),
        (1e30, 3, NUMERICAL),
    ):
        with pytest.raises(SolveError) as err:
            solver.solve(cap=cap_value, total=requested)
        assert err.value.status == status
        assert solver.solve(cap=2, total=3)[x, y] == (2, 1)


def test_failed_compilation_preserves_an_existing_solver():
    m = Model()
    x = m.variable("x", ub=2)
    y = m.variable("y", ub=2)
    m.minimize(y - x)
    solver = m.compile()
    assert solver.solve()[x, y] == (2, 0)
    m.constraint(x + 2*y <= 2)
    with pytest.raises(UnsupportedModel):
        m.compile()
    assert solver.solve()[x, y] == (2, 0)


def test_multiple_couplings_are_rejected_before_solving():
    m = Model()
    a, b, c = [m.parameter(k) for k in "abc"]
    x, y, z = [m.variable(k, integer=True, ub=4) for k in "xyz"]
    m.constraint(1 + a*x + b*y + c*z <= 8, 1 + a*x + b*y + c*z >= -7, robust=True)
    m.constraint(x - y + z >= -2, x - y + z <= 3)
    m.minimize(2*abs(x - y + z - 2) + 3*relu(5 - x - y - z) - y + 0.25*z)
    with pytest.raises(UnsupportedModel):
        m.compile()


def test_discrete_and_continuous_variables_cannot_share_a_weighted_sum():
    m = Model()
    p = m.parameter("p")
    x = m.variable("x", lb=-0.5, ub=1, step=0.25)
    y = m.variable("y", lb=0, ub=4)
    m.constraint(x + 2*y == p)
    m.minimize(2*abs(x - 0.24) + abs(y - 1))
    with pytest.raises(UnsupportedModel):
        m.compile()


def test_fixing_equal_costs_makes_a_budget_compatible_with_the_total():
    m = Model()
    a, b, cap = [m.parameter(k) for k in ("a", "b", "cap")]
    x = m.variable("x", integer=True, ub=6)
    y = m.variable("y", integer=True, ub=3)
    spent = a*x + b*y
    m.constraint(spent <= cap, robust=True)
    m.minimize(500*abs(5 - x - y) + spent)
    with pytest.raises(UnsupportedModel):
        m.compile()
    with pytest.raises(UnsupportedModel):
        m.compile(a=102, b=100)
    solver = m.compile(a=100, b=100)
    assert sum(solver.solve(cap=505)[x, y]) == 5
    assert sum(solver.solve(cap=499)[x, y]) == 4
