"""Typed callers use the same public objects and units as untyped callers."""

import numpy as np

import plira as pla


def test_typed_model() -> None:
    model = pla.Model()
    budget: pla.Expression = model.parameter("budget")
    weight = model.parameter("weight")
    x: pla.Expression = model.variable("x", ub=pla.relu(budget), step=0.001)
    y = model.variable("y", ub=0.01, step=0.001)
    limit: pla.Constraint = x + y <= budget
    model.constraint(limit, robust=True)
    model.minimize(weight * abs(0.007 - x), -y)

    fixed = {"weight": 1.0}
    solver: pla.Solver = model.compile(**fixed)
    other: pla.Solver = model.compile(weight=0)
    assert solver.parameters == ("budget",)
    assert solver.variables == ("x", "y")
    result: pla.Solution = solver.solve(budget=np.float64(0.012))
    size: float | int = result[x]
    values: tuple[float | int, ...] = result[x, y]
    total: float | int = result[x + y]
    assert size == 0.007
    assert values == (0.007, 0.005)
    assert total == 0.012
    assert other.solve(budget=0.012)[y] == 0.01


def test_comparisons_accept_explicit_none_bounds() -> None:
    m = pla.Model()
    x = m.variable("x", ub=10)
    m.constraint(x >= 2, x <= 5, lb=None, ub=None)
    m.minimize(-x)
    assert m.compile().solve()[x] == 5


def test_constraint_overloads() -> None:
    m = pla.Model()
    cap = m.parameter("cap")
    x, y = [m.variable(name, ub=10) for name in "xy"]
    m.constraint(x, y, lb=np.float64(1.5))
    m.constraint(x + y, ub=cap)
    m.constraint(x - y, lb=-2, ub=3, robust=True)
    m.minimize(-x, -y)
    solver = m.compile()
    assert solver.solve(cap=4)[x, y] == (2.5, 1.5)
    assert solver.solve(cap=8)[x, y] == (3, 2)


def test_relu_overloads() -> None:
    m = pla.Model()
    x = m.variable("x", ub=np.int64(2))
    numeric: float = pla.relu(np.float32(-1))
    symbolic: pla.Expression = pla.relu(1 - x)
    assert isinstance(numeric, float) and numeric == 0
    assert isinstance(symbolic, pla.Expression)
    m.minimize(symbolic, x)
    assert m.compile().solve()[x, symbolic] == (1, 0)
