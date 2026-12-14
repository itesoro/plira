"""Query each solution through its own model expressions."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from plira import INFEASIBLE, INVALID, NUMERICAL, Model, Solution, SolveError, Solver, relu


def allocation_solver():
    m = Model()
    cap, target = m.parameter("cap"), m.parameter("target")
    x = m.variable("x", ub=cap, step=0.01)
    y = m.variable("y", ub=cap, step=0.01)
    m.constraint(x + y <= cap)
    m.minimize(abs(x - target), -y)
    return m.compile(), x, y


def test_solver_and_solution_are_created_by_compile_and_solve():
    with pytest.raises(TypeError):
        Solver()
    with pytest.raises(TypeError):
        Solution()


def test_read_in_any_order_after_other_solves():
    solver, x, y = allocation_solver()
    results = [solver.solve(cap=c, target=t) for c, t in [(1.0, 0.61), (0.5, 0.75), (0.6, 0.58)]]
    assert all(isinstance(point, Solution) for point in results)
    assert [point[x, y] for point in results] == [(0.61, 0.39), (0.5, 0.0), (0.58, 0.02)]
    assert results[0][y, x, y, x + y] == (0.39, 0.61, 0.39, 1.0)
    assert results[0][y] == 0.39
    assert results[0][y,] == (0.39,)
    assert results[0][()] == ()


def test_snapshot_includes_fixed_free_and_unused_parameters():
    m = Model()
    target = m.parameter("target")
    cap = m.parameter("cap")
    weight = m.parameter("weight")
    unused = m.parameter("unused")
    x = m.variable("x", ub=cap, step=0.25)
    y = m.variable("y", ub=target)
    objective = weight * abs(x - target) - y
    m.minimize(objective)
    solver = m.compile(weight=1.0)
    other = m.compile(target=1.25, weight=1, cap=2, unused=11)
    assert solver.parameters == ("target", "cap", "unused")
    assert solver.variables == ("x", "y")
    params = dict(target=1.25, cap=0.61, unused=7)
    a = solver.solve(**params)
    params.update(target=0.25, cap=2, unused=4)
    b = solver.solve(**params)
    c = other.solve()
    assert a[x, y, target, weight, cap, unused] == (0.5, 1.25, 1.25, 1, 0.61, 7)
    assert b[unused, y, x] == (4, 0.25, 0.25)
    assert c[unused, target, cap, weight, x] == (11, 1.25, 2, 1, 1.25)
    assert a[objective] == -0.5
    assert a[relu(y - x), -x, abs(x - y), x / weight] == (0.75, -0.5, 0.75, 0.5)
    assert b[target + cap, 1 / target, x * unused, objective] == (2.25, 4, 1, -0.25)


def test_query_signed_expressions_in_model_units():
    m = Model()
    a, b = [m.variable(name, ub=4, step=0.25) for name in "ab"]
    m.constraint(a + b == 3)
    m.minimize(abs(a - 1.25))
    result = m.compile().solve()
    difference = a - b
    assert result[a, b, difference] == (1.25, 1.75, -0.5)
    assert result[relu(-difference), relu(difference), abs(difference)] == (0.5, 0, 0.5)


def test_query_uses_the_same_grid_for_inputs_and_decisions():
    m = Model()
    a, b = m.parameter("a"), m.parameter("b")
    x = m.variable("x", ub=a, step=0.001)
    y = m.variable("y", ub=b, step=0.001)
    m.minimize(-x - y)
    for fixed in ({}, {"a": 0.12}, {"b": 0.07}, {"a": 0.12, "b": 0.07}):
        solver = m.compile(**fixed)
        inputs = {k: v for k, v in {"a": 0.12, "b": 0.07}.items() if k not in fixed}
        result = solver.solve(**inputs)
        assert result[a - b, x - y, a - y, x - b] == (0.05,) * 4
        assert result[x - y - (a - b)] == 0


@pytest.mark.parametrize("key", [0, -1, True, 1.5, "x", slice(None), (1,), None])
def test_keys_are_expressions_only(key):
    solver, x, y = allocation_solver()
    point = solver.solve(cap=1, target=0.5)
    with pytest.raises(TypeError):
        point[key]
    with pytest.raises(TypeError):
        point[x, key]
    with pytest.raises(TypeError):
        point[x <= y]
    with pytest.raises(TypeError):
        point[[x, y]]
    with pytest.raises(TypeError):
        tuple(point)


def test_same_names_from_a_different_model_are_rejected():
    solver, x, y = allocation_solver()
    result = solver.solve(cap=1, target=0.5)
    m = Model()
    p = m.parameter("cap")
    z = m.variable("x", ub=p)
    for key in (p, z, p - z, (x, z), relu(p)):
        with pytest.raises(ValueError):
            result[key]
    assert result[x, y] == (0.5, 0.5)


def test_late_expression_allowed_but_late_symbols_are_rejected():
    m = Model()
    p = m.parameter("p")
    x = m.variable("x", ub=p, integer=True)
    m.minimize(-x)
    early = m.compile()
    first = early.solve(p=3)
    q = m.parameter("q")
    y = m.variable("y", lb=q, ub=q)
    later = m.compile(q=7).solve(p=4)
    expr = relu(abs(p - 3 * x) - 1) / 2
    for result in (first, early.solve(p=3)):
        for key in (q, y, x + y, y - x, q * x, q + p, (p, y), (p - 3) * y, (p - 3) * q):
            with pytest.raises(ValueError):
                result[key]
        assert result[x, expr, p + 1] == (3, 2.5, 4)
    assert later[x, y, q, expr] == (4, 7, 7, 3.5)


def test_failure_never_changes_previous_values():
    solver, x, y = allocation_solver()
    first = solver.solve(cap=1, target=0.25)
    for cap, target, status in (
        (1.0, np.inf, INVALID),
        (-1.0, 0.25, INFEASIBLE),
        (np.nan, 1.0, INVALID),
        (1.0e26, 0.0, NUMERICAL),
    ):
        with pytest.raises(SolveError) as err:
            solver.solve(cap=cap, target=target)
        assert err.value.status == status
        assert solver.solve(cap=1, target=0.81)[x, y] == (0.81, 0.19)
        assert first[x, y] == (0.25, 0.75)


def test_only_requested_expression_is_evaluated():
    m = Model()
    gate = m.parameter("gate")
    p = m.parameter("p")
    x = m.variable("x", ub=3)
    penalty = gate * abs(x / p)
    m.minimize(penalty - x)
    result = m.compile(gate=0).solve(p=0)
    assert result[penalty] == 0
    assert result[gate * (1 / p), (1 / p) * gate, gate * relu(x / p)] == (0, 0, 0)
    with pytest.raises(ZeroDivisionError):
        result[x / p]
    with pytest.raises(ZeroDivisionError):
        result[1 / p]
    with pytest.raises(ArithmeticError):
        result[x * 1.0e308]
    assert result[p, gate, x] == (0, 0, 3)


def test_query_matches_an_objective_with_a_pruned_scalar_term():
    m = Model()
    p = m.parameter("p")
    quotient = 1 / p
    gate = m.parameter("gate")
    x = m.variable("x", ub=2)
    objective = gate * quotient - x
    m.minimize(objective)
    solver = m.compile(gate=0)
    point = solver.solve(p=0)
    assert point[objective, x, gate * quotient] == (-2.0, 2.0, 0.0)
    with pytest.raises(ZeroDivisionError):
        point[gate, quotient]
    with pytest.raises(ZeroDivisionError):
        point[abs(x / p - 1)]
    assert point[objective] == -2.0


def test_large_expression_and_repeated_subexpressions():
    m = Model()
    p = m.parameter("p")
    x = m.variable("x", ub=3)
    m.minimize(-x)
    result = m.compile().solve(p=0.5)
    shared = p + x
    for _ in range(45):
        shared = shared + shared
    assert result[shared] == 3.5 * 2**45
    assert result[sum([p] * 5000) + sum([x] * 5000)] == 17500


def test_independent_solvers_in_parallel():
    m = Model()
    t = m.parameter("target")
    x = m.variable("x", ub=1, step=0.01)
    y = m.variable("y", ub=1, step=0.01)
    m.constraint(x + y <= 1)
    m.minimize(abs(x - t), -y)
    solvers = [m.compile() for _ in range(4)]

    def run(worker):
        solver = solvers[worker]
        return [solver.solve(target=i / 100) for i in range(worker, 100, 4)]

    with ThreadPoolExecutor(max_workers=4) as pool:
        batches = list(pool.map(run, range(4)))
    for i in range(100):
        assert batches[i % 4][i // 4][x, y] == (i / 100, (100 - i) / 100)


def test_query_returns_python_numbers_in_model_units():
    m = Model()
    p, q = m.parameter("p"), m.parameter("q")
    x = m.variable("x", ub=p, step=1)
    m.minimize(-x)
    point = m.compile(p=3).solve(q=4)
    values = point[x, p, q, x + q, abs(p - x)]
    assert values == (3, 3.0, 4.0, 7.0, 0.0)
    assert tuple(map(type, values)) == (int, float, float, float, float)
