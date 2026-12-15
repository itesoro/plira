"""Exercise the examples and calling conventions published in the API reference."""

import doctest
import re
from pathlib import Path

import pytest

import plira as pla

API = Path(__file__).resolve().parents[1] / "docs" / "api-reference.md"
CONTRACT = API.read_text(encoding="utf-8")


def test_keyword_calls_and_defaults():
    m = pla.Model()
    cap = m.parameter(name="cap")
    x = m.variable(name="x", ub=cap)
    y = m.variable(name="y", ub=cap)
    limit = x - y <= 0.25
    assert isinstance(cap, pla.Expression)
    assert isinstance(x, pla.Expression)
    assert isinstance(limit, pla.Constraint)
    assert m.constraint(limit) is None
    assert m.minimize(objective=(pla.relu(x=cap-x) + pla.relu(x=cap-y))) is None
    solver = m.compile()
    assert isinstance(solver, pla.Solver)
    # Both variables may exceed 0.25 because only the full allocation is constrained.
    assert solver.solve(cap=1.5)[x, y] == (1.5, 1.5)


def test_required_arguments_and_keyword_only_options():
    m = pla.Model()
    with pytest.raises(TypeError):
        m.variable("x")
    with pytest.raises(TypeError):
        m.variable("x", 0, 1)
    x = m.variable("x", ub=1)
    with pytest.raises(TypeError):
        m.minimize()
    with pytest.raises(TypeError):
        m.compile(1)
    m.minimize(x)
    solver = m.compile()
    with pytest.raises(TypeError):
        solver.solve(1)
    assert solver.solve()[x] == 0


@pytest.mark.parametrize("block", re.findall(r"^```pycon\n(.*?)^```$", CONTRACT, re.M | re.S))
def test_contract_example(block):
    example = doctest.DocTestParser().get_doctest(block, {}, "PLiRA", str(API), 0)
    assert doctest.DocTestRunner().run(example).failed == 0


def test_failure_types_and_status_codes():
    assert issubclass(pla.UnsupportedModel, ValueError)
    assert issubclass(pla.SolveError, ArithmeticError)
    statuses = (pla.INVALID, pla.INFEASIBLE, pla.NUMERICAL, pla.UNSUPPORTED)
    assert all(isinstance(code, int) for code in statuses)
    assert len(set(statuses)) == len(statuses)
