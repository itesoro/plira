"""Lexicographic objectives and independent oracles."""

from itertools import product
from random import Random

import pytest

from plira import INVALID, Model, SolveError, UnsupportedModel, relu


@pytest.mark.parametrize("step", [None, 0.001, 1])
def test_no_tradeoff_between_levels(step):
    m = Model()
    x = m.variable("x", ub=8, step=step)
    y = m.variable("y", ub=8, step=step)
    m.constraint(x + y <= 8)
    m.minimize(1e-25 * relu(3 - x), 1e25 * abs(y - 7), -x)
    s = m.compile()
    assert s.solve()[x, y] == (3, 5)


def test_only_last_tie_breaker_prefers_zero():
    m = Model()
    x = m.variable("x", lb=-5, ub=4)
    y = m.variable("y", lb=-2, ub=3)
    m.minimize(0, 0, abs(x - y), relu(1 - x), -x, -y, 0)
    assert m.compile().solve()[x, y] == (3, 3)


def costs(point, parameter, descriptions):
    a, b, c = point
    values = (a, b, c, a - b + c)

    def term(idx, weight, sign, kink, kind):
        v = sign * values[idx] + parameter - kink
        return weight * (abs(v) if kind == 0 else max(0, v) if kind == 1 else v)

    return tuple(sum(term(*t) for t in items) for items in descriptions)


@pytest.mark.parametrize("depth", [2, 3, 4, 5, 7, 8, 9, 17, 33])
def test_sparse_objectives_against_brute_force(depth):
    rng = Random(52347 + depth)
    grid = list(product(range(-2, 3), repeat=3))
    for _ in range(18):
        m = Model()
        p = m.parameter("p")
        x, y, z = [m.variable(k, lb=-2, ub=2, integer=True) for k in "xyz"]
        terms = [x, y, z, x - y + z]
        objectives = []
        descriptions = []
        for _ in range(depth):
            desc = []
            obj = 0
            for _ in range(rng.randrange(4)):
                idx = rng.randrange(4)
                weight = rng.randrange(1, 4)
                sign = rng.choice((-1, 1))
                kink = rng.randrange(-8, 9) * 0.25
                kind = rng.randrange(3)
                arg = sign * terms[idx] + p - kink
                obj += weight * (abs(arg) if kind == 0 else relu(arg) if kind == 1 else arg)
                desc.append((idx, weight, sign, kink, kind))
            descriptions.append(desc)
            objectives.append(obj)
        m.minimize(*objectives)
        solver = m.compile()
        for pv in (-0.5, 0.25, 1):
            point = solver.solve(p=pv)[x, y, z]
            assert point in grid
            assert costs(point, pv, descriptions) == min(
                costs(q, pv, descriptions) for q in grid
            ), (depth, pv, point)


def test_coincident_continuous_breakpoints_and_plateau():
    m = Model()
    t = m.parameter("t")
    x = m.variable("x", lb=-5, ub=5)
    y = m.variable("y", lb=-5, ub=5)
    m.minimize(abs(x + y - t), relu(-x) + relu(x - 1), abs(x - 1.25) + relu(x - 1.25), -y)
    s = m.compile()
    for v in [-7.125, -5.5, -4.75, -1.25, 0.0, 0.25, 1.25, 5.75, 9.5]:
        # At fixed x+y the second goal chooses x in [0,1] if possible.
        # The third then takes x nearest 1.25 on that optimal interval.
        expected = min(5, v + 5, max(v - 5, 1))
        assert s.solve(t=v)[x, y] == (expected, v - expected)


def test_different_structures_in_different_priorities_still_rejected():
    m = Model()
    x, y, z = [m.variable(k, ub=4) for k in "xyz"]
    m.minimize(abs(x - y), abs(y - z))
    with pytest.raises(UnsupportedModel):
        m.compile()


def test_runtime_weights_change_which_goal_decides_the_solution():
    m = Model()
    p = m.parameter("p")
    x = m.variable("x", ub=1, step=0.25)
    m.minimize(p * abs(x - 0.25), -x)
    solver = m.compile()
    for v in (1, 0, 1e-30, 0):
        assert solver.solve(p=v)[x] == (0.25 if v else 1.0)
    with pytest.raises(SolveError) as err:
        solver.solve(p=-1)
    assert err.value.status == INVALID


def test_one_priority_per_variable_fills_the_earliest_variables_first():
    m = Model()
    n = 2048
    xs = [m.variable(f"x{i}", ub=4, integer=True) for i in range(n)]
    m.constraint(sum(xs) == 2 * n)
    m.minimize(*(-x for x in xs))
    assert m.compile().solve()[tuple(xs)] == (4,) * (n // 2) + (0,) * (n // 2)


def test_many_empty_levels():
    m = Model()
    x = m.variable("x", ub=4)
    m.minimize(*([0] * 511), -x)
    s = m.compile()
    assert s.solve()[x] == 4.0


def test_changing_priorities_and_targets_with_one_solver():
    m = Model()
    weight = m.parameter("weight")
    target = m.parameter("target")
    x = m.variable("x", ub=5)
    m.minimize(weight * abs(x - target), -x)
    solver = m.compile()
    for a, b in ((1, 1), (0, 2), (-1, 3), (1, 6), (0, 0), (1, 0.25)):
        if a < 0:
            with pytest.raises(SolveError) as err:
                solver.solve(weight=a, target=b)
            assert err.value.status == INVALID
        else:
            assert solver.solve(weight=a, target=b)[x] == (min(b, 5) if a else 5)


@pytest.mark.parametrize("step", [None, 0.001, 1])
def test_zero_priorities_preserve_the_optimum(step):
    def make(before, after):
        m = Model()
        p = m.parameter("p")
        a, b, c, d = [m.variable(k, lb=-3, ub=3, step=step) for k in "abcd"]
        m.constraint(a + b >= -2, a + b <= 1)
        cost = abs(a + b - c - p) + relu(a - p) + relu(p - b) + abs(d - p)
        m.minimize(*([0] * before + [cost] + [0] * after))
        return m.compile(), (a, b, c, d)

    scalar, variables = make(0, 0)
    variants = [make(0, 1), make(1, 0), make(2, 2), make(3, 5)]
    for v in [-7, -2.175, -0.5, 0, 0.125, 1.7505, 7]:

        def score(point, v=v):
            a, b, c, d = point
            assert -3 <= min(point) <= max(point) <= 3
            assert -2 - 1e-14 <= a + b <= 1 + 1e-14
            return abs(a + b - c - v) + max(0, a - v) + max(0, v - b) + abs(d - v)

        expected = score(scalar.solve(p=v)[variables])
        for solver, keys in variants:
            assert score(solver.solve(p=v)[keys]) == pytest.approx(expected, rel=0, abs=1e-12)
