"""Cross-check continuous solutions with independent candidates and direct linprog calls."""

import itertools
from random import Random

import pytest

from plira import Model, relu


def test_univariate_exact_kinks_clipped_to_interval():
    rng = Random(513)
    for _ in range(160):
        m = Model()
        x = m.variable("x", lb=-3.75, ub=2.875)
        locations = [rng.uniform(-5.0, 5.0) for _ in range(13)]
        coeffs = [rng.uniform(-4, 4) for _ in locations]
        slope = rng.uniform(-6.0, 6.0)
        items = list(zip(coeffs, locations, strict=True))
        m.minimize(slope * x + sum(relu(a * (x - b)) for a, b in items))
        got = m.compile().solve()[x]

        def f(v, slope=slope, items=items):
            return slope * v + sum(max(0, a * (v - b)) for a, b in items)

        best = min(f(k) for k in [-3.75, 2.875, *locations] if -3.75 <= k <= 2.875)
        assert f(got) == pytest.approx(best, abs=1e-10)


@pytest.mark.parametrize("sign", (-1, 1))
def test_three_dimensional_vertices_without_external_optimizers(sign):
    # Break planes for this problem are coordinate values and parallel planes of one sum.
    rng = Random(1298)
    m = Model()
    x, y, z = [m.variable(k, lb=-3, ub=4) for k in "xyz"]
    a, b, c, t, lo, hi = [m.parameter(k) for k in ("a", "b", "c", "t", "lo", "hi")]
    total = sign * (x - y + z)
    m.constraint(total >= lo, total <= hi)
    m.minimize(
        abs(x - a)
        + 2 * relu(b - y)
        + 3 * relu(z - c)
        + 0.5 * abs(t - total)
        + abs(total - 1)
        + 0.3 * x
        + 0.2 * y
        - 0.9 * z
    )
    solver = m.compile()
    for _ in range(150):
        av, bv, cv, tv = [rng.uniform(-3.0, 4.0) for i in range(4)]
        low, high = sorted(rng.uniform(-5.0, 5.0) for i in range(2))
        points = [[-3.0, 4.0, v] for v in (av, bv, cv)]
        candidates = list(itertools.product(*points))
        for i in range(3):
            for point in itertools.product(*points):
                for val in (low, high, tv, 1):
                    q = list(point)
                    q[i] += (sign * val - (q[0] - q[1] + q[2])) * (1 if i != 1 else -1)
                    candidates.append(tuple(q))

        def f(p, av=av, bv=bv, cv=cv, tv=tv, low=low, high=high):
            xx, yy, zz = p
            s = sign * (xx - yy + zz)
            if not low - 1e-11 <= s <= high + 1e-11 or min(p) < -3 - 1e-11 or max(p) > 4 + 1e-11:
                return float("inf")
            return (
                abs(xx - av)
                + 2 * max(0, bv - yy)
                + 3 * max(0, zz - cv)
                + 0.5 * abs(tv - s)
                + abs(s - 1)
                + 0.3 * xx
                + 0.2 * yy
                - 0.9 * zz
            )

        params = dict(a=av, b=bv, c=cv, t=tv, lo=low, hi=high)
        got = solver.solve(**params)[x, y, z]
        assert f(got) == pytest.approx(min(map(f, candidates)), abs=1e-9), (params, got)


def test_reference_lp_formulated_independently():
    optimize = pytest.importorskip("scipy.optimize")
    import numpy as np

    rng = np.random.default_rng(8091)
    for n in (2, 4, 9, 23):
        m = Model()
        x = [m.variable(f"x{i}", lb=-5, ub=5) for i in range(n)]
        targets = [m.parameter(f"t{i}") for i in range(n)]
        signs = rng.choice([-1, 1], size=n)
        costs = rng.uniform(-1, 1, size=n)
        weights = rng.uniform(0.25, 2, size=n)
        z = sum(int(s) * var for s, var in zip(signs, x, strict=True))
        m.constraint(z >= -2.125, z <= 4)
        m.minimize(
            sum(
                float(c) * v + float(w) * abs(v - t)
                for v, c, w, t in zip(x, costs, weights, targets, strict=True)
            )
            + 1.25 * abs(z - 1.5)
        )
        s = m.compile()
        a = np.zeros((2 * n + 4, 2 * n + 1))
        a[:n, :n] = np.eye(n)
        a[n : 2 * n, :n] = -np.eye(n)
        a[:n, n : 2 * n] = a[n : 2 * n, n : 2 * n] = -np.eye(n)
        a[-4, :n] = a[-2, :n] = signs
        a[-3, :n] = a[-1, :n] = -signs
        a[-2:, -1] = -1
        for _ in range(30):
            t = rng.uniform(-6.0, 6.0, n)
            b = np.r_[t, -t, 4, 2.125, 1.5, -1.5]
            ref = optimize.linprog(
                np.r_[costs, weights, 1.25],
                A_ub=a,
                b_ub=b,
                bounds=[(-5, 5)] * n + [(0, None)] * (n + 1),
                method="highs",
            )
            if not ref.success:
                pytest.skip(f"Reference optimizer unavailable: {ref.message}")
            result = np.array(s.solve(**dict(zip(s.parameters, t, strict=True)))[tuple(x)])
            objective = (
                costs @ result + weights @ abs(result - t) + 1.25 * abs(signs @ result - 1.5)
            )
            assert -2.125 - 1e-10 <= signs @ result <= 4.0 + 1e-10
            assert objective == pytest.approx(ref.fun, abs=2.0e-8)


def test_unrelated_continuous_coordinate_next_to_integer_sum():
    m = Model()
    x = m.variable("x", ub=2)
    y = m.variable("y", ub=7, step=0.5)
    z = m.variable("z", ub=4, step=0.5)
    m.constraint(y + z <= 6.2)
    m.minimize(abs(x - 1.125) - 2 * z - y)
    solver = m.compile()
    assert solver.solve()[x, y, z] == (1.125, 2.0, 4.0)
