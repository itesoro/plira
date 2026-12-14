"""Check capacity limits, priorities and changing inputs against independent solutions."""

from itertools import product
from random import Random

import pytest

import plira as pla


def schedule(n, step):
    m = pla.Model()
    queued = m.parameter("queued")
    free = m.parameter("free")
    enabled = [m.parameter(f"enabled_{i}") for i in range(n)]
    slots = [m.parameter(f"slots_{i}") for i in range(n)]
    jobs = tuple(m.variable(f"x{i}", ub=enabled[i] * slots[i], step=step) for i in range(n))
    # Two racks have separate power limits. Only work above the free quota needs cooling.
    m.constraint(sum(jobs) <= queued)
    m.constraint(sum(jobs[::2]) <= m.parameter("even"), sum(jobs[1::2]) <= m.parameter("odd"))
    cooling = sum(pla.relu(x - free) for x in jobs)
    m.minimize(-sum(jobs), cooling)
    return m, jobs


def test_disjoint_capacity_limits_and_costs_by_exhaustive_search():
    rng = Random(765412)
    m, jobs = schedule(4, step=0.25)
    for inactive in range(4):
        flags = {f"enabled_{i}": i != inactive for i in range(4)}
        solver = m.compile(**flags)
        for _ in range(120):
            limits = [rng.randrange(6) for _ in jobs]
            even, odd, queued, free = (rng.randrange(n) for n in (10, 10, 15, 5))
            params = {f"slots_{i}": limit / 4 for i, limit in enumerate(limits)}
            counts = solver.solve(
                **params, even=even / 4, odd=odd / 4, queued=queued / 4, free=free / 4
            )[jobs]
            feasible = {
                tuple(k / 4 for k in row): (-sum(row), sum(max(0, k - free) for k in row))
                for row in product(*(range(v + 1) for v in limits))
                if row[inactive] == 0
                and row[0] + row[2] <= even
                and row[1] + row[3] <= odd
                and sum(row) <= queued
            }
            assert counts in feasible
            assert feasible[counts] == min(feasible.values())


@pytest.mark.parametrize("n", [2, 3, 4, 8])
@pytest.mark.parametrize("step", [None, 0.125])
def test_fixed_and_per_call_switches_allow_any_optimal_split(n, step):
    rng = Random(3442 + n)
    m, jobs = schedule(n, step)
    generic = m.compile()
    for inactive in range(n):
        flags = {f"enabled_{i}": i != inactive for i in range(n)}
        fixed = m.compile(**flags)
        for _ in range(24):
            limits = [rng.randrange(80) / 8 for _ in jobs]
            limits_by_name = {f"slots_{i}": v for i, v in enumerate(limits)}
            limits[inactive] = 0
            free, queued, even, odd = (rng.randrange(k) / 8 for k in (32, 180, 90, 90))
            data = dict(**limits_by_name, queued=queued, free=free, even=even, odd=odd)
            # Each rack can first use every free slot up to its own limit.
            capacity = min(even, sum(limits[::2])) + min(odd, sum(limits[1::2]))
            cheap = [min(v, free) for v in limits]
            free_capacity = min(even, sum(cheap[::2])) + min(odd, sum(cheap[1::2]))
            total = min(queued, capacity)
            for point in (generic.solve(**flags, **data), fixed.solve(**data)):
                values = point[jobs]
                assert all(0 <= v <= cap for v, cap in zip(values, limits, strict=True))
                if step:
                    assert all(v % step == 0 for v in values)
                assert sum(values[::2]) <= even and sum(values[1::2]) <= odd
                assert sum(values) == pytest.approx(total, rel=0, abs=1e-13)
                assert sum(max(0, v - free) for v in values) == pytest.approx(
                    max(0, total - free_capacity), rel=0, abs=1e-13
                )


@pytest.mark.parametrize("step", [None, 0.5])
def test_changing_capacity_preserves_earlier_schedules(step):
    model, jobs = schedule(3, step)
    solver = model.compile(enabled_0=True, enabled_1=True, enabled_2=False, free=2)
    limits = dict(queued=8, slots_0=6, slots_1=4, slots_2=3, even=4, odd=5)
    first = solver.solve(**limits)
    assert solver.solve(**(limits | {"even": 0}))[jobs] == (0, 4, 0)
    assert solver.solve(**(limits | {"slots_1": 0}))[jobs] == (4, 0, 0)
    assert first[jobs] == (4, 4, 0)


def test_discrete_capacities_round_inward_before_allocation():
    m, jobs = schedule(3, step=0.25)
    solver = m.compile(enabled_0=True, enabled_1=False, enabled_2=True)
    inputs = dict(queued=8, slots_0=1.1, slots_1=5, slots_2=0.7, free=2, even=2, odd=4)
    assert solver.solve(**inputs)[jobs] == (1, 0, 0.5)
    assert solver.solve(**(inputs | {"queued": 0}))[jobs] == (0, 0, 0)
