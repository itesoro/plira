"""Divide a block of lab time between two classes in 15-minute increments.

The first class has a request in hours. Give it as much of the request
as possible, then give any remaining time to the second class.
"""

import plira as pla


def build():
    m = pla.Model()
    hours = m.parameter("hours")
    request = m.parameter("request")
    first = m.variable("first", ub=request, step=0.25)
    second = m.variable("second", ub=hours, step=0.25)
    m.constraint(first + second <= hours)
    m.minimize(-first, -second)
    return m.compile(), first, second


if __name__ == "__main__":
    solver, first, second = build()
    days = [(4, 1.5), (3, 4), (2, 1.1)]
    results = [solver.solve(hours=hours, request=request) for hours, request in days]
    for day, solution in enumerate(results, start=1):
        print(f"Day {day}, hours per class", solution[first, second])
    # The three allocations are (1.5, 2.5), (3.0, 0.0) and (1.0, 1.0).
