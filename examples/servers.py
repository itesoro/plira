"""Assign independent jobs to servers for one scheduling interval.

Each job takes one slot. A server can run at most its current capacity.
First run as many queued jobs as possible. Among those schedules, minimize
energy use. Server i needs i + 1 energy units per job, plus four extra
units for each job beyond its first three.
"""

import plira as pla


def build(n):
    """Return one model and the job counts in server order."""
    m = pla.Model()
    queued = m.parameter("queued")
    jobs = tuple(
        m.variable(f"jobs_{i}", ub=m.parameter(f"slots_{i}"), integer=True) for i in range(n)
    )
    total = sum(jobs)
    energy = sum((i + 1) * count + 4 * pla.relu(count - 3) for i, count in enumerate(jobs))
    m.constraint(total <= queued)
    m.minimize(-total, energy)
    return m, jobs


if __name__ == "__main__":
    model, jobs = build(3)
    solver = model.compile()
    # The first three jobs on each server cost 1, 2 and 3 units respectively.
    # A fourth job on the cheapest would cost 5. Use the other servers first.
    normal = solver.solve(queued=8, slots_0=4, slots_1=6, slots_2=6)
    print("All servers available:", normal[jobs])  # (3, 3, 2)

    # With the first server offline, the last two jobs cost less on server 1.
    reduced = solver.solve(queued=8, slots_0=0, slots_1=6, slots_2=6)
    print("Server 0 offline:", reduced[jobs])  # (0, 5, 3)
