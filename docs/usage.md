# Using PLiRA

Each example runs independently after installing PLiRA.

## Priorities and costs

Eight jobs are waiting for three servers.
A job uses one slot.
The servers have four, six and six free slots and use one, two and three energy units per job respectively.
Each job beyond the first three on a server costs four extra energy units for cooling.

Run as many jobs as possible, then minimize the energy needed for those jobs.

```python
import plira as pla

m = pla.Model()
queued = m.parameter("queued")
a = m.variable("a", ub=m.parameter("slots_a"), integer=True)
b = m.variable("b", ub=6, integer=True)
c = m.variable("c", ub=6, integer=True)
total = a + b + c
cooling = 4 * sum(pla.relu(count - 3) for count in (a, b, c))
energy = a + 2 * b + 3 * c + cooling
m.constraint(total <= queued)
m.minimize(-total, energy)

solver = m.compile()
normal = solver.solve(queued=8, slots_a=4)
print(normal[a, b, c, energy])  # (3, 3, 2, 15.0)

offline = solver.solve(queued=8, slots_a=0)
print(offline[a, b, c, energy])  # (0, 5, 3, 27.0)
```

The fourth job on A would cost five units.
The first three on C cost only three each.
With A offline, the first six jobs use three slots each on B and C.
Each additional job costs six on B and seven on C, so both go to B.

The [complete example](../examples/servers.py) accepts any number of servers.

## Uncertain quantities

A room has ten seats.
Six guests would like to enter and four people plan to leave.
Some arrivals or departures may be delayed.
With eight seats occupied, admitting all six guests would be safe only if all four departures happen first.

```python
import plira as pla

m = pla.Model()
occupied = m.parameter("occupied")
admit = m.variable("admit", ub=6, integer=True)
leave = m.variable("leave", ub=4, integer=True)
seats = occupied + admit - leave
m.minimize(-admit, -leave)
m.constraint(seats <= 10)
planned = m.compile()
m.constraint(seats <= 10, robust=True)
safe = m.compile()

print(planned.solve(occupied=8)[admit, leave])  # (6, 4)
print(safe.solve(occupied=8)[admit, leave])     # (2, 4)
```

With `robust=True`, the limit must hold even when everyone admitted arrives before anyone leaves.
Only two seats are guaranteed to be free.
The first solver retains the original constraints.

## Compile variants

A lab has three independent workstations, one per group.
Each group can use its workstation for up to three hours.
Depending on the day, either groups A and B or groups B and C share an instructor.
Aim for four hours of instruction in total.
Then maximize total workstation use, breaking ties in favor of A, then B.

```python
import plira as pla

m = pla.Model()
ab = m.parameter("ab")
bc = m.parameter("bc")
hours = m.parameter("hours")
a, b, c = [m.variable(name, ub=3, integer=True) for name in "abc"]
m.minimize(ab * abs(a + b - hours) + bc * abs(b + c - hours), -(a + b + c), -a, -b)

monday = m.compile(ab=1, bc=0)
tuesday = m.compile(ab=0, bc=1)
print(monday.solve(hours=4)[a, b, c])   # (3, 1, 3)
print(tuesday.solve(hours=4)[a, b, c])  # (3, 3, 1)
```

Fixing a switch at zero removes its term before the structure check.
Each solver keeps its own fixed inputs.
Only pass names listed in `solver.parameters` to `solve`.
