# PLiRA usage guide

Each example runs independently after [installing PLiRA](../README.md#install).
Two complete scripts show how to [split stock using demand forecasts](../examples/inventory.py) and [schedule lab time in 15-minute increments](../examples/lab_time.py).

## Priorities and costs

A warehouse supplies two stores. Store B has five prepaid orders.
Fill as many of those orders as possible before considering profit on the remaining stock.
A sale earns $6 at A and $4 at B. Each store can take at most nine units.

```python
import plira as pla

m = pla.Model()
stock = m.parameter("stock")
a = m.variable("a", ub=9, integer=True)
b = m.variable("b", ub=9, integer=True)
m.constraint(a + b <= stock)
unfilled = pla.relu(5 - b)
profit = 6 * a + 4 * b
m.minimize(unfilled, -profit)

solver = m.compile()
print(solver.solve(stock=8)[a, b])  # (3, 5)
print(solver.solve(stock=3)[a, b])  # (0, 3)
```

With eight units, five go to B and the other three go to A for the higher profit.
With only three units, all three go to B.
Each objective breaks ties among the best solutions to the preceding objectives.
No increase in profit can justify leaving another prepaid order unfilled.

## Uncertain quantities

A room has ten seats.
Six guests would like to enter and four people plan to leave.
With eight seats occupied, all six guests fit once the four people have left.
If departures are delayed, how many guests can enter immediately?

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
The third group works independently.
First, aim for four hours between the two groups that share an instructor.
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

On Monday, A and B share four hours. On Tuesday, B and C share four hours.
Both schedules use seven workstation hours in total.

Fixing a switch at zero removes its term before the structure check.
Each solver keeps its own fixed inputs.
Only pass names listed in `solver.parameters` to `solve`.
