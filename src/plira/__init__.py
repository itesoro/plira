"""
Minimize linear and convex piecewise-linear costs on bounded variables.

Each variable can have its own cost. You can also bound or penalize
one shared sum, such as `x + y - z`. See `Model.compile` for the
conditions on coefficients, steps and subtotals.

Declare a model once. Call `compile` to fix any subset of its parameters.
For each new input, call `solve` on the resulting `Solver`. A successful
call returns a feasible point that minimizes the objectives in the order
given. A failed call reports a reason and returns no candidate solution.

Use `import plira as pla` to access the public API.

- `pla.Model` creates `pla.Expression` and `pla.Constraint` objects.
- Use `abs(x)` for absolute value and `pla.relu(x)` for `max(0, x)`.
- `Model.compile` returns a `pla.Solver` or raises
  `pla.UnsupportedModel` if the problem has the wrong structure.
- `Solver.solve` returns a `pla.Solution`. Catch `pla.SolveError`
  and inspect its `status` when a solve fails.

Examples
--------
Allocate a budget of five units. First satisfy as much demand for
`x` as possible, then put the remaining budget into `y`. The two
calls below reuse the same budget with different demand.

>>> import plira as pla
>>> m = pla.Model()
>>> budget = m.parameter("budget")
>>> demand = m.parameter("demand")
>>> x = m.variable("x", ub=8, integer=True)
>>> y = m.variable("y", ub=10, integer=True)
>>> m.constraint(x + y <= budget)
>>> m.minimize(pla.relu(demand - x), -y)
>>> solver = m.compile(budget=5)
>>> solver.parameters
('demand',)
>>> solver.solve(demand=3)[x, y]
(3, 2)
>>> solver.solve(demand=7)[x, y]
(5, 0)
"""

from ._detail.types import (
    INFEASIBLE as INFEASIBLE,
    INVALID as INVALID,
    NUMERICAL as NUMERICAL,
    UNSUPPORTED as UNSUPPORTED,
    SolveError as SolveError,
    UnsupportedModel as UnsupportedModel,
)
from .model import (
    Constraint as Constraint,
    Expression as Expression,
    Model as Model,
    relu as relu,
)
from .solver import Solution as Solution, Solver as Solver
