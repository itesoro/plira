# API reference

This document defines the public contract of PLiRA at this revision.
If you installed from `latest`, use the [stable API reference](https://github.com/itesoro/plira/blob/latest/docs/api-reference.md).
Use `import plira as pla` in Python.
See the [Usage guide](usage-guide.md) for worked examples and the [Algorithm](algorithm.md) for the reasoning behind the [model restrictions](#supported-models).

PLiRA minimizes linear and convex piecewise-linear costs on bounded variables.
Variables may be continuous, integer or restricted to a fixed step such as 0.25.
They can share one sum, such as `x + y - z`, with bounds on disjoint subtotals.

A model describes a family of problems.
Decisions are variables chosen by the solver.
Inputs are parameters supplied by the caller.
Compile a model once per choice of fixed inputs, then solve it repeatedly with the other inputs.

For example, split a budget between two requests.
First allocate up to three units to `x`, then give every remaining unit to `y`.
A budget of two goes entirely to `x`.
A previous solution with a budget of five still holds the split `(3, 2)`.

```pycon
>>> import plira as pla
>>> m = pla.Model()
>>> limit = m.parameter("limit")
>>> x = m.variable("x", ub=limit, integer=True)
>>> y = m.variable("y", ub=limit, integer=True)
>>> m.constraint(x + y <= limit)
>>> m.minimize(pla.relu(3 - x), -y)
>>> solver = m.compile()
>>> first = solver.solve(limit=5)
>>> solver.solve(limit=2)[x, y]
(2, 0)
>>> first[x, y, x - y, limit]
(3, 2, 1.0, 5.0)
```

The signatures below specify parameter names, order, calling conventions and defaults.
An invalid call signature raises `TypeError`.
If a public operation raises an exception, it leaves the observable state of every PLiRA object unchanged.
All names prefixed with `pla.` here are exported at package level.
Public calls support static type checking with the input and result types described below.
The internal representation of expressions, the organization of modules and exception messages are unspecified.

## Model

### `pla.Model()`

Create an empty model.
Declare at least one variable and call `minimize` once before compiling.
Declarations and constraints can be added in any order, including after a compilation.
A declaration returns a `pla.Expression` that belongs to this model.
Obtain expressions and constraints through the operations below. Their constructors are outside the public interface.

Variable and parameter names share a namespace.
Any nonempty `str` is valid, including `"self"`, spaces and punctuation.
A duplicate, empty or non-string name raises `ValueError`.
Use `**values` to pass a dictionary of names and values.

A number is a real scalar, including Python and NumPy integers and floating-point scalars.
Use finite values representable as float64.
As model constants, booleans and non-real values raise `TypeError`.
Nonfinite constants and integer constants that lose precision in float64 raise `ValueError`.

### `pla.Model.parameter(name)`

Declare a scalar input.
Supply it by name at compilation or on every solve.
Python `False` and `True` as parameter values mean 0 and 1.
An integer parameter outside `[-2**53, 2**53]` raises `ValueError` at either stage.

### `pla.Model.variable(name, *, lb=0, ub, step=None, integer=False)`

Declare a decision variable in model units.
The inclusive bounds `lb` and `ub` are numbers or scalar expressions and must evaluate to finite values.
The lower bound defaults to zero.
The upper bound is required.

| Declaration | Allowed values within the bounds |
| --- | --- |
| Default | Any real value |
| `step=h` | `h * k` for an integer `k` and a positive constant `h` |
| `integer=True` | Integers, equivalent to `step=1` |

The grid is anchored at zero even when `lb` is nonzero.
For example, `lb=0.15, ub=0.39, step=0.1` allows only 0.2 and 0.3.
An interval with no allowed point makes a solve infeasible.

A decision-dependent bound, symbolic step or non-boolean `integer` raises `TypeError`.
A nonpositive step or specifying both a step and `integer=True` raises `ValueError`.

## Expressions and constraints

### `pla.Expression`

Build expressions with addition, subtraction, negation, multiplication, division, `abs` and `pla.relu`.
Either operand of a binary operation can be numeric.
Operations involving an expression return an expression in the same model.
Mixing models raises `ValueError`.

A scalar expression depends only on constants and parameters.
For given inputs, an affine expression is a constant plus a weighted sum of variables.
Products require at least one scalar factor.
A divisor must be scalar and nonzero.
Two decision-dependent factors or a decision-dependent divisor raise `TypeError` when building the expression.
A divisor already known to be zero raises `ZeroDivisionError`.

### `pla.relu(x)`

Return `max(0, x)`.
For a number, apply the rules for model constants and return a `float`.
For a `pla.Expression`, return a `pla.Expression`.

### `pla.Constraint`

Comparing an expression with a number or another expression using `<=`, `>=` or `==` creates a symbolic constraint.
The comparison takes effect only when added to a model.
A truth test on an expression or a comparison raises `TypeError`.
Python evaluates chained comparisons such as `lo <= x <= hi` with a truth test.

### `pla.Model.constraint(*constraints, lb=None, ub=None, robust=False)`

Add constraints and return `None`. All constraints from all calls must hold.

| Call | Effect |
| --- | --- |
| `m.constraint(x >= y, x <= y + 2)` | Require both comparisons. The endpoints may depend on a decision variable. |
| `m.constraint(x - y, ub=5)` | Require only `x - y <= 5`. Negative differences are allowed. |
| `m.constraint(x - y, lb=-2, ub=5)` | Require `x - y >= -2` and `x - y <= 5`. |
| `m.constraint(x - target, y - target, lb=-5, ub=5)` | Require `abs(x - target) <= 5` and `abs(y - target) <= 5`. |

With both bounds omitted or `None`, pass comparisons from this model.
With at least one bound, pass `pla.Expression` objects from this model.
Mixing comparisons and expressions in one call raises `TypeError`.
Each supplied bound applies independently to every expression and includes the endpoint.
An omitted bound or `None` imposes no limit on that side.
The keywords `lb` and `ub` accept numbers or expressions that depend only on parameters.
For bounds that depend on decision variables, pass separate comparisons.
Compilation checks that each resulting comparison is affine in the variables.
To limit `abs(expr)`, write `m.constraint(expr, lb=-limit, ub=limit)`. Applying `abs` to a decision variable inside a constraint makes it non-affine.

A call without positional arguments raises `ValueError`.
Mixing models in the expression form raises `ValueError`.
A comparison from another model, a positional argument of the wrong kind, a decision-dependent bound or a non-boolean `robust` raises `TypeError`.

By default, comparisons apply to the proposed values.
For `robust=True` each comparison in this call must also hold when each participating variable `x[i]` becomes `a[i] * x[i]` for every independent choice of real fractions `0 <= a[i] <= 1`.
Repeated occurrences of a variable share one fraction, including on a grid.
The declared lower bound of each participating variable must be a nonnegative constant by compile time.
Variable bounds and objectives apply to the proposed values.
All fractions may be zero, so a robust constraint that fails at zero makes the problem infeasible.

For example, `x = y = 5` puts `x - y` in the interval `[-1, 2]`.
With independent scaling, setting `y` to zero limits `x` to two, and setting `x` to zero limits `y` to one.

```pycon
>>> import plira as pla
>>> m = pla.Model()
>>> x, y = [m.variable(name, ub=5, integer=True) for name in "xy"]
>>> m.minimize(-x - y)
>>> m.constraint(x - y, lb=-1, ub=2)
>>> full = m.compile()
>>> m.constraint(x - y, lb=-1, ub=2, robust=True)
>>> full.solve()[x, y], m.compile().solve()[x, y]
((5, 5), (2, 1))
```

### `pla.Model.minimize(objective, *priorities)`

Set all objectives in one call and return `None`.
Each objective is a number or an expression of the form

```text
affine part + sum(weight[j] * penalty[j](affine argument[j]))
```

Each penalty is `abs` or `pla.relu`.
Weights may depend on parameters and must be nonnegative.
The affine part may have arbitrary signs.
A second call or an expression from another model raises `ValueError`.

Minimize the objectives in order from left to right.
Each later objective breaks ties only among points attaining every earlier minimum.
Even a very small improvement in an earlier objective takes precedence over any later objective.
Use one weighted sum to allow tradeoffs within a priority.

## Compilation

### `pla.Model.compile(**fixed)`

Return an independent `pla.Solver` for all declarations, constraints and objectives at this call.
Bind any subset of the declared parameters by name for the lifetime of the solver.
Later edits and successful or failed compilations leave existing solvers and solutions unchanged.

Check the remaining structure at compile time for all values of the unfixed inputs.
Reject unsupported structures here, with no fallback to another optimizer.
Feasibility is decided at each solve, even if all inputs are fixed.

### Supported models

For fixed inputs, reduce each inequality to `sum(c[i] * x[i]) <= cap`, splitting an equality into both directions.
Treat the argument of each decision-dependent penalty as a separate affine expression.
The following rules apply across all priorities together.

1. Substitute fixed inputs and evaluate constant subexpressions.
   Remove terms multiplied by a known zero and variables whose declared bounds are both fixed at zero.
   Combine repeated coefficients of each variable within a comparison or penalty argument.
2. In a robust inequality replace each combined coefficient by `max(0, c[i])`.
   Check the resulting inequality at the proposed values.
3. For each stepped variable substitute `x[i] = step[i] * k[i]` and use the integer `k[i]` as its coordinate.
   Continuous variables keep their model units.
4. Linear objective terms, single-coordinate penalties and single-coordinate bounds require no shared sum.
   Independent variables may use different grids or be continuous.
5. Every remaining multivariable penalty must use one common sum `z = sum(s[i] * q[i])`, up to a scalar factor and an offset.
   Here `q[i]` are the participating coordinates, each sign `s[i]` is `+1` or `-1`, and all participants are continuous or all are discrete.
6. Multivariable constraints may bound `z` or a subtotal over a subset of its coordinates with the same relative signs.
   Distinct proper subsets must be disjoint.
   Several bounds on one subset are allowed.
   Whenever any row involves multiple coordinates, at least one penalty argument or constraint must contain the entire shared sum.

For instance, a penalty on `x + y - w` allows a hard bound on `x + y`.
A second penalty on `x + y` would introduce a different sum.
The expression `x + 2*y` has equal coefficients in grid coordinates when the steps are 0.02 and 0.01 respectively.

### Symbolic coefficients

The magnitude of the scaled coefficient must be common to every coordinate in one multivariable row.
Different rows may have different factors.
Each factor may depend on parameters and may change sign or become zero at solve time.
Equality at a particular set of runtime inputs is insufficient.

The guaranteed simplifications are constant evaluation, multiplication by zero or one, addition of zero, division by one, negation by a factor of −1, cancellation of opposite terms and double negation.
Identical scalar expressions and swapped operands of the same addition or multiplication match.
Compare the remaining coefficient expressions up to an overall sign after applying the grid scales.
No other algebraic rewriting is required.
For example, `2*a*(x+y)` has a common factor.
For an unfixed `a`, `(2*a)*x + (a+a)*y` may raise `pla.UnsupportedModel`.
Factoring the expression explicitly makes acceptance independent of optional simplifications.

Here the two penalties depend on different sums.
Fixing `switch=0` removes the second penalty.
The remaining objectives require `x + y = 4` and then minimize `x + z`, so all four units go to `y`.

```pycon
>>> import plira as pla
>>> m = pla.Model()
>>> switch = m.parameter("switch")
>>> x, y, z = [m.variable(name, ub=5, integer=True) for name in "xyz"]
>>> m.minimize(abs(x + y - 4) + switch*abs(y + z - 2), x + z)
>>> try:
...     m.compile()
... except pla.UnsupportedModel:
...     print("Two different sums")
Two different sums
>>> m.compile(switch=0).solve()[x, y, z]
(0, 4, 0)
```

### Required inputs and divisions

Only expressions used by the remaining bounds, comparisons and objectives require evaluation during a solve.
An expression built solely for later lookup cannot cause a solve to fail.
All unfixed input values still require validation, including unused ones.

A zero factor fixed at compilation eliminates its term before checking its required divisors.
A weight supplied at solve time cannot disable validation of a divisor in the compiled model.
For example, consider `gate*abs(x/p - 2) - x` with `0 <= x <= 5`.

| Call | Outcome |
| --- | --- |
| `m.compile(gate=0, p=0).solve()[x]` | `5.0` |
| `m.compile(gate=0).solve(p=0)[x]` | `5.0` |
| `m.compile(gate=1, p=0)` | `ZeroDivisionError` |
| `m.compile().solve(gate=0, p=0)` | `pla.SolveError` with status `pla.INVALID` |

### Compilation errors

| Exception | Condition |
| --- | --- |
| `pla.UnsupportedModel` | Unsupported structure or an unrepresentable fixed coefficient after grid scaling. |
| `ValueError` | Missing variable or objective, unknown parameter, invalid fixed value, negative fixed penalty weight or invalid robust lower bound. |
| `TypeError` | Non-real fixed input, non-affine comparison or non-affine argument of a decision-dependent penalty. |
| `ZeroDivisionError` | A required divisor is fixed at zero. |

## Solving

### `pla.Solver`

Obtain a solver from `Model.compile`.
Calling `pla.Solver()` directly raises `TypeError`.
The attributes `parameters` and `variables` are tuples of names in declaration order.
`parameters` includes every unfixed input, even if a fixed switch removed its last use.
`variables` includes every decision variable, including those fixed at zero.
Separate solvers can be used concurrently.
Use one solver per concurrent caller.

### `pla.Solver.solve(**parameters)`

Supply exactly the names in `solver.parameters` in any order.
A missing, unknown or previously fixed name or a non-real value raises `TypeError`.

Return a feasible `pla.Solution` minimizing the objectives in lexicographic order, subject to the [numerical limits](#numerical-limits).
Optimize discrete variables on their grids.
If the all-zero point is optimal, return it.
Otherwise any optimal point is valid, including different splits across calls or independently compiled variants.
For example, minimizing `pla.relu(3 - x)` on `[0, 5]` permits any `x` in `[3, 5]`.
Minimizing `pla.relu(3 - x), x` selects 3.

Each call uses only its own inputs and those fixed at compilation.
For the same complete inputs with defined arithmetic, moving parameters between compilation and solving preserves the feasible set and optimal objective values whenever both variants compile.
A failed solve returns no candidate and raises `pla.SolveError` for the conditions listed below.
The solver remains usable, and earlier solutions retain their values.

On a grid with step 0.1, the interval `[0.15, 0.19]` contains no grid points.
Increasing the upper bound to 0.39 makes 0.3 the largest feasible value.

```pycon
>>> import plira as pla
>>> m = pla.Model()
>>> cap = m.parameter("cap")
>>> x = m.variable("x", lb=0.15, ub=cap, step=0.1)
>>> m.minimize(-x)
>>> solver = m.compile()
>>> try:
...     solver.solve(cap=0.19)
... except pla.SolveError as error:
...     print(error.status == pla.INFEASIBLE)
True
>>> solver.solve(cap=0.39)[x]
0.3
```

### `pla.Solution`

Obtain a solution from `Solver.solve`.
Calling `pla.Solution()` directly raises `TypeError`.
Index a solution with the original expressions, in model units.

| Operation | Result |
| --- | --- |
| `solution[x]` | A single `int` or `float` |
| `solution[x, y, x - y]` | A tuple of values in the requested order |
| `solution[x,]` | A one-element tuple |
| `solution[tuple(expressions)]` | A tuple preserving repetitions and order, including the empty tuple |

Unit-step variables return Python `int` values.
An expression simplified to the variable itself, such as `x * 1`, counts as that variable.
Other variables, fixed and per-call parameters and computed expressions return `float` values.
Each solution retains its inputs and variable values across later calls.
Expressions built after solving may use any symbols from the same model declared before compilation.
A lookup evaluates only the requested expressions and never reruns the optimizer.
A query may combine `abs` and `pla.relu` even when that expression could not be used as an objective.

A key other than an expression or tuple of expressions raises `TypeError`.
The solution is not iterable.
A symbol from another model or declared after compilation raises `ValueError`.
A required division by zero raises `ZeroDivisionError` and a result outside float64 range raises `ArithmeticError`.
During lookup, a zero scalar multiplier removes its term even if the scalar became zero only at solve time.
For instance, if `gate` and `p` are zero, `solution[gate * (1 / p)]` returns zero while `solution[1 / p]` raises `ZeroDivisionError`.

## Errors

### `pla.UnsupportedModel`

This subclass of `ValueError` reports structural rejection at compilation.

### `pla.SolveError`

This subclass of `ArithmeticError` has an integer `status`.
Compare it with these distinct integer constants.

| Status | Meaning |
| --- | --- |
| `pla.INVALID` | Nonfinite parameter, negative penalty weight or zero divisor required by the compiled problem. |
| `pla.INFEASIBLE` | No point satisfies all bounds, grids and constraints for these inputs. |
| `pla.NUMERICAL` | Range or accuracy prevents a reliable result, including a tick range violation or lost nonzero coefficient. |
| `pla.UNSUPPORTED` | Reserved. Structural rejection raises `pla.UnsupportedModel` at compilation. |

## Numerical limits

All calculations use float64.
Intermediate products and quotients must be finite.
A nonzero coefficient that overflows or underflows to zero during scaling cannot be silently discarded.
Constant arithmetic outside the supported range raises `ValueError`.
An unrepresentable fixed grid coefficient raises `pla.UnsupportedModel`.
Numerical failure at solve time raises `pla.SolveError` with status `pla.NUMERICAL`.

### Grids

For a decimal step `h`, write the shortest round-trip decimal representation of `h` as a reduced fraction `u/v`.
If either integer exceeds `2**53`, use `u=h` and `v=1`.
The model value of tick `k` is `(k * u) / v`.
A coefficient `c` places the corresponding boundary at `(k * (u * c)) / v`.
Use the same boundaries for hard constraints and penalty breakpoints, including negative values.
Compare the supplied bound with the grid value directly, with no epsilon.
For example, at `step=0.1` the bound `3*x <= 0.3` permits `x=0.1`.
Replacing 0.3 with the preceding float excludes that point.

For every stepped variable, the declared bounds expressed in ticks must fit in `[-2**50, 2**50]`.
For variables in the shared sum the sum of their maximum absolute tick bounds, after rounding each interval inward, must also fit within `2**50`.

When all variables have the same step, adding or subtracting values exactly representable on that grid preserves their integer tick sum or difference within range.
On a 0.001 grid, the model expression `a - b` with `a=0.12` and `b=0.07` gives 50 ticks whether the parameters are fixed at compilation or passed to `solve`.
PLiRA cannot recover the operands of an already rounded Python expression.

### Continuous values

Continuous constraints use float64 arithmetic. Rounding can affect feasibility near a boundary, especially when terms nearly cancel.
For example, `x + y == z` can be infeasible when the variables are fixed at 0.1, 0.2 and 0.3.
If your application allows a deviation `eps`, specify it in model units with `m.constraint(x + y - z, lb=-eps, ub=eps)`.
Choose `eps` from your application requirements. Internal rounding checks may vary with the formulation.
See [Continuous tolerances](usage-guide.md#continuous-tolerances) for an example.

Adding and then subtracting the same large term must preserve a representable smaller residual.
This includes multiplication or division by one and the positive branch of `pla.relu`.
For example, when `a=2**50` and `b=0.07`, `(a + b) - a` as a model expression evaluates to 0.07.
Other products, quotients and nearly equal costs are subject to float64 rounding.
Feasibility tolerances do not relax the priority order of the objectives.

## Complexity

After warm-up, one `solve` takes `O(p + N log N)` time and `O(p + N)` space.
Here `p` counts input values and scalar operations in the compiled problem.
`N` counts variables, constraints, objective terms, priority levels and stored nonzero coefficients across priorities.
The bound is independent of the number of grid points and excludes compilation.
Looking up a variable takes constant time.
A compound lookup takes time linear in the distinct expression nodes it uses, including shared subexpressions.
