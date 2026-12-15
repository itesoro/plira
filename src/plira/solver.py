"""Solve compiled problems and read values from independent solutions."""

from __future__ import annotations

from typing import cast, overload

import numpy as np

from ._detail import kernel, types
from ._detail.numeric import parameter_value
from ._detail.typing import FloatArray, Number
from ._detail.values import Bindings, expression_value
from .model import Expression, _plain_parameters


class Solution:
    """
    Read variables, parameters and expressions at one optimal point.

    Obtain a solution from `Solver.solve`.
    Use `solution[x]` for one value and `solution[x, y, difference]` for a
    tuple in the requested order. Repeated keys repeat the value.
    `solution[x,]` returns a one-element tuple. For a sequence of
    expressions use `solution[tuple(expressions)]`.

    All values are in model units. Unit-step variables return Python
    integers, including expressions simplified to the variable itself.
    Other variables, parameters and computed expressions return floats.
    Both fixed and per-call parameters are available.

    You can build expressions after solving. Use symbols declared in
    the same model before the solver was compiled. Each solution keeps
    its own inputs and values across later calls, including failures.

    Raises
    ------
    TypeError
        A key is not an expression or a tuple of expressions. Integer indices,
        strings and symbolic comparisons are invalid keys.
    ValueError
        A symbol comes from another model or was declared after compilation.
    ZeroDivisionError
        An active term of the requested expression divides by zero.
    ArithmeticError
        An expression cannot be evaluated within float64 range.

    Notes
    -----
    A variable lookup takes constant time. Compound expressions are
    evaluated on demand in time proportional to the number of nodes
    they use. Reading an expression never runs the optimizer again.
    A zero scalar multiplier removes its term. For example, when
    `gate` and `p` are zero, `solution[gate * (1 / p)]` returns zero
    and `solution[1 / p]` raises `ZeroDivisionError`.

    Examples
    --------
    >>> import plira as pla
    >>> m = pla.Model()
    >>> cap = m.parameter("cap")
    >>> demand = m.parameter("demand")
    >>> x = m.variable("x", ub=cap, step=0.001)
    >>> y = m.variable("y", ub=cap, step=0.001)
    >>> m.constraint(x + y <= cap)
    >>> m.minimize(pla.relu(demand - x), -y)
    >>> solver = m.compile(cap=0.12)
    >>> first = solver.solve(demand=0.07)
    >>> second = solver.solve(demand=0.10)
    >>> first[x], second[x]
    (0.07, 0.1)
    >>> difference = x - y
    >>> first[y, x, difference]
    (0.05, 0.07, 0.02)
    >>> first[cap, demand, x + y, abs(difference)]
    (0.12, 0.07, 0.12, 0.02)
    """

    __slots__ = ("_bindings", "_parameters", "_variables")

    _bindings: Bindings
    _parameters: dict[str, float]
    _variables: tuple[int | float, ...]

    def __new__(cls) -> Solution:
        raise TypeError("use Solver.solve() to obtain a solution")

    @classmethod
    def _from_values(
        cls, bindings: Bindings, parameters: dict[str, float], variables: tuple[int | float, ...]
    ) -> Solution:
        self = object.__new__(cls)
        self._bindings = bindings
        self._parameters = parameters
        self._variables = variables
        return self

    @overload
    def __getitem__(self, key: Expression, /) -> int | float: ...
    @overload
    def __getitem__(self, key: tuple[Expression, ...], /) -> tuple[int | float, ...]: ...
    def __getitem__(
        self, key: Expression | tuple[Expression, ...]
    ) -> int | float | tuple[int | float, ...]:
        """Read one expression or a tuple of expressions in the requested order."""
        if isinstance(key, tuple):
            return tuple(self._value(expr) for expr in key)
        return self._value(key)

    def _value(self, expr: Expression) -> int | float:
        if not isinstance(expr, Expression):
            raise TypeError("index a solution with expressions from the model")
        if expr.model._tape is not self._bindings.tape:
            raise ValueError("expression belongs to another model")
        if expr.kind == "variable":
            if expr.ref >= len(self._variables):
                raise ValueError("variable declared after compilation")
            return self._variables[expr.ref]
        return expression_value(expr, self._bindings, self._parameters, self._variables)


class Solver:
    """
    Solve the problem captured by `Model.compile` for successive inputs.

    Each call is independent. A failed solve leaves the solver available
    for another call with new inputs. Use one solver per concurrent caller.

    Attributes
    ----------
    parameters : tuple of str
        All parameter names left unfixed at compile time in declaration
        order, including parameters unused by the selected variant.
    variables : tuple of str
        Names of all variables in declaration order, including those
        fixed to zero. Use the expressions themselves to query a solution.
    """

    parameters: tuple[str, ...]
    variables: tuple[str, ...]

    _program: types.Program
    _bindings: Bindings
    _work: types.Workspace
    _args: FloatArray
    _out: FloatArray
    _integers: tuple[int, ...]

    def __new__(cls) -> Solver:
        raise TypeError("use Model.compile() to obtain a solver")

    @classmethod
    def _from_compiled(
        cls,
        program: types.Program,
        parameters: tuple[str, ...],
        variables: tuple[str, ...],
        bindings: Bindings,
    ) -> Solver:
        self = object.__new__(cls)
        self._program = program
        self.parameters = parameters
        self.variables = variables
        self._bindings = bindings
        self._work = types.workspace(program)
        self._args = np.empty(len(parameters))
        self._out = np.empty(len(variables))
        self._integers = tuple(
            i for i in range(len(variables)) if program.discrete[i] and program.units[i] == 1
        )
        return self

    def solve(self, /, **parameters: Number) -> Solution:
        """
        Return an optimal feasible point in model units.

        Parameters
        ----------
        **parameters : real scalars
            Supply exactly the names in `solver.parameters`, in any order.
            Values must be finite. Use `solve(**values)` for names containing
            punctuation. Each value applies to this call only.

        Returns
        -------
        Solution
            A point satisfying the bounds, grids and constraints that
            minimizes the objectives in lexicographic order, subject to
            floating-point precision. Read the result with `solution[x]`
            or `solution[x, y, expression]`.

        Raises
        ------
        TypeError
            A name is missing, extra or already fixed, or a value is not real.
        ValueError
            An integer parameter has magnitude greater than `2**53`.
        SolveError
            No usable solution was obtained. Inspect `error.status` for the
            reason. For example, `pla.INFEASIBLE` means the constraints and
            bounds admit no common point for these inputs.

        Notes
        -----
        For continuous quantities, express any acceptable deviation in
        the model, for example `m.constraint(x >= t - eps, x <= t + eps)`.
        Float64 rounding can affect feasibility near a boundary.
        A discrete solution is optimized on the grid. Rounding a continuous
        optimum can change feasibility and optimality. PLiRA prefers
        zero when the all-zero point is optimal. Other ties can yield
        any optimal point. Supply another objective if the split matters.

        Examples
        --------
        >>> import plira as pla
        >>> m = pla.Model()
        >>> bound = m.parameter("bound")
        >>> x = m.variable("x", lb=1, ub=bound, integer=True)
        >>> m.minimize(-x)
        >>> solver = m.compile()
        >>> try:
        ...     solver.solve(bound=0)
        ... except pla.SolveError as error:
        ...     print(error.status == pla.INFEASIBLE)
        True
        >>> solver.solve(bound=3.5)[x]
        3
        """
        parameters = _plain_parameters(parameters)
        if len(parameters) != len(self.parameters) or any(
            k not in parameters for k in self.parameters
        ):
            raise TypeError(f"expected parameters {self.parameters}, got {tuple(parameters)}")
        for i, name in enumerate(self.parameters):
            # Python creates a fresh kwargs dictionary for every call.
            parameters[name] = self._args[i] = parameter_value(name, parameters[name])
        status = kernel.solve_into(self._program, self._args, self._out, self._work)
        if status != types.OK:
            raise types.SolveError(status)
        values = self._out.tolist()
        for i in self._integers:
            values[i] = int(values[i])
        # Every entry in the local kwargs dictionary is now a validated float.
        return Solution._from_values(
            self._bindings, cast(dict[str, float], parameters), tuple(values)
        )
