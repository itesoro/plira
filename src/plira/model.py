"""Declare parameters, variables, constraints and objectives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, NoReturn, overload

import plira as pla

from ._detail import types as op
from ._detail.tape import Tape, number
from ._detail.typing import Number


@dataclass(frozen=True, slots=True)
class Constraint:
    """
    Represent a symbolic comparison accepted by `Model.constraint`.

    Build it with `<=`, `>=` or `==`. The comparison takes effect only
    when passed to `constraint`. It cannot be used as a Python truth value.
    """

    left: Expression
    equality: bool = False

    def __bool__(self) -> NoReturn:
        raise TypeError(
            "symbolic comparisons have no truth value. Pass separate comparisons "
            "to constraint() or use lb and ub for scalar bounds"
        )


@dataclass(frozen=True, slots=True, eq=False)
class Expression:
    """
    Represent a scalar or a symbolic function of the decision variables.

    Obtain expressions from `Model.parameter`, `Model.variable` and
    arithmetic. Use addition, subtraction, negation, `abs` and `pla.relu`.
    In products, at least one factor must be a constant or depend
    only on parameters. Divisors must also be scalar and nonzero.
    For fixed inputs an affine expression is a constant plus a
    weighted sum of variables.

    Comparing two expressions with `<=`, `>=` or `==` creates a
    constraint for `Model.constraint`. Expressions and comparisons have
    no truth value. Using either as a condition, multiplying two
    variable-dependent expressions or dividing by a variable raises
    `TypeError`. Mixing expressions from different models raises
    `ValueError`. Dividing by a literal zero raises `ZeroDivisionError`.
    """

    model: Model
    kind: str
    ref: int = 0
    left: Expression | None = None
    right: Expression | None = None

    # Symbolic equality produces constraints, so expressions cannot be dictionary keys.
    __hash__: ClassVar[None] = None  # type: ignore[assignment]

    def __bool__(self) -> NoReturn:
        raise TypeError("symbolic values have no truth value")

    def __add__(self, other: Number | Expression) -> Expression:
        m = self.model
        b = m._expr(other)
        if self.kind == b.kind == "scalar":
            return m._scalar(m._tape.apply(op.ADD, self.ref, b.ref))
        return Expression(m, "sum", left=self, right=b)

    __radd__ = __add__

    def __neg__(self) -> Expression:
        if self.kind == "scalar":
            return self.model._scalar(self.model._tape.apply(op.NEG, self.ref))
        return self * -1

    def __sub__(self, other: Number | Expression) -> Expression:
        return self + (-self.model._expr(other))

    def __rsub__(self, other: Number | Expression) -> Expression:
        return self.model._expr(other) + (-self)

    def __mul__(self, other: Number | Expression) -> Expression:
        m = self.model
        b = m._expr(other)
        if self.kind == b.kind == "scalar":
            return m._scalar(m._tape.apply(op.MUL, self.ref, b.ref))
        if self.kind == "scalar":
            return b * self
        if b.kind != "scalar":
            raise TypeError("products of decision expressions are not affine")
        if b.ref == 0:
            return b
        if b.ref == 1:
            return self
        return Expression(m, "scale", b.ref, self)

    __rmul__ = __mul__

    def __truediv__(self, other: Number | Expression) -> Expression:
        m = self.model
        ref = m._parameter_expr(other).ref
        if ref == 0:
            raise ZeroDivisionError("division by zero in model")
        if self.kind == "scalar":
            return m._scalar(m._tape.apply(op.DIV, self.ref, ref))
        return self * m._scalar(m._tape.apply(op.DIV, 1, ref))

    def __rtruediv__(self, other: Number | Expression) -> Expression:
        return self.model._expr(other) / self

    def __abs__(self) -> Expression:
        if self.kind == "scalar":
            return relu(self) + relu(-self)
        return Expression(self.model, "abs", left=self)

    def __le__(self, other: Number | Expression) -> Constraint:
        return Constraint(self - other)

    def __ge__(self, other: Number | Expression) -> Constraint:
        return Constraint(self.model._expr(other) - self)

    def __eq__(self, other: Number | Expression) -> Constraint:  # type: ignore[override]
        return Constraint(self - other, True)


@overload
def relu(x: Expression) -> Expression: ...
@overload
def relu(x: Number) -> float: ...
def relu(x: Number | Expression) -> float | Expression:
    """
    Return the positive part of a number or expression.

    Parameters
    ----------
    x : real scalar or Expression
        A finite number or an expression. In an objective, the argument
        of a penalty must be affine in the variables. When reading a
        solution, you may nest expressions such as `pla.relu(abs(x) - 1)`.

    Returns
    -------
    float or Expression
        The value `max(0, x)` for a number, or a symbolic expression
        with that value. For example, `pla.relu(x - cap)` penalizes only
        the amount above the cap.

    Raises
    ------
    TypeError
        A numeric argument is not a real scalar.
    ValueError
        A numeric argument is nonfinite or loses integer precision.
    """
    if not isinstance(x, Expression):
        return max(0.0, number(x))
    if x.kind == "scalar":
        return x.model._scalar(x.model._tape.apply(op.POS, x.ref))
    return Expression(x.model, "relu", left=x)


def _plain_parameters(values: dict[str, Number]) -> dict[str, Number]:
    """Use the same name lookup as declarations, without copying ordinary keyword arguments."""
    for name in values:
        if type(name) is not str:
            plain = {str.__str__(key): value for key, value in values.items()}
            if len(plain) != len(values):
                raise TypeError("multiple values for the same parameter")
            return plain
    return values


class Model:
    """
    Model linear and convex piecewise-linear costs on bounded variables.

    A parameter is an input supplied by the caller. A variable is a
    decision made by the solver. Declare at least one variable and call
    `minimize` once. Each call to `constraint` adds constraints to the same
    problem. A solution must satisfy all bounds and constraints.

    Use distinct names for variables and parameters within a model.
    Build all expressions for a problem from the same model.

    Use finite real scalars such as Python or NumPy integers and floats.
    Calculations use float64. For a parameter, Python `False` and `True`
    also work as 0 and 1. Integer parameter values must lie between
    `-2**53` and `2**53`, inclusive.
    """

    def __init__(self) -> None:
        self._tape = Tape()
        self._names: set[str] = set()
        self._parameters: list[str] = []
        self._variables: list[str] = []
        self._bounds: list[tuple[int, int]] = []
        self._steps: list[float | None] = []
        self._constraints: list[tuple[Constraint, bool]] = []
        self._objectives: tuple[Expression, ...] = ()

    def _expr(self, value: Number | Expression) -> Expression:
        if isinstance(value, Expression):
            if value.model is not self:
                raise ValueError("cannot combine expressions from different models")
            return value
        return self._scalar(self._tape.const(value))

    def _scalar(self, ref: int) -> Expression:
        return Expression(self, "scalar", ref)

    def _parameter_expr(self, value: Number | Expression) -> Expression:
        x = self._expr(value)
        if x.kind != "scalar":
            raise TypeError("expected a parameter expression or constant")
        return x

    def _register(self, name: str, sequence: list[str]) -> int:
        if not isinstance(name, str):
            raise ValueError("variable and parameter names must be strings")
        # Store plain strings so a subclass cannot override name lookup or diagnostics.
        name = str.__str__(name)
        if not name or name in self._names:
            raise ValueError("variable and parameter names must be unique and nonempty")
        self._names.add(name)
        sequence.append(name)
        return len(sequence) - 1

    def parameter(self, name: str) -> Expression:
        """
        Declare an input whose value is fixed for one solve.

        Parameters
        ----------
        name : str
            Unique nonempty name. Pass it as a keyword to `compile` to fix
            its value for one solver, or to every call of `solve` on that
            solver.

        Returns
        -------
        Expression
            A scalar that can occur in bounds, coefficients and objectives.

        Raises
        ------
        ValueError
            The name is empty, already in use or not a string.
        """
        i = self._register(name, self._parameters)
        return self._scalar(self._tape.put(op.INPUT, i))

    def variable(
        self,
        name: str,
        *,
        lb: Number | Expression = 0,
        ub: Number | Expression,
        step: Number | None = None,
        integer: bool = False,
    ) -> Expression:
        """
        Declare a decision variable with inclusive bounds.

        Parameters
        ----------
        name : str
            Unique nonempty name. Use the returned expression to read its value.
        lb : real scalar or Expression, optional
            Minimum value, default 0. May depend on parameters only.
        ub : real scalar or Expression
            Maximum value. May depend on parameters only.
        step : positive real scalar, optional
            Restrict the variable to `x = step * k` for integer `k`.
            The grid is anchored at zero even when the lower bound is nonzero.
            Without a step or an integer restriction, x is continuous.
        integer : bool, optional
            Use unit steps when true. Mutually exclusive with `step`.

        Returns
        -------
        Expression
            A variable in model units. Bounds, objectives, constraints
            and the value in a solution all use these units.

        Raises
        ------
        ValueError
            Invalid name, nonfinite constant, nonpositive step or both
            `integer=True` and `step` specified.
        TypeError
            A bound depends on a decision variable, a step is symbolic,
            a constant is not a real number or `integer` is not a boolean.

        Notes
        -----
        The solver optimizes over allowed grid points. For example, with
        bounds [0.15, 0.39] and step 0.1, the choices are 0.2 and 0.3.
        An interval containing no allowed point makes the problem infeasible.

        Examples
        --------
        >>> import plira as pla
        >>> m = pla.Model()
        >>> x = m.variable("x", lb=0.15, ub=0.39, step=0.1)
        >>> m.minimize(abs(x - 0.28))
        >>> s = m.compile()
        >>> s.solve()[x]
        0.3
        """
        if not isinstance(integer, bool):
            raise TypeError("integer must be bool")
        if integer and step is not None:
            raise ValueError("use integer=True or step, not both")
        if integer:
            step = 1.0
        if step is not None:
            step = number(step)
            if step <= 0.0:
                raise ValueError("step must be positive")
        bounds = self._parameter_expr(lb).ref, self._parameter_expr(ub).ref
        i = self._register(name, self._variables)
        self._bounds.append(bounds)
        self._steps.append(step)
        return Expression(self, "variable", i)

    @overload
    def constraint(
        self, *constraints: Constraint, lb: None = None, ub: None = None, robust: bool = False
    ) -> None: ...
    @overload
    def constraint(
        self,
        *expressions: Expression,
        lb: Number | Expression,
        ub: Number | Expression | None = None,
        robust: bool = False,
    ) -> None: ...
    @overload
    def constraint(
        self,
        *expressions: Expression,
        lb: None = None,
        ub: Number | Expression,
        robust: bool = False,
    ) -> None: ...
    def constraint(
        self,
        *constraints: Constraint | Expression,
        lb: Number | Expression | None = None,
        ub: Number | Expression | None = None,
        robust: bool = False,
    ) -> None:
        """
        Add one or more hard constraints. All of them must hold.

        Parameters
        ----------
        *constraints : Constraint or Expression
            Pass comparisons such as `m.constraint(x >= lo, y <= hi)`.
            With either bound, pass affine expressions instead.
            For example, `m.constraint(x, y, lb=lo, ub=hi)` bounds
            each of `x` and `y` independently.
        lb, ub : real scalar or Expression, optional
            Inclusive lower and upper bounds. Each may depend on parameters
            only. A missing bound or `None` leaves that side unrestricted.
        robust : bool, optional
            By default, check each comparison at the proposed solution.
            If true, it must also hold after replacing every participating
            variable `x[i]` by `a[i] * x[i]` for every independent choice of
            `0 <= a[i] <= 1`. Repeated uses of the same variable share one
            factor. The declared lower bound of each participating
            variable must be a nonnegative constant by compile time.

        Raises
        ------
        ValueError
            No positional arguments, a nonfinite bound or an expression
            from another model.
        TypeError
            A comparison from another model, a positional argument of
            the wrong kind, a nonnumeric or decision-dependent bound,
            or a non-boolean `robust`.

        Notes
        -----
        With `robust=True`, independent scaling applies only to
        the comparisons in this call. Objectives and variable bounds
        apply to the proposed values.
        All fractions may be zero. If the comparison already fails at
        zero, a robust constraint makes the problem infeasible.
        The compiler checks that the comparisons are affine.

        Examples
        --------
        Either variable may scale to zero, so the robust range limits
        `x` to 2 and `y` to 1.

        >>> import plira as pla
        >>> m = pla.Model()
        >>> x = m.variable("x", ub=6, integer=True)
        >>> y = m.variable("y", ub=6, integer=True)
        >>> m.constraint(x - y, lb=-1, ub=2)
        >>> m.minimize(-x - y)
        >>> full = m.compile()
        >>> m.constraint(x - y, lb=-1, ub=2, robust=True)
        >>> full.solve()[x, y], m.compile().solve()[x, y]
        ((6, 6), (2, 1))
        """
        if not isinstance(robust, bool):
            raise TypeError("robust must be bool")
        if not constraints:
            raise ValueError("supply at least one constraint")
        rows: list[Constraint] = []
        if lb is None and ub is None:
            for constraint in constraints:
                if not isinstance(constraint, Constraint) or constraint.left.model is not self:
                    raise TypeError("expected comparisons (<=, >=, ==) from this model")
                rows.append(constraint)
        else:
            expressions: list[Expression] = []
            for expr in constraints:
                if not isinstance(expr, Expression):
                    raise TypeError("pass expressions when using lb or ub")
                expressions.append(self._expr(expr))
            lower = self._parameter_expr(lb) if lb is not None else None
            upper = self._parameter_expr(ub) if ub is not None else None
            # Only roll back generated comparisons. Numeric conversions may
            # have created expressions that the caller still holds.
            with self._tape.transaction():
                for expression in expressions:
                    if lower is not None:
                        rows.append(expression >= lower)
                    if upper is not None:
                        rows.append(expression <= upper)
        self._constraints.extend((row, robust) for row in rows)

    def minimize(self, objective: Number | Expression, *priorities: Number | Expression) -> None:
        """
        Set all objectives in decreasing order of priority.

        Parameters
        ----------
        objective : real scalar or Expression
            Primary objective. Each objective may contain an affine part
            and a sum of nonnegatively weighted `abs` and `pla.relu` terms with
            affine arguments. Weights may depend on parameters.
        *priorities : real scalars or Expressions
            Minimize each subsequent objective over the feasible points
            that attain every earlier minimum. No improvement in a later
            objective justifies worsening an earlier one.

        Raises
        ------
        ValueError
            Objectives were already declared or an expression belongs to
            another model.

        Notes
        -----
        Use one weighted sum to allow tradeoffs. If multiple solutions
        still tie, supply another objective when the choice matters.
        For example, with `x + y == 5`, minimizing `x + y` leaves the split
        open. Adding `-x` as a second objective maximizes x among the ties.
        """
        if self._objectives:
            raise ValueError("declare all priorities in one call to minimize()")
        self._objectives = tuple(self._expr(x) for x in (objective, *priorities))

    def compile(self, /, **fixed: Number) -> pla.Solver:
        """
        Fix selected inputs and check the remaining problem before use.

        Parameters
        ----------
        **fixed : real scalars
            Finite values keyed by parameter name. Each is bound for the
            lifetime of this solver. A term with a known zero multiplier
            drops out before the structure check. A zero supplied later
            to `solve` cannot change which models compile.

        Returns
        -------
        Solver
            An independent solver for the model as declared at this call.
            Subsequent edits and other calls to `compile` leave it unchanged.
            Feasibility is decided separately for each set of input values.

        Raises
        ------
        UnsupportedModel
            The remaining model violates the structural requirements below.
        ValueError
            Unknown parameter, invalid fixed value, missing
            variable or objective, negative constant penalty weight, or
            invalid lower bound in a robust constraint.
        TypeError
            A fixed input is not real, or a constraint or the argument
            of a penalty depends nonlinearly on decision variables.
        ZeroDivisionError
            A required divisor is fixed at zero.

        Notes
        -----
        To check the structure, substitute `x = step * k` for
        each stepped variable. Keep continuous variables in model units.
        Single-variable penalties and constraints are allowed. All
        multivariable penalty arguments must use one common sum, with
        each coefficient equal to +1 or -1, up to an overall factor
        and an offset. The sum must contain only tick counts or only
        continuous variables. Multivariable constraints may bound the
        same sum and disjoint subtotals with matching signs. If there
        are any multivariable constraints or penalties, one of them
        must contain the full sum. Linear objective terms are unrestricted.

        Apply this rule after fixing parameters and dropping variables
        fixed to zero. For a robust inequality `sum(c[i] * x[i]) <= cap`,
        combine repeated terms and replace each coefficient by
        `max(0, c[i])`. Check both directions of an equality separately.

        For example, given `z = x + y - w`, a penalty on `z` can coexist
        with `x + y <= cap`. A second penalty on `x + y` would require
        another sum. The compiler must be able to recognize a shared
        factor symbolically for all unfixed parameter values.

        After JIT warm-up, each `solve` takes `O(p + N log N)` time
        and `O(p + N)` space. Here `p` counts inputs and scalar operations.
        `N` counts variables, constraints, objective terms, priorities
        and nonzero coefficients. The bound is independent of the number
        of grid points. It excludes model compilation.

        Examples
        --------
        The two different sums below cannot share a single solver.
        Fix the switches before use, then vary the target at each solve.

        >>> import plira as pla
        >>> m = pla.Model()
        >>> a, b, target = [m.parameter(name) for name in ("a", "b", "target")]
        >>> x, y, z = [m.variable(name, ub=10, integer=True) for name in "xyz"]
        >>> m.minimize(a*abs(x - z - target) + b*abs(y - z - target), x + y + z)
        >>> try:
        ...     m.compile()
        ... except pla.UnsupportedModel:
        ...     print("Two different sums")
        Two different sums
        >>> left = m.compile(a=1, b=0)
        >>> right = m.compile(a=0, b=1)
        >>> left.solve(target=3)[x, y, z], right.solve(target=4)[x, y, z]
        ((3, 0, 0), (0, 4, 0))
        """
        from ._detail.compiler import compile_model

        if not self._variables or not self._objectives:
            raise ValueError("declare at least one variable and an objective")
        fixed = _plain_parameters(fixed)
        unknown = fixed.keys() - set(self._parameters)
        if unknown:
            raise ValueError(f"unknown fixed parameters {sorted(unknown)}")
        return compile_model(self, fixed)
