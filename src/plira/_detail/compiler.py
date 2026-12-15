"""Compile expressions into rows, then certify their common signed sum after scaling."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import TypeAlias

import numpy as np

from ..model import Expression, Model
from ..solver import Solver
from . import types as op
from .numeric import parameter_value
from .tape import Tape
from .typing import BoolArray, FloatArray, IntArray, Number
from .values import Bindings

Bounds: TypeAlias = list[tuple[int, int]]


@dataclass
class Row:
    kind: int
    coefficients: dict[int, int]
    offset: int
    weight: int = 0
    priority: int = 0


def _bind(
    model: Model, fixed: dict[str, float], grid: tuple[float, float]
) -> tuple[Tape, list[int], tuple[str, ...], Bounds]:
    """Replay the scalar DAG with bound inputs replaced by constants."""
    original = model._tape
    tape = Tape(grid)
    parameters = tuple(k for k in model._parameters if k not in fixed)
    index = {name: i for i, name in enumerate(parameters)}
    refs: list[int] = []
    for i, (kind, a, b) in enumerate(original.ops):
        if kind == op.CONSTANT:
            ref = tape.const(original.values[i], original.tails[i])
        elif kind == op.INPUT:
            key = model._parameters[a]
            if key in fixed:
                ref = tape.const(fixed[key])
            else:
                ref = tape.put(op.INPUT, index[key])
        else:
            ref = tape.apply(kind, refs[a], refs[b])
        refs.append(ref)
    bounds = [(refs[lo], refs[hi]) for lo, hi in model._bounds]
    return tape, refs, parameters, bounds


def _terms(expr: Expression, tape: Tape, refs: list[int]) -> Iterator[tuple[Expression, int]]:
    # An explicit stack supports long sums without recursion or a dense coefficient matrix.
    stack = [(expr, 1)]
    while stack:
        node, weight = stack.pop()
        if node.kind == "sum":
            assert node.left is not None and node.right is not None
            stack.append((node.right, weight))
            stack.append((node.left, weight))
        elif node.kind == "scale":
            factor = tape.apply(op.MUL, weight, refs[node.ref])
            if factor:
                assert node.left is not None
                stack.append((node.left, factor))
        else:
            yield node, weight


def _affine(
    expr: Expression,
    tape: Tape,
    refs: list[int],
    penalties: list[Row] | None = None,
    priority: int = 0,
) -> Row:
    coefficients: dict[int, int] = {}
    offset = 0
    for node, weight in _terms(expr, tape, refs):
        if node.kind == "scalar":
            offset = tape.apply(op.ADD, offset, tape.apply(op.MUL, weight, refs[node.ref]))
        elif node.kind == "variable":
            i = node.ref
            coefficients[i] = tape.apply(op.ADD, coefficients.get(i, 0), weight)
        else:
            if penalties is None:
                raise TypeError("constraints and arguments of abs/relu must be affine")
            if tape.fixed(weight) and tape.values[weight] < 0:
                raise ValueError("weights on abs/relu must be nonnegative")
            assert node.left is not None
            row = _affine(node.left, tape, refs)
            row.kind = op.ABS if node.kind == "abs" else op.HINGE
            row.weight = weight
            row.priority = priority
            penalties.append(row)
    return Row(op.HARD, {i: v for i, v in coefficients.items() if v}, offset)


def _rows(model: Model, tape: Tape, refs: list[int], bounds: Bounds) -> tuple[list[Row], list[Row]]:
    rows: list[Row] = []
    for constraint, robust in model._constraints:
        positive = _affine(constraint.left, tape, refs)
        forms = [positive]
        if constraint.equality:
            forms.append(
                Row(
                    op.HARD,
                    {i: tape.apply(op.NEG, k) for i, k in positive.coefficients.items()},
                    tape.apply(op.NEG, positive.offset),
                )
            )
        for row in forms:
            if robust:
                # Maximize the row over alpha_i in [0,1]. Collect repeated variables
                # first, since all occurrences of the same quantity share one alpha.
                for i, value in list(row.coefficients.items()):
                    lower, _ = bounds[i]
                    if not tape.fixed(lower) or tape.values[lower] < 0:
                        raise ValueError(
                            "robust constraints require a constant nonnegative lower bound "
                            f"for {model._variables[i]!r}"
                        )
                    worst = tape.apply(op.POS, value)
                    if worst:
                        row.coefficients[i] = worst
                    else:
                        del row.coefficients[i]
            rows.append(row)
    objectives = [
        _affine(expr, tape, refs, rows, priority) for priority, expr in enumerate(model._objectives)
    ]
    # A variable disabled by its bounds stays in the output as zero. Keep nonzero
    # fixed coordinates for the scale-aware feasibility checks in the kernel.
    for row in [*rows, *objectives]:
        for i in list(row.coefficients):
            lo, hi = bounds[i]
            if lo == hi == 0:
                del row.coefficients[i]
    return rows, objectives


def _scaled(tape: Tape, ref: int, unit: float) -> int:
    if unit == 1.0:
        return ref
    if tape.ops[ref][0] == op.NEG:
        return tape.apply(op.NEG, _scaled(tape, tape.ops[ref][1], unit))
    numerator, denominator = _scale(unit)
    try:
        return tape.apply(
            op.DIV, tape.apply(op.MUL, ref, tape.const(numerator)), tape.const(denominator)
        )
    except ValueError as exc:
        raise op.UnsupportedModel("coefficient overflow or underflow after step scaling") from exc


def _signature(
    coefficients: dict[int, int], units: FloatArray, tape: Tape, name: str
) -> tuple[dict[int, int], int]:
    """Match coefficients of the form common_factor times a static signed vector."""
    signs = {}
    common = None
    for i, ref in coefficients.items():
        factor = _scaled(tape, ref, units[i])
        if tape.fixed(factor):
            val = tape.values[factor]
            key = tape.const(abs(val))
            signs[i] = 1 if val > 0 else -1
        elif tape.ops[factor][0] == op.NEG:
            key = tape.ops[factor][1]
            signs[i] = -1
        else:
            key = factor
            signs[i] = 1
        if common is not None and key != common:
            scaled = " after step scaling" if any(units[k] != 1 for k in coefficients) else ""
            raise op.UnsupportedModel(f"unequal coefficient magnitudes{scaled} in {name}")
        common = key
    assert common is not None
    first = signs[min(signs)]
    if first < 0:
        signs = {i: -v for i, v in signs.items()}
        common = tape.apply(op.NEG, common)
    return signs, common


def _format_variables(indices: Iterable[int], names: list[str]) -> str:
    return ", ".join(repr(names[i]) for i in sorted(indices))


def _certify(
    rows: list[Row], model: Model, tape: Tape, units: FloatArray, discrete: BoolArray
) -> tuple[IntArray, IntArray, IntArray, FloatArray, FloatArray, BoolArray]:
    """Recognize one shared sum plus bounds on disjoint parts of that sum."""
    n = len(model._variables)
    directions = {}
    kind = {op.HARD: "constraint", op.ABS: "abs penalty", op.HINGE: "relu penalty"}
    for j, row in enumerate(rows):
        if len(row.coefficients) < 2:
            continue
        name = f"{kind[row.kind]} on ({_format_variables(row.coefficients, model._variables)})"
        row_signs, coef = _signature(row.coefficients, units, tape, name)
        if len({bool(discrete[i]) for i in row_signs}) > 1:
            raise op.UnsupportedModel(f"mixed discrete and continuous variables in {name}")
        directions[j] = row_signs, coef

    direction = max((d for d, _ in directions.values()), key=len, default={})
    signs = np.zeros(n, dtype=np.int64)
    groups = np.full(n, -1, dtype=np.int64)
    if direction:
        discrete[n] = discrete[next(iter(direction))]
    for i, v in direction.items():
        signs[i] = v

    subtotals: dict[frozenset[int], int] = {}
    axes = {}
    for j, (d, coef) in directions.items():
        if d == direction:
            # The auxiliary coordinate is minus the signed sum.
            axes[j] = n, tape.apply(op.NEG, coef)
            continue
        # A hard bound on a subtotal clips its ordered list of marginal costs.
        # Overlapping subsets or extra penalties would require another algorithm.
        subset = frozenset(d)
        names = model._variables
        if not d.keys() <= direction.keys():
            if rows[j].kind != op.HARD:
                raise op.UnsupportedModel(
                    "a multivariable penalty must use the full shared sum. "
                    f"Its variables ({_format_variables(d, names)}) do not cover "
                    f"({_format_variables(direction, names)})"
                )
            raise op.UnsupportedModel(
                "no constraint or penalty contains all variables from "
                f"({_format_variables(direction, names)}) and ({_format_variables(d, names)})"
            )
        first = min(d)
        orientation = direction[first]
        for i, sign in d.items():
            if direction[i] != orientation * sign:
                raise op.UnsupportedModel(
                    f"{names[first]!r} and {names[i]!r} "
                    "are added in one sum and subtracted in another"
                )
        if rows[j].kind != op.HARD:
            raise op.UnsupportedModel(
                f"the subtotal ({_format_variables(d, names)}) can have limits. "
                "A multivariable penalty must use the full sum over "
                f"({_format_variables(direction, names)})"
            )
        if subset not in subtotals:
            for i in d:
                if groups[i] >= 0:
                    previous = next(s for s in subtotals if i in s)
                    raise op.UnsupportedModel(
                        f"subtotals ({_format_variables(previous, names)}) and "
                        f"({_format_variables(d, names)}) overlap at {names[i]!r}"
                    )
        group = subtotals.setdefault(subset, len(subtotals))
        for i in d:
            groups[i] = group
        axes[j] = n + 1 + group, coef if orientation > 0 else tape.apply(op.NEG, coef)
    count = len(subtotals)
    if count:
        discrete = np.append(discrete, np.full(count, discrete[n]))
        units = np.append(units, np.ones(count))

    table = np.empty((len(rows), 7), dtype=np.int64)
    ratios = np.zeros((len(rows), 2))
    for j, row in enumerate(rows):
        if j in axes:
            i, ref = axes[j]
        elif row.coefficients:
            i, ref = next(iter(row.coefficients.items()))
            ref = _scaled(tape, ref, units[i])
            if signs[i] < 0:
                ref = tape.apply(op.NEG, ref)
        else:
            i, ref = -1, 0
        raw = 0
        if i >= 0 and discrete[i]:
            # Keep the grid and the original coefficient separate at all times.
            source, raw = next(iter(row.coefficients.items()))
            ratios[j] = _scale(units[source])
        table[j] = (row.kind, i, ref, row.offset, row.weight, raw, 0)
    return signs, groups, table, ratios, units, discrete


def _costs(
    objectives: list[Row], rows: list[Row], table: IntArray, units: FloatArray, tape: Tape, n: int
) -> tuple[IntArray, IntArray, IntArray]:
    # Allocate a slot for each (axis, priority) that can have nonzero slope.
    # Retaining at least one per axis simplifies the single-objective kernel.
    costs: list[dict[int, int]] = [dict() for _ in range(n + 1)]
    for level, objective in enumerate(objectives):
        for i, ref in objective.coefficients.items():
            costs[i][level] = _scaled(tape, ref, units[i])
    for j, row in enumerate(rows):
        axis = table[j, 1]
        if row.kind != op.HARD and axis >= 0:
            costs[axis].setdefault(row.priority, 0)
    starts = [0]
    priorities = []
    linear = []
    for entries in costs:
        if not entries:
            entries[0] = 0
        for level in sorted(entries):
            priorities.append(level)
            linear.append(entries[level])
            entries[level] = len(linear) - 1
        starts.append(len(linear))
    for j, row in enumerate(rows):
        axis = table[j, 1]
        if row.kind != op.HARD and axis >= 0:
            table[j, 6] = costs[axis][row.priority]
    return (
        np.asarray(linear, dtype=np.int64),
        np.asarray(starts, dtype=np.int64),
        np.asarray(priorities, dtype=np.int64),
    )


def _scale(value: float) -> tuple[float, float]:
    # Use small integer scales for common decimal grids. This is compilation only.
    v = Fraction(str(value))
    if v.numerator <= 2**53 and v.denominator <= 2**53:
        return float(v.numerator), float(v.denominator)
    return value, 1.0


def _prune(
    tape: Tape, bounds: IntArray, linear: IntArray, table: IntArray, offsets: list[int]
) -> tuple[IntArray, FloatArray]:
    """Keep only scalar operations used by this model, in topological order."""
    roots = [bounds, linear, table[:, 2:6]]
    live = np.zeros(len(tape.ops), dtype=bool)
    live[[0, 1, *offsets]] = True
    for array in roots:
        live[array] = True
    for i in range(len(tape.ops) - 1, -1, -1):
        kind, a, b = tape.ops[i]
        if live[i] and kind not in (op.CONSTANT, op.INPUT):
            live[a] = live[b] = True
    remap = np.cumsum(live, dtype=np.int64) - 1
    for array in roots:
        array[:] = remap[array]
    ops = np.asarray(tape.ops, dtype=np.int64)[live]
    arithmetic = (ops[:, 0] != op.CONSTANT) & (ops[:, 0] != op.INPUT)
    ops[arithmetic, 1:] = remap[ops[arithmetic, 1:]]
    return ops, np.column_stack((tape.values, tape.tails))[live]


def compile_model(model: Model, fixed: Mapping[str, Number]) -> Solver:
    step = model._steps[0]
    grid = _scale(step) if step is not None and len(set(model._steps)) == 1 else (0.0, 0.0)
    inputs = {name: parameter_value(name, value) for name, value in fixed.items()}
    tape, refs, parameters, bound_refs = _bind(model, inputs, grid)
    rows, objectives = _rows(model, tape, refs, bound_refs)
    n = len(model._variables)
    discrete = np.array([v is not None for v in model._steps] + [False], dtype=np.bool_)
    units = np.array([s if s is not None else 1.0 for s in model._steps] + [1.0])
    bounds = np.array(bound_refs, dtype=np.int64)
    signs, groups, table, ratios, units, discrete = _certify(rows, model, tape, units, discrete)
    linear, starts, priorities = _costs(objectives, rows, table, units, tape, n)
    offsets = [obj.offset for obj in objectives]
    ops, constants = _prune(tape, bounds, linear, table, offsets)
    if np.any((ops[:, 0] == op.DIV) & (ops[:, 2] == 0)):
        raise ZeroDivisionError("division by a fixed zero parameter")
    scales = np.array([_scale(v) for v in units])
    program = op.Program(
        ops,
        constants,
        len(parameters),
        *grid,
        bounds,
        linear,
        signs,
        units,
        discrete,
        scales,
        table,
        ratios,
        sum(row.kind != op.HARD for row in rows),
        groups,
        starts,
        priorities,
        len(objectives),
    )
    for array in program:
        if isinstance(array, np.ndarray):
            array.flags.writeable = False
    bindings = Bindings(model._tape, tuple(model._parameters), inputs, grid)
    return Solver._from_compiled(program, parameters, tuple(model._variables), bindings)
