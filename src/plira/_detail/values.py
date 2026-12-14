"""Evaluate the expressions selected by the caller against one solution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

from . import types as op
from .numeric import scalar_op
from .tape import Tape

if TYPE_CHECKING:
    from ..model import Expression

Value: TypeAlias = tuple[float, float] | ArithmeticError


@dataclass(frozen=True, slots=True)
class Bindings:
    # The model only appends nodes. Old references remain valid when the caller
    # builds another expression, including after compile() or solve().
    tape: Tape
    names: tuple[str, ...]
    fixed: dict[str, float]
    grid: tuple[float, float]


def _apply(code: int, left: Value, right: Value, grid: tuple[float, float]) -> Value:
    # Defer arithmetic errors until we know the term contributes. A zero
    # scalar factor can remove even a term containing an undefined quotient.
    if isinstance(left, ArithmeticError):
        return left
    if isinstance(right, ArithmeticError):
        return right
    status, value, tail = scalar_op(code, *left, *right, *grid)
    if status == op.INVALID:
        return ZeroDivisionError("division by zero in solution expression")
    if status != op.OK:
        return ArithmeticError("solution expression outside float64 range")
    return float(value), float(tail)


def _scalar(
    ref: int, bindings: Bindings, parameters: dict[str, float], cache: dict[int, Value]
) -> Value:
    # Evaluate only the requested dependencies. A pruned branch may contain
    # a zero divisor or inputs unused by this particular specialization.
    value: Value
    tape = bindings.tape
    pending = [ref]
    while pending:
        i = pending[-1]
        if i in cache:
            pending.pop()
            continue
        code, a, b = tape.ops[i]
        if code == op.CONSTANT:
            value = tape.values[i], tape.tails[i]
        elif code == op.INPUT:
            if a >= len(bindings.names):
                raise ValueError("parameter declared after compilation")
            name = bindings.names[a]
            value = (parameters[name] if name in parameters else bindings.fixed[name]), 0.0
        elif a not in cache:
            pending.append(a)
            continue
        elif b not in cache:
            pending.append(b)
            continue
        elif code == op.MUL and (cache[a] == (0.0, 0.0) or cache[b] == (0.0, 0.0)):
            value = (0.0, 0.0)
        else:
            value = _apply(code, cache[a], cache[b], bindings.grid)
        cache[i] = value
        pending.pop()
    return cache[ref]


def expression_value(
    expr: Expression,
    bindings: Bindings,
    parameters: dict[str, float],
    variables: tuple[int | float, ...],
) -> float:
    """Walk both graphs iteratively so large sums never consume Python's call stack."""
    value: Value
    scalars: dict[int, Value] = {}
    values: dict[int, Value] = {}
    pending = [expr]
    while pending:
        node = pending[-1]
        # Symbolic equality builds a constraint, so key shared subexpressions by identity.
        key = id(node)
        kind = node.kind
        if kind == "variable":
            if node.ref >= len(variables):
                raise ValueError("variable declared after compilation")
            value = variables[node.ref], 0.0
        elif kind == "scalar":
            value = _scalar(node.ref, bindings, parameters, scalars)
        else:
            assert node.left is not None
            if id(node.left) not in values:
                pending.append(node.left)
                continue
            left = values[id(node.left)]
            if kind == "sum":
                assert node.right is not None
                if id(node.right) not in values:
                    pending.append(node.right)
                    continue
                value = _apply(op.ADD, left, values[id(node.right)], bindings.grid)
            elif kind == "scale":
                factor = _scalar(node.ref, bindings, parameters, scalars)
                value = (
                    factor if factor == (0.0, 0.0) else _apply(op.MUL, left, factor, bindings.grid)
                )
            elif isinstance(left, ArithmeticError):
                value = left
            elif kind == "abs":
                value = left if left[0] >= 0 else (-left[0], -left[1])
            elif kind == "relu":
                value = left if left[0] > 0 else (0.0, 0.0)
            else:
                raise ValueError("unknown expression kind")
        values[key] = value
        pending.pop()
    result = values[id(expr)]
    if isinstance(result, ArithmeticError):
        raise result
    return float(result[0])
