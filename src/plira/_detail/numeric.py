"""Bounds and scalar arithmetic for compilation and solving."""

import math
from numbers import Integral, Real

import numpy as np

from .types import (
    ADD,
    CONSTANT,
    DIV,
    INFEASIBLE,
    INPUT,
    INVALID,
    MUL,
    NEG,
    NUMERICAL,
    OK,
    POS,
    Program,
    Workspace,
)
from .typing import FloatArray, Number, njit, register_jitable

# Reserve headroom for a subtraction of endpoints and for the shared sum.
MAX_TICKS = 2.0**50


def parameter_value(name: str, value: Number) -> float:
    """Validate Python inputs identically at compile time and solve time."""
    if not isinstance(value, Real):
        raise TypeError(f"parameter {name!r} must be a real scalar")
    if isinstance(value, Integral) and abs(int(value)) > 2**53:
        raise ValueError(f"parameter {name!r} outside consecutive float64 integer range")
    return float(value)


@njit(cache=True, _nrt=False, inline="always")
def tolerance(discrete: bool, magnitude: float) -> float:
    # The scale is that of the summed terms, including when their sum is near zero.
    return 0.0 if discrete else 8 * float(np.finfo(np.float64).eps) * magnitude


@register_jitable
def grid_value(q: float, numerator: float, denominator: float) -> float:
    return q * numerator / denominator


@njit(cache=True, _nrt=False, inline="always")
def grid_floor(x: float, numerator: float, denominator: float) -> float:
    # Work in model units for the final comparison. A quotient near a whole step
    # can round in either direction. A fixed epsilon would admit the previous float.
    estimate = x / (numerator / denominator)
    if not math.isfinite(estimate) or abs(estimate) > MAX_TICKS:
        return np.nan
    q = np.floor(estimate)
    if grid_value(q, numerator, denominator) > x:
        q -= 1.0
    elif grid_value(q + 1.0, numerator, denominator) <= x:
        q += 1.0
    if not grid_value(q, numerator, denominator) <= x < grid_value(q + 1.0, numerator, denominator):
        return np.nan
    return float(q)


@njit(cache=True, _nrt=False, inline="always")
def variable_bounds(p: Program, w: Workspace) -> int:
    for i in range(len(p.signs)):
        low = w.values[int(p.bounds[i, 0])]
        high = w.values[int(p.bounds[i, 1])]
        if p.discrete[i]:
            a, b = p.scales[i, 0], p.scales[i, 1]
            low = -grid_floor(-low, a, b)
            high = grid_floor(high, a, b)
            if not math.isfinite(low) or not math.isfinite(high):
                return NUMERICAL
        if low > high:
            if low - high > tolerance(p.discrete[i], max(abs(low), abs(high))):
                return INFEASIBLE
            low = high
        if not math.isfinite(high - low):
            return NUMERICAL
        w.lower[i], w.upper[i] = low, high
    return OK


@register_jitable
def accumulate(total: float, correction: float, x: float) -> tuple[float, float]:
    # Compensated summation for marginal costs with either sign.
    s = total + x
    if abs(total) >= abs(x):
        correction += (total - s) + x
    else:
        correction += (x - s) + total
    return s, correction


@register_jitable
def add_values(
    x: float, ex: float, y: float, ey: float, num: float, den: float
) -> tuple[float, float]:
    # When both inputs round-trip on the model's grid, add their integer
    # indices. In particular 0.12 - 0.07 denotes exactly 50 ticks of 0.001.
    if num and ex == 0.0 and ey == 0.0:
        ix = np.rint(x / (num / den))
        iy = np.rint(y / (num / den))
        if (
            abs(ix) <= MAX_TICKS
            and abs(iy) <= MAX_TICKS
            and grid_value(ix, num, den) == x
            and grid_value(iy, num, den) == y
        ):
            return grid_value(ix + iy, num, den), 0.0
    total, err = accumulate(x, ex + ey, y)
    return accumulate(total, 0.0, err)


@register_jitable
def scalar_op(
    kind: int, x: float, ex: float, y: float, ey: float, num: float, den: float
) -> tuple[int, float, float]:
    """Use one arithmetic path for constant folding and the compiled program.

    ex and ey hold rounding errors from earlier sums. Preserve them across
    signs, identity operations and the positive branch of a hinge.
    """
    tail = 0.0
    if kind == ADD:
        value, tail = add_values(x, ex, y, ey, num, den)
    elif kind == NEG:
        value, tail = -x, -ex
    elif kind == POS:
        value, tail = (x, ex) if x > 0 else (0.0, 0.0)
    elif kind == MUL or kind == DIV:
        if kind == DIV and y == 0.0:
            return INVALID, 0.0, 0.0
        if x == 0.0 or y == 0.0:
            return OK, 0.0, 0.0
        if abs(y) == 1.0 and ey == 0.0:
            value, tail = y * x, y * ex
        elif kind == MUL and abs(x) == 1.0 and ex == 0.0:
            value, tail = x * y, x * ey
        else:
            value = x * y if kind == MUL else x / y
            if value == 0.0:
                return NUMERICAL, 0.0, 0.0
    else:
        return INVALID, 0.0, 0.0
    if not math.isfinite(value) or not math.isfinite(tail):
        return NUMERICAL, 0.0, 0.0
    return OK, value, tail


@njit(cache=True, _nrt=False, inline="always")
def evaluate(p: Program, args: FloatArray, w: Workspace) -> int:
    if args.size != p.nparams:
        return INVALID
    for v in args:
        if not math.isfinite(v):
            return INVALID
    for i in range(len(p.ops)):
        kind, a, b = p.ops[i, 0], int(p.ops[i, 1]), int(p.ops[i, 2])
        if kind == CONSTANT:
            value, tail = p.constants[i, 0], p.constants[i, 1]
        elif kind == INPUT:
            value, tail = args[a], 0.0
        else:
            status, value, tail = scalar_op(
                kind, w.values[a], w.tails[a], w.values[b], w.tails[b], p.grid_num, p.grid_den
            )
            if status != OK:
                return status
        w.values[i] = value
        w.tails[i] = tail
    return OK
