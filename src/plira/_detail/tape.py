"""Scalar operations shared by symbolic model construction and specialization."""

import math
from collections.abc import Iterator
from contextlib import contextmanager
from numbers import Integral, Real

from . import types as op
from .numeric import scalar_op
from .typing import Number


def number(x: Number) -> float:
    if isinstance(x, bool) or not isinstance(x, Real):
        raise TypeError("expected a real scalar")
    try:
        value = float(x)
    except OverflowError as error:
        raise ValueError("constant outside float64 range") from error
    if not math.isfinite(value):
        raise ValueError("constants must be finite")
    if abs(value) >= 2**53 and isinstance(x, Integral) and int(value) != int(x):
        raise ValueError("constant loses integer precision in float64")
    return value


class Tape:
    """Intern parameter-only operations. References 0 and 1 are the matching constants."""

    def __init__(self, grid: tuple[float, float] = (0.0, 0.0)) -> None:
        self.grid = grid
        self.ops: list[tuple[int, int, int]] = []
        self.values: list[float] = []
        self.tails: list[float] = []
        self._indices: dict[tuple[int, int, int, float, float], int] = {}
        self.const(0.0)
        self.const(1.0)

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Discard newly interned operations if a model edit fails."""
        start = len(self.ops)
        try:
            yield
        except BaseException:
            # put() inserts one key per operation, in reference order.
            while len(self._indices) > start:
                self._indices.popitem()
            del self.ops[start:]
            del self.values[start:]
            del self.tails[start:]
            raise

    def put(self, kind: int, a: int, b: int = 0, *, value: float = 0.0, tail: float = 0.0) -> int:
        key = (kind, a, b, value, tail)
        if key not in self._indices:
            self._indices[key] = len(self.ops)
            self.ops.append((kind, a, b))
            self.values.append(value)
            self.tails.append(tail)
        return self._indices[key]

    def const(self, value: Number, tail: float = 0.0) -> int:
        return self.put(op.CONSTANT, 0, value=number(value), tail=tail)

    def fixed(self, ref: int) -> bool:
        return self.ops[ref][0] == op.CONSTANT

    def apply(self, kind: int, a: int, b: int = 0) -> int:
        """Fold numeric operations and simplify the remaining symbolic graph."""
        if self.fixed(a) and self.fixed(b):
            status, value, tail = scalar_op(
                kind, self.values[a], self.tails[a], self.values[b], self.tails[b], *self.grid
            )
            if status == op.OK:
                return self.const(value, tail)
            if status == op.INVALID:
                # A disabled branch may still disappear before the graph is pruned.
                return self.put(kind, a, b)
            raise ValueError("constant arithmetic overflow or underflow in float64")

        if kind == op.NEG and self.ops[a][0] == op.NEG:
            return self.ops[a][1]
        if kind == op.ADD:
            if a == 0 or b == 0:
                return a or b
            if self.ops[a] == (op.NEG, b, 0) or self.ops[b] == (op.NEG, a, 0):
                return 0
        if kind == op.MUL:
            if a == 0 or b == 0:
                return 0
            if a == 1:
                return b
            if self.fixed(a) and self.values[a] == -1 and self.tails[a] == 0:
                return self.apply(op.NEG, b)
        if kind in (op.MUL, op.DIV):
            if b == 1:
                return a
            if self.fixed(b) and self.values[b] == -1 and self.tails[b] == 0:
                return self.apply(op.NEG, a)
        if kind in (op.ADD, op.MUL):
            a, b = min(a, b), max(a, b)
        return self.put(kind, a, b)
