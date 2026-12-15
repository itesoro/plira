"""Array layouts shared by the compiler and the numerical kernels."""

from typing import Final, NamedTuple

import numpy as np
from numpy.typing import NDArray

from .typing import register_jitable

OK: Final = 0
INVALID: Final = 1
INFEASIBLE: Final = 2
UNSUPPORTED: Final = 3
NUMERICAL: Final = 4

CONSTANT, INPUT, ADD, MUL, NEG, DIV, POS = range(7)
HARD, HINGE, ABS = range(3)


class UnsupportedModel(ValueError):
    """
    The model falls outside the class of problems PLiRA can solve.

    `Model.compile` raises this subclass of `ValueError` after simplifying
    the model with the fixed inputs. Reformulate the problem or bind
    additional inputs before compiling.
    """


class SolveError(ArithmeticError):
    """
    A solve failed without returning a point.

    Catch this subclass of `ArithmeticError` to distinguish a failed solve
    from an invalid Python call. Previously returned solutions remain
    valid after a failure.

    Attributes
    ----------
    status : int
        Compare with the named status codes exported by `plira`.

    Notes
    -----
    - `pla.INVALID` indicates a nonfinite input, negative penalty weight,
      or zero divisor in an active term.
    - `pla.INFEASIBLE` means no point satisfies all bounds, grids and
      constraints for the supplied inputs.
    - `pla.NUMERICAL` means the numeric range or accuracy prevented a
      reliable result.
    - `pla.UNSUPPORTED` is reserved. A structural rejection at compile
      time raises `pla.UnsupportedModel`.

    Each stepped variable's bounds in ticks must fit within
    `[-2**50, 2**50]`. For variables in a shared sum, the sum
    of their maximum absolute tick bounds must also fit. Rounding
    can affect values very close to a boundary or a tie.
    """

    def __init__(self, status: int, detail: str = "") -> None:
        self.status = status
        messages = {
            INVALID: "nonfinite parameter, negative penalty weight, or required division by zero",
            INFEASIBLE: "infeasible constraints",
            UNSUPPORTED: "unsupported structure",
            NUMERICAL: "unsafe numerical range or accuracy",
        }
        message = messages.get(status, "unknown solver status")
        super().__init__(f"{message} ({detail})" if detail else message)


class Program(NamedTuple):
    """Read-only arrays used by the numerical kernels."""

    # Scalar expressions, evaluated once per input vector.
    ops: NDArray[np.int64]
    constants: NDArray[np.float64]  # Rounded values and compensation terms for folded sums.
    nparams: int
    grid_num: float
    grid_den: float
    # Per-variable arrays. A zero sign identifies an independent coordinate.
    bounds: NDArray[np.int64]
    linear: NDArray[np.int64]
    signs: NDArray[np.int64]
    # Variables, minus the shared sum, then any additional bounded subtotals.
    units: NDArray[np.float64]
    discrete: NDArray[np.bool_]
    scales: NDArray[np.float64]
    # Each row is (kind, axis, coefficient, offset, weight, grid factor, slope slot).
    # Scalar fields index ops. Only stepped rows need ratios.
    rows: NDArray[np.int64]
    ratios: NDArray[np.float64]
    nhinges: int
    # Every linked variable can also belong to one disjoint subtotal.
    groups: NDArray[np.int64]
    # Sparse list of objective components per coordinate, including the shared sum.
    starts: NDArray[np.int64]
    priorities: NDArray[np.int64]
    levels: int


class Workspace(NamedTuple):
    """Reusable scratch space owned by one solver."""

    values: NDArray[np.float64]
    tails: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    slopes: NDArray[np.float64]
    errors: NDArray[np.float64]
    # Events and intervals each have their own payload. Permutations reuse two buffers.
    keys: NDArray[np.float64]
    widths: NDArray[np.float64]
    ends: NDArray[np.float64]
    coordinates: NDArray[np.int64]
    points: NDArray[np.float64]
    before: NDArray[np.float64]
    after: NDArray[np.float64]
    owners: NDArray[np.int64]
    indices: NDArray[np.int64]
    scratch: NDArray[np.int64]
    slots: NDArray[np.int64]
    lex: NDArray[np.int64]
    subtotals: NDArray[np.float64]


@register_jitable
def buffer_size(program: Program) -> int:
    # At most two events per kink and one split at zero per coordinate.
    # Multiple priorities also need initial/final changes and a zero sentinel.
    return 2*(len(program.linear)+program.nhinges) + int(program.levels > 1)


def workspace(program: Program) -> Workspace:
    """Allocate scratch space once for all solves on this program."""
    n = len(program.signs)
    size = buffer_size(program)
    axes = len(program.units)
    return Workspace(
        np.empty(len(program.ops)),
        np.empty(len(program.ops)),
        np.empty(axes),
        np.empty(axes),
        np.empty(len(program.linear)),
        np.empty(len(program.linear)),
        np.empty(size),
        np.empty(size),
        np.empty(size),
        np.empty(size, dtype=np.int64),
        np.empty(size),
        np.empty(size),
        np.empty(size),
        np.empty(size, dtype=np.int64),
        np.empty(size, dtype=np.int64),
        np.empty(size, dtype=np.int64),
        np.empty(2 * program.nhinges, dtype=np.int64),
        np.empty((7, max(size, program.levels)) if program.levels > 1 else (0, 0), dtype=np.int64),
        np.empty((5, axes - n - 1)),
    )
