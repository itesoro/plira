from collections.abc import Callable
from numbers import Real
from typing import Any, Literal, Protocol, TypeAlias, TypeVar

import numpy as np
from numba import njit as _njit
from numba.extending import register_jitable as _register_jitable
from numpy.typing import NDArray


class NumPyReal(Protocol):
    @property
    def dtype(self) -> np.dtype[np.integer[Any] | np.floating[Any]]: ...
    @property
    def ndim(self) -> Literal[0]: ...


Number: TypeAlias = float | Real | NumPyReal

IntArray: TypeAlias = NDArray[np.int64]
FloatArray: TypeAlias = NDArray[np.float64]
BoolArray: TypeAlias = NDArray[np.bool_]


# Numba does not publish typing information. Both decorators preserve each
# function's calling convention, including when JIT compilation is disabled.
F = TypeVar("F", bound=Callable[..., object])


class _PreserveSignature(Protocol):
    def __call__(self, func: F, /) -> F: ...


njit: Callable[..., _PreserveSignature] = _njit
register_jitable: _PreserveSignature = _register_jitable
