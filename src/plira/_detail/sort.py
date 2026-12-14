"""Stable, allocation-free indirect bottom-up mergesort, including on adversarial inputs."""

from .types import Workspace
from .typing import njit


@njit(cache=True, _nrt=False, inline="always")
def _before(w: Workspace, a: int, b: int, events: bool) -> bool:
    if events:
        if w.owners[a] != w.owners[b]:
            return bool(w.owners[a] < w.owners[b])
        return bool(w.points[a] < w.points[b])
    if w.keys[a] != w.keys[b]:
        return bool(w.keys[a] < w.keys[b])
    # At equal cost consume intervals toward zero before intervals away from it.
    return bool(w.widths[a] < 0.0 and w.widths[b] > 0.0)


@njit(cache=True, _nrt=False)
def sort_indices(w: Workspace, n: int, events: bool) -> None:
    src = w.indices
    dst = w.scratch
    ordered = True
    for i in range(n):
        src[i] = i
        if i and _before(w, i, i - 1, events):
            ordered = False
    if ordered:
        return
    width = 1
    while width < n:
        for start in range(0, n, 2 * width):
            mid = min(n, start + width)
            end = min(n, mid + width)
            a, b = start, mid
            for k in range(start, end):
                if a < mid and (b == end or not _before(w, src[b], src[a], events)):
                    dst[k] = src[a]
                    a += 1
                else:
                    dst[k] = src[b]
                    b += 1
        src, dst = dst, src
        width *= 2
    for i in range(n):
        w.indices[i] = src[i]
