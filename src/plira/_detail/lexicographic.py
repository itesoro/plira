"""Lexicographic marginal costs represented by sparse changes, with linear storage."""

from .sort import sort_indices
from .types import Program, Workspace
from .typing import IntArray, njit


@njit(cache=True, _nrt=False, inline="always")
def record(w: Workspace, j: int, priority: int, value: float) -> int:
    w.lex[0, j] = priority
    w.keys[j] = value
    w.widths[j] = 0.0  # equal keys stay tied when sorting scalar changes
    return j + 1


@njit(cache=True, _nrt=False)
def _counting_pass(
    keys: IntArray, src: IntArray, dst: IntArray, counts: IntArray, n: int, ranks: int
) -> None:
    """Stable linear-time pass on a dense rank in [0, ranks)."""
    for k in range(ranks):
        counts[k] = 0
    for j in range(n):
        counts[keys[j]] += 1
    start = 0
    for k in range(ranks):
        length = counts[k]
        counts[k] = start
        start += length
    for j in range(n):
        index = src[j]
        key = keys[index]
        dst[counts[key]] = index
        counts[key] += 1


@njit(cache=True, _nrt=False)
def rank_intervals(p: Program, w: Workspace, n: int, intervals: int) -> None:
    """Replace each interval's vector of slopes by its order rank relative to zero."""
    sort_indices(w, n, False)
    level, last_change, rank, left, right, state, counts = w.lex
    r = 0
    for j in range(n):
        i = w.indices[j]
        if j and w.keys[i] != w.keys[w.indices[j - 1]]:
            r += 1
        rank[i] = r
    # Merge adjacent blocks of priorities. At each change, produce just one
    # pair of ranks. Unchanged blocks have no records at that time.
    levels = p.levels
    while levels > 1:
        zero = rank[0]
        for k in range(levels):
            state[k] = zero
        for j in range(n):
            k = level[j]
            state[k] = rank[j]
            k -= k % 2
            left[j] = state[k]
            right[j] = state[k + 1] if k + 1 < levels else zero
            level[j] = k // 2
        _counting_pass(right, w.indices, w.scratch, counts, n, r + 1)
        _counting_pass(left, w.scratch, w.indices, counts, n, r + 1)
        r = 0
        for j in range(n):
            i = w.indices[j]
            if j:
                prev = w.indices[j - 1]
                if left[i] != left[prev] or right[i] != right[prev]:
                    r += 1
            rank[i] = r
        levels = (levels + 1) // 2
    for j in range(intervals):
        w.keys[j] = rank[last_change[j]] - rank[0]
