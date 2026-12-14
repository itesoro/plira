"""Bounds on disjoint subtotals of the shared coordinate, in transformed units."""

import math

from .numeric import accumulate, tolerance
from .types import INFEASIBLE, NUMERICAL, OK, Program, Workspace
from .typing import FloatArray, njit


@njit(cache=True, _nrt=False)
def prepare_groups(p: Program, w: Workspace) -> int:
    """Intersect each subtotal with its attainable range and initialize its cursor."""
    n = len(p.signs)
    s = w.subtotals
    for g in range(len(p.units) - n - 1):
        for k in range(5):
            s[k, g] = 0.0
    for i in range(n):
        g = p.groups[i]
        if g >= 0:
            s[0, g], s[1, g] = accumulate(s[0, g], s[1, g], w.lower[i])
            s[2, g], s[3, g] = accumulate(s[2, g], s[3, g], w.upper[i])
            s[4, g] = max(s[4, g], abs(w.lower[i]), abs(w.upper[i]))
    for g in range(len(p.units) - n - 1):
        axis = n + 1 + g
        low = max(w.lower[axis], s[0, g] + s[1, g])
        high = min(w.upper[axis], s[2, g] + s[3, g])
        if not math.isfinite(low) or not math.isfinite(high):
            return INFEASIBLE
        if low > high + tolerance(p.discrete[n], s[4, g]):
            return INFEASIBLE
        w.lower[axis], w.upper[axis] = min(low, high), high
    return OK


@njit(cache=True, _nrt=False)
def clip_groups(p: Program, w: Workspace, out: FloatArray, count: int) -> int:
    """Take mandatory prefixes and retain only the optional marginal intervals."""
    n = len(p.signs)
    s = w.subtotals
    # Slopes are dead after sorting. Use one position per variable to track
    # the exact start of its next interval, including fully discarded ones.
    for i in range(n):
        w.slopes[i] = w.lower[i]
    kept = 0
    for j in range(count):
        idx = int(w.indices[j])
        i = int(w.coordinates[idx])
        g = p.groups[i] if i < n else -1
        if g >= 0:
            axis = n + 1 + g
            start, end = w.slopes[i], w.ends[idx]
            w.slopes[i] = end
            total, error = accumulate(s[0, g], s[1, g], -start)
            lower = (w.lower[axis] - total) - error
            upper = (w.upper[axis] - total) - error
            s[0, g], s[1, g] = accumulate(total, error, end)
            # Below the lower bound the cheapest increments are mandatory.
            # Above the upper bound no further increments may be used.
            if lower > start:
                out[i] = min(lower, end)
            start, end = max(start, lower), min(end, upper)
            if start >= end:
                continue
            w.ends[idx] = end
            w.widths[idx] = end - start
        w.indices[kept] = idx
        kept += 1
    return kept


@njit(cache=True, _nrt=False)
def check_groups(p: Program, w: Workspace, out: FloatArray) -> int:
    n = len(p.signs)
    s = w.subtotals
    for g in range(len(p.units) - n - 1):
        s[0, g] = s[1, g] = s[4, g] = 0.0
    for i in range(n):
        g = p.groups[i]
        if g >= 0:
            value = out[i] * p.signs[i]
            s[0, g], s[1, g] = accumulate(s[0, g], s[1, g], value)
            s[4, g] = max(s[4, g], abs(value))
    for g in range(len(p.units) - n - 1):
        axis = n + 1 + g
        value = s[0, g] + s[1, g]
        tol = tolerance(p.discrete[n], max(s[4, g], abs(value)))
        if not w.lower[axis] - tol <= value <= w.upper[axis] + tol:
            return NUMERICAL
    return OK
