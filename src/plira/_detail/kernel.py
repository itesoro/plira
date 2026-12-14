"""Parametric allocation on intervals with at most one signed sum.

All arrays belong to the caller. The numerical functions only return scalars, so
they can run without Numba's reference counting (_nrt=False). Keep allocations
outside these functions and do not let an array view escape from them.
"""

import math

import numpy as np

from .groups import check_groups, clip_groups, prepare_groups
from .lexicographic import rank_intervals, record
from .numeric import (
    MAX_TICKS,
    accumulate,
    evaluate,
    grid_floor,
    grid_value,
    tolerance,
    variable_bounds,
)
from .sort import sort_indices
from .types import ABS, HARD, INFEASIBLE, INVALID, NUMERICAL, OK, Program, Workspace
from .typing import FloatArray, njit


@njit(cache=True, _nrt=False, inline="always")
def _row_step(p: Program, w: Workspace, row: int, coefficient: int) -> tuple[float, float]:
    """Same discrete lattice for hard bounds and objective breakpoints."""
    numerator, denominator = p.ratios[row]
    return numerator * abs(w.values[coefficient]), denominator


@njit(cache=True, _nrt=False, inline="always")
def _prepare(p: Program, w: Workspace) -> int:
    status = variable_bounds(p, w)
    if status != OK:
        return status
    n = len(p.signs)
    # Transform signed variables, then add a coordinate equal to minus their sum.
    # This leaves one equality with all coefficients +1.
    low = high = low_error = high_error = magnitude = 0.0
    for i in range(n):
        for slot in range(p.starts[i], p.starts[i + 1]):
            slope = w.values[p.linear[slot]]
            w.slopes[slot] = -slope if p.signs[i] < 0 else slope
            w.errors[slot] = 0.0
        if p.signs[i] < 0:
            w.lower[i], w.upper[i] = -w.upper[i], -w.lower[i]
        if p.signs[i]:
            low, low_error = accumulate(low, low_error, -w.upper[i])
            high, high_error = accumulate(high, high_error, -w.lower[i])
            magnitude += max(abs(w.lower[i]), abs(w.upper[i]))
    if not math.isfinite(magnitude) or (p.discrete[n] and magnitude > MAX_TICKS):
        return NUMERICAL
    w.lower[n], w.upper[n] = low + low_error, high + high_error
    for slot in range(p.starts[n], p.starts[n + 1]):
        w.slopes[slot], w.errors[slot] = 0.0, 0.0
    for i in range(n + 1, len(p.units)):
        w.lower[i], w.upper[i] = -np.inf, np.inf
    for j in range(len(p.rows)):
        kind, i, ar, br, wr, raw, slot = p.rows[j]
        if kind != HARD:
            if w.values[int(wr)] < 0:
                return INVALID
            continue
        a, b = w.values[int(ar)], w.values[int(br)]
        if i < 0 or a == 0:
            if b > 0:
                return INFEASIBLE
            continue
        # The row is a*t + b <= 0. For a<0, bound -t instead.
        limit = -b / abs(a)
        if p.discrete[i] and abs(limit) <= MAX_TICKS:
            num, den = _row_step(p, w, j, raw)
            limit = grid_floor(-b, num, den)
            if math.isnan(limit):
                return NUMERICAL
        if a > 0:
            w.upper[i] = min(w.upper[i], limit)
        else:
            w.lower[i] = max(w.lower[i], -limit)
    for i in range(n + 1):
        if w.lower[i] > w.upper[i]:
            gap = w.lower[i] - w.upper[i]
            scale = max(abs(w.lower[i]), abs(w.upper[i]))
            if not math.isfinite(gap) or gap > tolerance(p.discrete[i], scale):
                return INFEASIBLE
            w.lower[i] = w.upper[i]
        if not math.isfinite(w.upper[i] - w.lower[i]):
            return NUMERICAL
    if len(p.units) > n + 1:
        status = prepare_groups(p, w)
        if status != OK:
            return status
    low = high = low_error = high_error = 0.0
    low_scale = high_scale = 0.0
    for i in range(len(p.units)):
        # Count each bounded subtotal once in place of its members.
        if i >= n or (p.signs[i] and p.groups[i] < 0):
            low_scale = max(low_scale, abs(w.lower[i]))
            high_scale = max(high_scale, abs(w.upper[i]))
            low, low_error = accumulate(low, low_error, w.lower[i])
            high, high_error = accumulate(high, high_error, w.upper[i])
    if low + low_error > tolerance(p.discrete[n], low_scale) or high + high_error < -tolerance(
        p.discrete[n], high_scale
    ):
        return INFEASIBLE
    return OK


@njit(cache=True, _nrt=False, inline="always")
def _add_slope(w: Workspace, i: int, delta: float) -> None:
    w.slopes[i], w.errors[i] = accumulate(w.slopes[i], w.errors[i], delta)


@njit(cache=True, _nrt=False, inline="always")
def _replace_slope(w: Workspace, slot: int, before: float, after: float) -> None:
    # Subtract and add separately to avoid rounding away a small successor.
    _add_slope(w, slot, -before)
    _add_slope(w, slot, after)


@njit(cache=True, _nrt=False, inline="always")
def _event(
    w: Workspace, count: int, i: int, slot: int, point: float, before: float, after: float
) -> int:
    if before == after or point >= w.upper[i]:
        return count
    if point <= w.lower[i]:
        _replace_slope(w, slot, before, after)
        return count
    w.slots[count] = slot
    w.owners[count] = i
    w.points[count] = point
    w.before[count] = before
    w.after[count] = after
    return count + 1


@njit(cache=True, _nrt=False, inline="always")
def _events(p: Program, w: Workspace) -> int:
    count = 0
    for j in range(len(p.rows)):
        kind, i, ar, br, wr, raw, slot = p.rows[j]
        if kind == HARD or i < 0:
            continue
        a, b, weight = w.values[int(ar)], w.values[int(br)], w.values[int(wr)]
        if a == 0 or weight == 0 or w.lower[i] == w.upper[i]:
            continue
        scale = abs(a) * weight
        if not math.isfinite(scale) or scale == 0:
            return -1
        z = -b / a
        left = -scale if kind == ABS or a < 0 else 0.0
        right = scale if kind == ABS or a > 0 else 0.0
        if p.discrete[i] and abs(z) <= MAX_TICKS:
            num, den = _row_step(p, w, j, raw)
            target = -b if a > 0 else b
            k = grid_floor(target, num, den)
            if not math.isfinite(k):
                return -1
            if k < w.lower[i]:
                _add_slope(w, slot, right)
                continue
            _add_slope(w, slot, left)
            if k >= w.upper[i]:
                continue
            # Work in the units of the row. The quotient z may round to an integer
            # even if the kink is one representable value to either side of it.
            lo = grid_value(k, num, den)
            hi = grid_value(k + 1.0, num, den)
            if lo == target:
                count = _event(w, count, i, slot, k, left, right)
                continue
            step = hi - lo
            if not math.isfinite(step):
                return -1
            if target - lo < hi - target:
                r = (target - lo) / step
                middle = left * r + right * (1.0 - r)
            else:
                r = (hi - target) / step
                middle = left * (1.0 - r) + right * r
            count = _event(w, count, i, slot, k, left, middle)
            count = _event(w, count, i, slot, k + 1.0, middle, right)
        elif z <= w.lower[i]:
            _add_slope(w, slot, right)
        elif z >= w.upper[i]:
            _add_slope(w, slot, left)
        else:
            _add_slope(w, slot, left)
            # Replace a slope by removing it and adding its successor separately.
            # Rounded differences can otherwise leave a fictitious slope on a flat tail.
            count = _event(w, count, i, slot, z, left, right)
    return count


@njit(cache=True, _nrt=False, inline="always")
def _interval(w: Workspace, count: int, axis: int, end: float, slope: float, changes: int) -> int:
    w.ends[count] = end
    w.coordinates[count] = axis
    if changes:
        # The last update at coincident breakpoints contains the complete vector.
        w.lex[1, count] = changes - 1
    else:
        w.keys[count] = slope
    return count + 1


@njit(cache=True, _nrt=False)
def _intervals(p: Program, w: Workspace, out: FloatArray, events: int) -> int:
    """One breakpoint sweep for either scalar or lexicographic objectives."""
    n = len(p.signs)
    lex = p.levels > 1
    changes = record(w, 0, 0, 0.0) if lex else 0
    count = j = 0
    for i in range(n + 1):
        start = w.lower[i]
        if i < n:
            out[i] = start
        slope = 0.0
        for slot in range(p.starts[i], p.starts[i + 1]):
            slope = w.slopes[slot] + w.errors[slot]
            if not math.isfinite(slope):
                return -1
            if lex:
                changes = record(w, changes, p.priorities[slot], slope)
        while True:
            has_event = j < events and w.owners[w.indices[j]] == i
            end = w.points[int(w.indices[j])] if has_event else w.upper[i]
            if start < 0.0 < end:
                count = _interval(w, count, i, 0.0, slope, changes)
            if start < end:
                count = _interval(w, count, i, end, slope, changes)
            if not has_event:
                break
            while j < events:
                idx = int(w.indices[j])
                if w.owners[idx] != i or w.points[idx] != end:
                    break
                slot = int(w.slots[idx])
                _replace_slope(w, slot, w.before[idx], w.after[idx])
                slope = w.slopes[slot] + w.errors[slot]
                if not math.isfinite(slope):
                    return -1
                if lex:
                    changes = record(w, changes, p.priorities[slot], slope)
                j += 1
            start = end
        if lex:
            # Reset only the priority components touched by this coordinate.
            for slot in range(p.starts[i], p.starts[i + 1]):
                changes = record(w, changes, p.priorities[slot], 0.0)
    if lex:
        rank_intervals(p, w, changes, count)
    return count


@njit(cache=True, _nrt=False, inline="always")
def _linked_intervals(p: Program, w: Workspace, out: FloatArray, count: int) -> int:
    """Solve independent coordinates in order, compacting the rest in place."""
    kept = 0
    previous = -1
    end = 0.0
    for j in range(count):
        i = w.coordinates[j]
        start = end if i == previous else w.lower[i]
        previous = i
        end, cost = w.ends[j], w.keys[j]
        if i < len(p.signs) and not p.signs[i]:
            if cost < 0.0 or (cost == 0.0 and end <= 0.0):
                out[i] = end
            continue
        w.keys[kept], w.ends[kept], w.coordinates[kept] = cost, end, i
        # The sign only breaks ties in favor of moving toward the origin.
        w.widths[kept] = start - end if end <= 0 else end - start
        kept += 1
    return kept


@njit(cache=True, _nrt=False, inline="always")
def _allocate(p: Program, w: Workspace, out: FloatArray, count: int) -> int:
    n = len(p.signs)
    remaining = correction = 0.0
    for i in range(n + 1):
        if i == n or p.signs[i]:
            base = w.lower[n] if i == n else out[i]
            remaining, correction = accumulate(remaining, correction, -base)
    if not math.isfinite(remaining + correction):
        return NUMERICAL
    aux = w.lower[n]
    for j in range(count):
        left = remaining + correction
        if left <= 0:
            break
        idx = int(w.indices[j])
        i = int(w.coordinates[idx])
        start = out[i] if i < n else aux
        end = w.ends[idx]
        # Add endpoints separately. Repeatedly subtracting rounded widths
        # accumulates error when the required sum is much smaller than the terms.
        remaining, correction = accumulate(remaining, correction, start)
        full = left >= abs(w.widths[idx])
        value = end if full else min(end, max(start, remaining + correction))
        if i < n:
            out[i] = value
        else:
            aux = value
        if not full:
            break
        remaining, correction = accumulate(remaining, correction, -end)
    total = error = magnitude = 0.0
    for i in range(n):
        t = out[i]
        if not math.isfinite(t) or t < w.lower[i] or t > w.upper[i]:
            return NUMERICAL
        if p.discrete[i] and t != np.rint(t):
            return NUMERICAL
        if p.signs[i]:
            total, error = accumulate(total, error, -t)
            magnitude = max(magnitude, abs(t))
            if p.signs[i] < 0:
                t = -t
        out[i] = 0.0 if t == 0.0 else t
    aux = total + error
    if not math.isfinite(aux):
        return NUMERICAL
    # The shared sum may lose a few ulps for continuous variables only.
    tol = tolerance(p.discrete[n], max(magnitude, abs(aux)))
    if not w.lower[n] - tol <= aux <= w.upper[n] + tol:
        return NUMERICAL
    if len(p.units) > n + 1:
        return check_groups(p, w, out)
    return OK


@njit(cache=True, _nrt=False, inline="always")
def _solve(p: Program, args: FloatArray, out: FloatArray, w: Workspace) -> int:
    code = evaluate(p, args, w)
    if code != OK:
        return code
    code = _prepare(p, w)
    if code != OK:
        return code
    events = _events(p, w)
    if events < 0:
        return NUMERICAL
    sort_indices(w, events, True)
    count = _intervals(p, w, out, events)
    if count < 0:
        return NUMERICAL
    count = _linked_intervals(p, w, out, count)
    sort_indices(w, count, False)
    if len(p.units) > len(p.signs) + 1:
        count = clip_groups(p, w, out, count)
    return _allocate(p, w, out, count)


@njit(cache=True, _nrt=False, nogil=True)
def solve_into(p: Program, args: FloatArray, out: FloatArray, w: Workspace) -> int:
    """Fill the solver's private output buffer in model units on success."""
    code = _solve(p, args, out, w)
    if code != OK:
        return code
    for i in range(len(p.signs)):
        if p.discrete[i]:
            out[i] = grid_value(out[i], p.scales[i, 0], p.scales[i, 1])
            if not math.isfinite(out[i]):
                return NUMERICAL
    return OK
