# Algorithm

PLiRA sorts intervals by the cost of one additional unit.
The [structure check](api-reference.md#supported-models) ensures that a single ordering suffices once the lower and upper bounds of each group have been applied.

## What the compiler checks

Let `qᵢ = xᵢ` for a continuous variable and `qᵢ = xᵢ / stepᵢ` for a discrete variable.
An integer variable has step 1.
After substitution of the fixed parameters, each objective must be a sum of costs on individual coordinates and a cost on one shared sum, such as `x + y - z`.

```text
minimize lexicographically   F_1, F_2, …, F_P
F_j = Σ f_ij(qᵢ) + g_j(z)
z  = Σ sᵢ qᵢ,   sᵢ ∈ {-1, 0, 1}

lᵢ ≤ qᵢ ≤ uᵢ
L  ≤ z ≤ U
L_G ≤ Σ_{i ∈ G} sᵢ qᵢ ≤ U_G
```

All functions `f` and `g` are convex and piecewise linear.
Linear terms can be distributed across the individual costs.
Groups `G` are disjoint, can have any size and contain only coordinates with nonzero `sᵢ`.
A group subtotal may have hard bounds.
Each kink in an objective must depend on one coordinate or on the full sum `z`.

Each call to `compile` substitutes its fixed inputs into a fresh expression graph.
Constant folding and evaluation at solve time use the same scalar operations.
A zero multiplier eliminates a term and a unit multiplier preserves its operand.
The compiler combines repeated coefficients for each variable in a constraint or the argument of `abs` or `relu`.
It can remove variables with both bounds fixed at zero from the rows while retaining them in the result.
It discards unused scalar operations.

For a robust inequality `b + Σ aᵢ xᵢ ≤ 0`, each nonnegative `xᵢ` becomes `αᵢ xᵢ` with an independent `0 ≤ αᵢ ≤ 1`.
The maximum occurs at `αᵢ = 1` for positive coefficients and `αᵢ = 0` for negative ones.
The resulting inequality is `b + Σ max(aᵢ, 0) xᵢ ≤ 0`.
An equality is processed in both directions.
For example, bounding `x + y - w` above and below under all independent scalings gives an upper bound on `x + y` and an upper bound on `w`.

After these transformations the compiler takes a row with the most variables as the candidate shared sum.
All its nonzero coefficients must have equal magnitude after scaling by the grid steps.
The first participating coordinate gets a positive sign.
Every other multivariable row must match this direction up to a common scalar factor or bound a valid group subtotal.
The factor may depend on parameters, change sign or become zero.
The coupled coordinates must be either all continuous or all discrete.
The compiler recognizes common factors by expression structure, so algebraically equivalent expressions may need to be factored explicitly.

## Reduction to one equality

Each independent coordinate with `sᵢ = 0` can be optimized separately.
For the remaining coordinates set `tᵢ = sᵢ qᵢ` and add the auxiliary coordinate `t_* = -z`.
Reflecting the bounds and costs of the negative coordinates leaves one equality.

```text
Σ tᵢ + t_* = 0
```

The auxiliary coordinate has costs `gⱼ(-t_*)` and bounds intersected with the range of attainable sums.
Each one-dimensional condition tightens the bounds of a coordinate or a group.
Round discrete bounds inward.
Intersect each group's range with the sum of its members' ranges.
When checking whether zero is attainable, count each group once in place of its members.
An empty interval, a positive sum of lower bounds or a negative sum of upper bounds proves infeasibility.

## Marginal costs

On a continuous axis, each kink changes the slope once.
On a discrete axis, the cost of one step is `f(k+1) - f(k)`.
For a kink at `k + r` with `0 ≤ r < 1` and slopes `a` and `b` on either side, the crossing step costs `r*a + (1-r)*b`.
Earlier steps cost `a` and later steps cost `b` for this term.
Each kink therefore needs at most two events, regardless of the interval length.

Sort events by coordinate and location.
One pass constructs intervals of constant marginal cost for all objectives.
Apply all changes at the same location before starting the next interval.
With multiple objectives the cost is a vector of slopes ordered lexicographically.
Convexity of each component makes these costs nondecreasing along a coordinate.
Split an interval that crosses zero to break equal-cost ties in favor of moving toward zero, then preserve the original order.

## Lexicographic ordering

A single objective uses the slope as its sort key.
With multiple objectives, only the order of the vectors and their position relative to the zero vector matter.
Storing individual component changes avoids a dense matrix of intervals by priorities.

1. At the start of a coordinate, record its initial slopes for the priorities it uses.
   At each kink, record the components that change.
   Set those components to zero at the end of the coordinate.
   Each interval refers to the most recent preceding update.
2. Sort the scalar values in the updates, including zero, and give equal values the same integer rank.
3. Pair adjacent priority blocks.
   At each update, track the current ranks of both halves of the affected pair.
   An absent right half takes the rank of the zero block.
4. Sort the pairs with two stable counting sorts, first by the right rank and then by the left.
   Replace pairs by ranks and repeat until only one block remains.

Each pair rank preserves the lexicographic order of its two halves.
By induction the final ranks order the entire vectors.
Subtracting the rank of the zero vector makes the sign of an independent coordinate's marginal cost available directly.
One update affects just one block at each merge level.

## Allocation and optimality

For an independent coordinate, take every interval of negative cost and choose the point nearest zero on any flat minimum.
For the coupled coordinates, start at their lower bounds and sort all intervals by marginal cost.

At a fixed group subtotal, taking the cheapest intervals within the group is optimal.
Any more expensive allocation can exchange some volume for the same amount of cheaper available volume without changing the subtotal.
Since marginal costs are nondecreasing along each coordinate, filling proceeds from the lower bound without gaps.

The global ordering already puts each group's intervals in the required order.
For every group, take the mandatory prefix up to its lower bound and discard capacity beyond its upper bound.
Trim boundary intervals as needed.
Disjointness lets a single pass process all groups.

Allocate the remaining volume needed to reach the total of zero in the same order, filling the last interval only as far as necessary.
The same exchange argument proves optimality for the full sum.
An exchange between distinct cost vectors improves the first differing objective while preserving every earlier one.
In the discrete case, all interval lengths and the remaining volume are integers, so the last allocation is integral too.
This argument assumes exact arithmetic.
The [numerical limits](api-reference.md#numerical-limits) describe the effects of float64.

## Cost of one solve

Let `n` count variables, `k` count `abs` and `relu` terms and `h` count hard rows after splitting equalities.
Let `P` count priorities, `S` count stored coordinate–priority pairs and `p` count inputs and scalar operations.
Each coordinate needs at least one pair.
Extra pairs are needed only at priorities with a linear term or a kink on that coordinate.

- Evaluating scalar expressions and tightening bounds takes `O(p + n + h + k + S)` time.
- There are at most `2k` events and `2(n + 1 + k)` intervals including splits at zero.
- For multiple priorities, at most `1 + 2S + 2k` updates are recorded.
  Their scalar values are sorted once.
  Merging the priority blocks takes `O((S + k) log P + P)` time across all levels.
- Stable merge sort orders events, scalar values and intervals.
  Applying group bounds and allocating volume take linear time.

With `N = n + h + k + S + P` the worst-case cost is **`O(p + N log N)` time and `O(p + N)` space**.
The number of grid points does not affect the iteration count.
The Numba kernel reuses preallocated arrays.
Each solution retains its own parameter and variable values.

These bounds cover one warmed-up solve.
Preparing all variants and checking expanded expressions in Python have separate costs.
The [inventory example](../examples/inventory.py) takes two forecasts per store and one stock level.
A model with a separate input for every pair of stores would already take quadratic time to read those inputs.
