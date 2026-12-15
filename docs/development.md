# Development

[API reference](api-reference.md) defines the public contract.
Use the [Review guidelines](review-guidelines.md) to check a proposed change.

## Verify a checkout

Use a virtual environment with Python 3.10 or later.
Run these commands from the repository root.

```sh
python -m pip install -e '.[test]'
python -m pytest -q
NUMBA_DISABLE_JIT=1 python -m coverage run --branch --source=plira -m pytest -q
python -m coverage report -m --precision=2
python -m mypy --strict src/plira tests/test_typing.py
```

The first run exercises the compiled solver.
The second runs the same code in Python so coverage.py can observe the paths taken.
[Numba's coverage integration](https://numba.readthedocs.io/en/stable/user/code_coverage.html) reports compilation events, which cannot tell you which branches ran.
Use a fresh `NUMBA_CACHE_DIR` when changing imported functions or enabling `NUMBA_BOUNDSCHECK=1`.

## Test public behavior

The tests use the public package and the examples in the [API reference](api-reference.md).
When the contract leaves a choice open, make clear why users would reasonably expect the behavior a test requires.
When several allocations are optimal, compare feasibility and costs at every priority.
Check the allocation itself when the contract determines it, including the all-zero optimum.

For small grids, enumerate candidate allocations and evaluate the costs directly.
Continuous tests use vertex enumeration and independent linear programs.
SciPy is needed only for the reference programs.

Inspect uncovered branches. For example, a guard against an invalid operation code is unreachable through a well-formed model.
Keep checks for internal corruption without constructing invalid private objects in tests.
If a user can trigger a branch, test the relevant guarantee or reasonable user expectation through the public API.

## Distribution

See [Releases](releases.md) for publishing and verifying a version.
