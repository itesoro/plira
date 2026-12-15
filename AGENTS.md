# Agent instructions

[API reference](docs/api-reference.md) defines the public contract.
Do not change it without an explicit request from a maintainer.
Apply the [Review guidelines](docs/review-guidelines.md) when proposing or reviewing changes.

Test only through the public API.
Every test failure must identify a violation of the contract by the implementation.
Report gaps in the contract before turning an unspecified behavior into a requirement.
Cover every testable guarantee and every implementation branch reachable through the public API.
Investigate uncovered branches and explain any remaining gaps.

Run the suite with JIT enabled and measure branch coverage with `NUMBA_DISABLE_JIT=1`.
