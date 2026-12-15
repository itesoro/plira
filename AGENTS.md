# Agent instructions

The [API reference](docs/api-reference.md) defines the public contract.
Change it only at a maintainer's explicit request.
Report contract gaps before treating unspecified behavior as a public guarantee.
Follow the [Review guidelines](docs/review-guidelines.md) when proposing or reviewing changes.

## Tests

Test only through the public API, covering all testable guarantees and every branch reachable through it.
Each test failure must show how the implementation violates the public contract or a reasonable user expectation.

Run the suite with JIT enabled and measure branch coverage with `NUMBA_DISABLE_JIT=1`.
Investigate uncovered branches and explain remaining gaps.

## Pull requests

At each step, have a new subagent conduct a private cold review using the Review guidelines.
Give it the task requirements and target without chat history, implementation hints or prior findings.

1. Before each commit, review the full local change, including new files.
2. After pushing, review the full diff via the PR URL.
   Repeat if the target branch, merge base or head changes.

Require `No findings.` at both steps.
Verify findings, fix confirmed issues and restart at step 1 after any edit.

Before handoff, confirm the PR is out of draft, all required checks pass on the reviewed head and GitHub reports it ready to merge.
Merge only on explicit request.
