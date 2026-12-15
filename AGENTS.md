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

## Pull requests

For each cold review, start a new subagent with no conversation history.
Give it the task requirements and review target, omitting implementation hints and earlier findings.
Ask it to apply the Review guidelines and report privately.

1. Before each commit, obtain a cold review of the complete local change, including new files.
2. After pushing, give a different cold reviewer the PR URL to review the full published diff.
   Repeat this review if the target branch, merge base or head commit changes.

Require `No findings.` at both steps.
Verify findings, fix confirmed issues and restart at step 1 after any edit.

Hand off the PR only when it is out of draft, all required checks pass on the reviewed head and GitHub shows it is ready to merge.
Merge only on explicit request.
