# Review guidelines

The [API reference](api-reference.md) defines the public contract.
For each finding, cite the affected lines and show a concrete counterexample or other evidence.
If you find no issues, report `No findings.`
List any gaps in verification separately.

## Consistency

- Can you find a supported use case that requires a user to rely on unspecified behavior?
- Can you find a sequence of public API calls for which PLiRA breaks a guarantee, including after a failed call?
- Can you find a case where the contract allows several behaviors and PLiRA’s choice conflicts with what users would reasonably expect?
- Can you find a test that a conforming implementation could fail?
- Can you find a testable guarantee that a plausible implementation could violate while passing the entire suite?
- Can you find a test that bypasses the public API or relies on an implementation detail?
- Can you find a branch reachable through the public API that no test exercises?

For example, when the contract allows several optimal allocations, a test that accepts only one of them rejects valid implementations.
See [Test the contract](development.md#test-the-contract) for ways to check the result.

## Changes

Compare the proposed revision with the last accepted revision.
Apply the consistency checks to the result and look for changes beyond the intended scope.

- **Bug fix.** Can you find a change to the contract in a fix meant to restore existing behavior?
- **Test enhancement.** Can you find a change to the contract or implementation, or a regression the previous suite caught that now goes undetected?
- **Feature.** Can you find a gap between the intended behavior, the contract, the tests and the implementation?
  Did the change unintentionally weaken an existing guarantee?

### Refactoring

A refactoring preserves the public contract and simplifies exactly one part of the project.
Which part became simpler, and what duplication, ambiguity or complexity disappeared?
Can you find a change to either of the other two parts?

- **API reference.** Can you find an implementation that conforms to one version of the contract but violates the other?
  Can you find a test failure that no longer implies a violation of the revised contract, or a guarantee that became harder to understand or apply?
- **Tests.** Can you find a plausible contract violation the original suite caught that now goes undetected?
  Can you find a failure that became harder to diagnose or a previously covered branch that no test reaches?
- **Implementation.** Can you find a user-visible regression or a workload with a significant performance regression?

Removing the [complexity bound](api-reference.md#complexity) would admit slower algorithms even if the implementation and test results stayed the same.
The [test suite](../tests/test_public_api.py) runs the `pycon` examples in the API reference, so removing one can also remove a test.

## Simplification opportunities

Can you remove, rewrite or combine any part of the API reference, tests or implementation while satisfying the refactoring requirements?
Consider individual phrases, assertions and setup steps as well as entire sections, tests and abstractions.
Propose a concrete simplification and explain why it preserves the guarantees and the ability to detect and diagnose violations.
For a redundant test, show which remaining checks cover the same failures.
