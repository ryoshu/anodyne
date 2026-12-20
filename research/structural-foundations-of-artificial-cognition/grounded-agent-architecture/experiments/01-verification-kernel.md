# GA1 · Independent verification kernel for state, admissibility, and provenance

**Result.** Separating an untrusted fluent proposer from a deterministic verification kernel (`Spec S A`) yields three general guarantees proved in standalone Lean 4.37.0: (1) `verified_trace_preserves_invariant` proves inductive invariant preservation across *any* sequence of arbitrary or adversarial proposals; (2) `verified_log_replay_exact` proves that replaying the accepted-action log from `s₀` reproduces the exact final authoritative state with zero hidden drift; and (3) `verified_log_all_admissible` certifies every logged entry individually. Instantiated on a concrete budget-and-consent agent (`budgetConsentSpec`), `unverified_fails_while_kernel_preserves` verifies that an unverified hallucinating proposal violates `balance ≥ 0` and overrides refusal, whereas the kernel rejects it and preserves both invariants. [Literature review](../literature-review.md) · [Lean proofs](GA1VerificationKernel.lean)

## Reproduction

```sh
ga=research/structural-foundations-of-artificial-cognition/grounded-agent-architecture/experiments
lake env lean "$ga/GA1VerificationKernel.lean"
```
