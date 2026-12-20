# QP3 · Class-level Lewisian eligibility

**Result.** When Lewisian eligibility restricts admissible interpretations to a *class* `E` of natural relations (with `M ∈ E`) rather than pinning down the single relation `M`, `classEligibility_identifies_iff` proves that every object is uniquely identified **if and only if** `M` has trivial automorphism group (`Aut(M) = {id}`) **and** no distinct `M' ∈ E` is isomorphic to `M`. Any two permutations landing on the same eligible target `M'` differ by an automorphism of `M` (`same_target_iff_aut_coset`). [Literature review](../literature-review.md) · [QP1 results](01-anchor-identifiability-results.md) · [QP2 record](02-multi-world-rigidity.md) · [Lean proofs](QP3ClassEligibility.lean)

## Converse-relation witness

On `path4` (`0 → 1 → 2 → 3`), `Aut(path4) = {id}` (QP1). Yet if the eligible class `E = {path4, path4Rev}` treats a strict order and its converse (`3 → 2 → 1 → 0`) as equally natural, `path4_converse_breaks_eligibility` verifies that the reversal `x ↦ 3 − x` maps `path4` isomorphically onto `path4Rev`, making **every** object ambiguous. `path4_converse_rescued_by_single_anchor` proves that anchoring a single endpoint `{0}` eliminates the converse and restores full identifiability.

## Reproduction

```sh
qp=research/structural-foundations-of-artificial-cognition/quine-putnam-identifiability/experiments
lake env lean "$qp/QP3ClassEligibility.lean"
```
