# W2 · Bounded-state prefix forcing and internal-rule underdetermination

**Result.** When both candidate continuation mechanisms are deterministic autonomous finite-state machines with `k₁` and `k₂` states, `bounded_machines_agree_forever_of_prefix` proves via the pigeonhole principle on the product state space `Fin (k₁ * k₂)` that agreeing on the first `k₁ * k₂` steps forces **extensional agreement on all `t : Nat` forever**. Yet even infinitely many behavioral observations do not uniquely identify the *internal* state rule: `extensionally_identical_distinct_internals` verifies a 1-state constant machine and a 2-state alternating machine that emit the exact same infinite sequence `2, 2, 2, ...` while occupying distinct internal states. [Literature review](../literature-review.md) · [W1 record](01-rule-identifiability.md) · [Lean proofs](W2FiniteStateRules.lean)

## Reproduction

```sh
w=research/structural-foundations-of-artificial-cognition/wittgenstein-rule-following/experiments
lake env lean "$w/W2FiniteStateRules.lean"
```
