# H1 · Future-symmetry and exact No Free Lunch

**Result.** Under any prior `μ` satisfying **future-symmetry** (`μ obs false = μ obs true` for every observed prefix `obs`, including the uniform prior over all `2^(m + 1)` binary worlds), `no_advantage_under_futureSymmetric` proves that **every** deterministic predictor achieves the exact same expected score on every observed prefix. `strict_advantage_iff` gives the exact necessary and sufficient condition for predictor `A` to beat predictor `B` on prefix `obs`: they must make opposite predictions and `μ` must strictly break future-symmetry in favor of `A`’s prediction. [Literature review](../literature-review.md) · [Lean proofs](H1NoFreeLunch.lean)

## Reproduction

```sh
h=research/structural-foundations-of-artificial-cognition/hume-induction/experiments
lake env lean "$h/H1NoFreeLunch.lean"
```
