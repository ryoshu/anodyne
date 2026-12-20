# H2 · Exchangeability, Laplace’s prior, and the exact learning threshold

**Result.** Restricting to finite exchangeable priors (where a sequence of length `m + 1` with `k` successes receives weight `w(k)`) separates three regimes on majority-positive histories (`2k > m`):

1. **Constant exchangeable prior (fair coin, `w(k) = 1`)**: Exchangeable yet still future-symmetric; learns nothing (`fair_coin_exchangeable_no_learning`).
2. **Convex / U-shaped exchangeable prior (Laplace’s prior `w(k) = k! · (m + 1 − k)!`)**: `laplace_favors_true_iff_majority` proves that straight induction (`predict true`) strictly beats counter-induction (`predict false`) after observing `k ≤ m` successes **if and only if** `2k > m`.
3. **Concave exchangeable prior (balanced urn without replacement)**: `concave_exchangeable_favors_counterinduction` verifies that after observing `2` successes in `3` trials (`2 · 2 > 3`), counter-induction strictly beats straight induction (`w(3) < w(2)`).

Exchangeability therefore narrows the space of priors to functions of the count `k`, but it is the **shape** (convexity vs. flatness vs. concavity) of `w(k)` that selects straight induction over no-learning or counter-induction. [Literature review](../literature-review.md) · [H1 record](01-no-free-lunch.md) · [Lean proofs](H2ExchangeableInduction.lean)

## Reproduction

```sh
h=research/structural-foundations-of-artificial-cognition/hume-induction/experiments
lake env lean "$h/H2ExchangeableInduction.lean"
```
