# HS1 · Discrete holonomy and global realizability

**Result.** On any finite context graph `G` connected from a root `r`, `globallyRealizable_iff_zero_holonomy` proves that a discrete `ℤ`-connection `ω` admits a globally consistent state potential `Φ : Fin n → Int` (`Φ v − Φ u = ω u v` on every directed edge) **if and only if** every closed walk has zero holonomy (`transport ω c = 0`). `curvedTriangle_nonzero_holonomy` exhibits a 3-cycle whose every edge satisfies `|ω(u, v)| ≤ 1` (locally plausible) yet accumulates loop holonomy `+1 ≠ 0`, obstructing any global state potential. `external_store_zero_holonomy` proves that generating transitions from a deterministic external state store `Φ` (`ω(u, v) = Φ(v) − Φ(u)`) guarantees zero holonomy around every loop. [Literature review](../literature-review.md) · [Lean proofs](HS1DiscreteHolonomy.lean)

## Reproduction

```sh
hs=research/structural-foundations-of-artificial-cognition/holonomy-state-persistence/experiments
lake env lean "$hs/HS1DiscreteHolonomy.lean"
```
