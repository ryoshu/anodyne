# PK1 · Reparameterization symmetries, coordinate artifacts, and causal invariants

**Result.** In a bilinear / linear-readout representation model `logit(x, y) = ⟨h(x), u(y)⟩`, any invertible linear reparameterization `G ∈ GL(d, ℚ)` (`h' = G h`, `u' = (G⁻¹)ᵀ u`) preserves every logit identically (`reparam_preserves_logits`). Under this exact behavioral symmetry, primal Euclidean orthogonality is a **coordinate artifact** (`euclidean_orthogonality_is_artifact`: `e0 ⊥ e1` becomes `⟨shear2 e0, shear2 e1⟩ = 1 ≠ 0`), whereas linear compositionality (`h(a) − h(b) = h(c) − h(e)`, `linear_compositionality_invariant`) and dual-space steering interventions (`Δlogit(x, y) = α ⟨v, u(y)⟩`, `steering_intervention_invariant`) are exact `GL(d)` invariants. [Literature review](../literature-review.md) · [Lean proofs](PK1CoordinateInvariance.lean)

## Reproduction

```sh
pk=research/structural-foundations-of-artificial-cognition/platos-key/experiments
lake env lean "$pk/PK1CoordinateInvariance.lean"
```
