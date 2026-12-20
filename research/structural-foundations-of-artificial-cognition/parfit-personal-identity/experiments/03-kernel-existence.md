# P3 · Exact fractional tiling characterization of dynamically consistent branch-splitting kernels

**Result.** A finite branching and merging history `H` admits a strictly positive normalized branch-splitting caring kernel `K` that is dynamically consistent across **every** edge `u → v` **if and only if** every internal stage `u` admits a **strictly positive exact fractional tiling** of its reachable leaf set `Leaves(u)` by the leaf sets `{ Leaves(v) | v ∈ adj(u) }` of its immediate children (`exists_dc_kernel_iff_exact_fractional_tiling`). Whenever that purely local condition holds, `exists_dc_kernel_for_global_weights` constructs a dynamically consistent kernel realizing **any** globally prescribed positive leaf importance weights `q(l) > 0` as the exact conditional distribution `q(l) / Z(u)` on every stage’s reachable leaves. [Literature review](../literature-review.md) · [P2 record](02-branching-prudence.md) · [Executable search](03-kernel-existence.py) · [Lean proofs](P3KernelExistence.lean)

## The local tiling criterion

Let `H` be a finite topologically ordered DAG, and let `Leaves(u)` be the set of sinks reachable from stage `u`. A strictly positive normalized kernel `K` assigns `prob(u, v) > 0` to every edge `u → v` (summing to `1` at each internal stage `u`) and induces leaf caring weights `w(u, l)` by path-product summation.

- **Necessity.** By P2, dynamic consistency across `u → v` means `w(u, l) = α(u, v) · w(v, l)` for all `l ∈ Leaves(v)`, where `α(u, v) = Σ_{l ∈ Leaves(v)} w(u, l) > 0`. Substituting `w(v, l) = w(u, l) / α(u, v)` into the Markov recursion `w(u, l) = Σ_{v ∈ adj(u)} prob(u, v) · w(v, l)` and dividing by `w(u, l) > 0` yields
  ```text
  Σ_{v ∈ adj(u) : l ∈ Leaves(v)} c(u, v) = 1   for every l ∈ Leaves(u),
  ```
  with strictly positive coefficients `c(u, v) = prob(u, v) / α(u, v) > 0`.
- **Sufficiency (and arbitrary global leaf weights).** Conversely, given any positive exact fractional tiling `c(u, ·) > 0` at every internal stage `u` and any positive global sink weights `q(l) > 0`, set `Z(u) = Σ_{l ∈ Leaves(u)} q(l)` and define `prob(u, v) = c(u, v) · Z(v) / Z(u)`. Swapping the sums shows `Σ_v prob(u, v) = 1`, reverse induction shows `w(u, l) = q(l) / Z(u)` on `Leaves(u)` (and `0` outside), and proportionality holds on every edge automatically.

## Complete 4-way classification on 4- and 5-stage DAGs

Exact rational Fourier–Motzkin elimination in Python classifies all 64 four-stage DAGs and all 1,024 five-stage DAGs:

| Graph size | Uniform weights DC | Rescued by tuned non-uniform weights | Symmetric bypass, yet no positive kernel works | Asymmetric reconvergence (no positive kernel works) |
| --- | ---: | ---: | ---: | ---: |
| `n = 4` (64) | 62 | 0 | 0 | 2 |
| `n = 5` (1024) | 894 | 14 | 6 | 110 |

Thus at `n = 5`, the 20 symmetric-bypass failures from P2 split into **14** graphs rescued by non-uniform kernels (total feasible: `908 / 1024`) and **6** genuinely impossible graphs where symmetric bypass support still admits no positive exact fractional tiling (total impossible: `116 / 1024`).

## Lean-verified 5-stage witnesses

- **Rescued by non-uniform weights (`rescuedDAG_has_dc_kernel`).** On `0 → {1, 3, 4}`, `1 → {2, 3, 4}`, `2 → 4`, uniform branch splitting fails dynamic consistency. Yet at `0` the children have leaf sets `{3, 4}, {3}, {4}` (tiled by `c = (1/2, 1/2, 1/2)`), at `1` the children have leaf sets `{4}, {3}, {4}` (tiled by `c = (1/2, 1, 1/2)`), and at `2` the unique child `{4}` is tiled by `1`. With `q = 1`, this gives the dynamically consistent kernel `P(0, ·) = (1/2, 1/4, 1/4)` on `{1, 3, 4}` and `P(1, ·) = (1/4, 1/2, 1/4)` on `{2, 3, 4}`, yielding `w(0) = w(1) = (1/2, 1/2)` on `{3, 4}`.
- **Symmetric bypass, yet impossible for every positive kernel (`symmetricBypassImpossibleDAG_no_dc_kernel`).** On `0 → {1, 2, 4}`, `1 → {3, 4}`, `2 → {3, 4}`, every edge bypasses either all or none of its child’s leaves. Yet at `0` the children’s leaf sets are `{3, 4}, {3, 4}, {4}`, so any tiling satisfies `c(1) + c(2) = 1` at leaf `3` and `c(1) + c(2) + c(4) = 1` at leaf `4`, forcing `c(4) = 0`, contradicting `c(4) > 0`.

## Reproduction

From the project root with the pinned Lean 4.37.0 toolchain on `PATH`:

```sh
p3=research/structural-foundations-of-artificial-cognition/parfit-personal-identity/experiments
python3 "$p3/03-kernel-existence.py"
lake env lean "$p3/P3KernelExistence.lean"
```
