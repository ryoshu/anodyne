# QP2 · Multi-world rigidity vs. world-dependent Putnam permutations

**Result.** In a multi-world relational model `W : Fin k → RelStruct n`, **world-dependent** Putnam permutations (even when restricted to Lewisian automorphisms at every world) uniquely identify all objects **if and only if** every individual world has a trivial automorphism group (`worldDependent_identifies_iff_each_world_rigid`). Under **cross-world rigidity**—requiring a single domain permutation `π` to preserve the eligible relation across every world simultaneously—admissible permutations shrink to the intersection `⋂_w Aut(W w)`. Two individually symmetric worlds with misaligned symmetries (`cycle0123` and `cycle0213`, each with a fixed-point-free 4-cycle automorphism) still leave every object ambiguous under world-dependent permutations (`misaligned_each_world_individually_ambiguous`), yet jointly identify all four objects with **zero** anchors under cross-world rigidity (`misaligned_worlds_jointly_rigid`). [Literature review](../literature-review.md) · [QP1 results](01-anchor-identifiability-results.md) · [Lean proofs](QP2MultiWorldRigidity.lean)

## Two-world separation witness

- **World 0 (`cycle0123`)**: `0 → 1 → 2 → 3 → 0`, with fixed-point-free automorphism `rot0123 = (0 1 2 3)`.
- **World 1 (`cycle0213`)**: `0 → 2 → 1 → 3 → 0`, with fixed-point-free automorphism `rot0213 = (0 2 1 3)`.
- **World-dependent regime**: Every object has full orbit `{0, 1, 2, 3}` in both worlds.
- **Cross-world rigid regime**: Every nontrivial rotation in `Aut(cycle0123)` breaks an edge of `cycle0213`, so `Aut(cycle0123) ∩ Aut(cycle0213) = {id}` and all four objects are uniquely identified without a single ostensive anchor.

## Reproduction

```sh
qp=research/structural-foundations-of-artificial-cognition/quine-putnam-identifiability/experiments
lake env lean "$qp/QP2MultiWorldRigidity.lean"
```
