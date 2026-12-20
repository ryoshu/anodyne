# QP1 · Results

On finite relational structures, Putnam’s pushforward permutation preserves relational truth for every bijection (`Sym(n)`). Imposing Lewisian relation eligibility restricts admissible permutations to `Aut(M)`, and adding pointwise or setwise ostensive anchors restricts them to the corresponding stabilizer. An unanchored object `x` is uniquely identified if and only if its orbit under the admissible stabilizer is `{x}`, and global identifiability holds if and only if the stabilizer is trivial. [Brief](01-anchor-identifiability-brief.md) · [Executable search](01-anchor-identifiability.py) · [Lean proofs](QP1AnchorIdentifiability.lean)

## 4-element structure comparison

| Structure `M` (`n = 4`) | `|Aut(M)|` | Fixing number `fix(M)` | Minimal pointwise anchor | Pointwise vs. setwise separation |
| --- | ---: | ---: | --- | --- |
| `empty4` (no edges) | 24 | 3 | `{0, 1, 2}` | Must anchor `n − 1` objects |
| `undirCycle4` (`C_4`) | 8 | 2 | `{0, 1}` | `{0}` leaves `Orb(1) = {1, 3}` (`|Stab| = 2`) |
| `dirCycle4` (`C⃗_4`) | 4 | 1 | `{0}` | `{0, 2}` setwise leaves `|Stab_set| = 2` (every object moves under half-turn) |
| `path4` (`0 → 1 → 2 → 3`) | 1 | 0 | `∅` | Eligibility alone identifies all 4 objects |

## Lean verification

All theorems compile standalone under Lean 4.37.0 without Mathlib. `object_identified_iff_orbit_singleton`, `global_identified_iff_all_orbits_singleton`, and `fixesSetwise_of_fixesPointwise` are completely axiom-free; `putnam_pushforward_preserves_rel` uses only `propext`; the finite separation witnesses (`dirCycle4_single_anchor_identifies`, `dirCycle4_setwise_anchor_ambiguous`, `undirCycle4_single_anchor_ambiguous`, `undirCycle4_pair_anchor_identifies`, `path4_zero_anchors_identifies`) use only `[propext, Classical.choice, Quot.sound]`.

## Reproduction

```sh
qp=research/structural-foundations-of-artificial-cognition/quine-putnam-identifiability/experiments
python3 "$qp/01-anchor-identifiability.py"
lake env lean "$qp/QP1AnchorIdentifiability.lean"
```
