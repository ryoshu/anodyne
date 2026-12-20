# P1 · Results

On finite directed acyclic histories of person-stages, no persistence criterion satisfies direct-link survival, Noonan’s Only `x` and `y` intrinsicness, equivalence, and one-to-one uniqueness simultaneously. Dropping any one axiom recovers a distinct classical response. Lewisian worm co-membership is identical to comparability under Parfit’s Relation R on every finite DAG, and is an equivalence relation on stages if and only if the history has neither genuine fission nor genuine fusion. [Brief](01-branching-identity-brief.md) · [Executable search](01-branching-identity.py) · [Lean proofs](P1BranchingIdentity.lean)

## Exhaustive enumeration on 4-stage DAGs

Python checked all 64 topologically ordered 4-stage DAGs:

| Property checked | Verified |
| --- | ---: |
| Lewis–Parfit duality (`InSameWorm == Comparable`) | 64 / 64 |
| Exact worm count (`#{worms through u} = in_paths(u) * out_paths(u)`) | 64 / 64 |
| `InSameWorm` is an equivalence iff no genuine fission and no genuine fusion | 64 / 64 |
| 4-stage DAGs where `InSameWorm` is an equivalence | 26 / 64 |
| Of those 26, DAGs with shortcut edges (some stage has in-degree or out-degree `> 1`) | 11 / 26 |

The last count surfaces a structural subtlety: out-degree or in-degree greater than one does **not** by itself break transitivity of Lewisian co-membership. When the extra edges are transitive shortcuts (as in `0 → 1 → 2` plus `0 → 2`), all stages remain comparable under Relation R, so worm co-membership stays an equivalence relation even though multiple directed worms share stages.

## Lean verification

All general theorems and witnesses were verified in standalone Lean 4.37.0 without Mathlib, using only `[propext, Classical.choice, Quot.sound]`:

| Criterion | `DirectLink` | `Intrinsic` | `OneOne` | `Equiv` | Lean witness |
| --- | :---: | :---: | :---: | :---: | --- |
| Any criterion (all four) | — | — | — | — | `no_criterion_satisfies_all_four` |
| Non-branching identity | Yes | **No** | Yes | Yes | `nonBranching_profile` |
| Relation R (`Reach`) | Yes | Yes | Yes | **No** (not symmetric) | `reach_profile` |
| Lewisian worms (`InSameWorm`) | Yes | Yes | Yes | **No** (not transitive) | `inSameWorm_profile` |
| Connected components | Yes | — | **No** | Yes | `connected_fails_oneOne` |

- `inSameWorm_iff_comparable` proves that two stages lie on a common maximal source-to-sink directed path if and only if they are comparable under Parfit’s Relation R (`Reach H u v ∨ Reach H v u`).
- `inSameWorm_equiv_iff_no_fission_or_fusion` proves that `InSameWorm H` is an equivalence relation if and only if `H` has no genuine fission (no stage reaches two incomparable future stages) and no genuine fusion (no two incomparable past stages reach a common stage).
- `shortcutTriangle_equiv_despite_degree_two` verifies that on `0 → 1 → 2` with shortcut `0 → 2`, stage `0` has two distinct outgoing edges while `InSameWorm` remains an equivalence relation.

## Reproduction

From the project root with the pinned Lean 4.37.0 toolchain on `PATH`:

```sh
p1=research/structural-foundations-of-artificial-cognition/parfit-personal-identity/experiments
python3 "$p1/01-branching-identity.py"
lake env lean "$p1/P1BranchingIdentity.lean"
```
