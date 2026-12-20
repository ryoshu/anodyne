# P1 · Persistence axioms and Lewis–Parfit duality

**Question.** On finite branching and merging histories of person-stages, which combinations of persistence axioms—direct-link survival, Noonan’s Only `x` and `y` intrinsicness, one-to-one uniqueness, and equivalence—are jointly satisfiable? And when does David Lewis’s overlapping-worm co-membership coincide with an equivalence relation? [Literature review](../literature-review.md)

**Status.** Completed. Hypotheses checked by exhaustive enumeration over all 64 four-stage DAGs in Python and proved for arbitrary finite histories in Lean. [Results](01-branching-identity-results.md)

## Fixed model

Represent a finite history of `n` stages as a topologically ordered directed acyclic graph `H` on `{0, ..., n − 1}`, where a directed edge `u → v` (`u < v`) represents a direct psychological-continuity link.

- **Relation R (`Reach H u v`)**: Reflexive-transitive closure of `H.edge`.
- **Comparability (`Comparable H u v`)**: `Reach H u v ∨ Reach H v u`.
- **Lewisian worm**: A maximal directed path in `H` starting at a source (in-degree 0) and ending at a sink (out-degree 0). Two stages satisfy `InSameWorm H u v` when some Lewisian worm contains both `u` and `v`.

Test four independently defined persistence axioms on a criterion `P` mapping each history `H` to a binary relation `P H` on stages:

1. **Direct-link survival (`DirectLinkOnLinear`)**: On the two-stage linear history `0 → 1`, `P line2 0 1` holds.
2. **Intrinsicness / Only `x` and `y` (`Intrinsic`)**: Embedding a history `H₁` into `H₂` by an edge-preserving, edge-reflecting injection (such as adding an unrelated branch off `0`) preserves `P`.
3. **Equivalence (`Equiv`)**: `P H` is reflexive, symmetric, and transitive on every history `H`.
4. **One-to-one uniqueness (`OneOne`)**: `P H u v` never relates two stages that are incomparable under `Reach H`.

## Criteria and controls

| Criterion | Definition | Expected axiom profile |
| --- | --- | --- |
| Non-branching identity | Symmetric-reflexive-transitive closure of edges with out-degree 1 and in-degree 1 | Drops `Intrinsic`; satisfies `DirectLink`, `Equiv`, `OneOne`. |
| Relation R (`Reach`) | Directed reachability along continuity edges | Drops `Equiv` (not symmetric); satisfies `DirectLink`, `Intrinsic`, `OneOne`. |
| Connected components | Undirected reachability along continuity edges | Drops `OneOne` (collapses branches) and `Intrinsic` (extrinsic merge/fork paths); satisfies `DirectLink`, `Equiv`. |
| Lewisian worm co-membership | Existence of a maximal directed path containing both stages | Drops `Equiv` (fails transitivity on forks/merges); satisfies `DirectLink`, `Intrinsic`, `OneOne`, and is symmetric. |

## Deliverables and scope

1. Enumerate all 64 topologically ordered four-stage DAGs in Python to verify the 4×4 axiom matrix, the exact worm-counting formula (`worms_through(x) = in_paths(x) * out_paths(x)`), and the exact equivalence between transitivity of `InSameWorm` and absence of genuine fission/fusion.
2. Prove in Lean for all finite histories:
   - `no_criterion_satisfies_all_four`: No criterion satisfies all four axioms simultaneously.
   - `inSameWorm_iff_comparable`: Lewisian worm co-membership is identical to comparability under Parfit’s Relation R.
   - `inSameWorm_equiv_iff_no_fission_or_fusion`: Lewisian worm co-membership is an equivalence relation on stages if and only if the history has no genuine fission (no stage reaches two incomparable future stages) and no genuine fusion (no two incomparable past stages reach a common stage).
   - Separate witnesses verifying the exact failure mode of each of the four criteria.
