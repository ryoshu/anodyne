# QP1 · Automorphism identifiability, eligibility, and ostensive anchors

**Question.** On a finite relational structure `M`, how much reference ambiguity survives after imposing Lewisian relation eligibility, and what is the exact condition under which pointwise or setwise ostensive anchors uniquely identify every object (or a given unanchored object)? [Literature review](../literature-review.md)

**Status.** Completed. Hypotheses checked in Python on finite relational structures and proved in standalone Lean 4.37.0. [Results](01-anchor-identifiability-results.md)

## Fixed model

Let `M` be a finite relational structure on `Fin n` with a binary relation `rel : Fin n → Fin n → Bool`.

- A **domain permutation** is a bijection `π : Fin n → Fin n` with inverse `π⁻¹`.
- **Putnam truth preservation alone** allows every permutation `π ∈ Sym(n)` (by pushing `rel` forward to `rel^π(x, y) = rel(π⁻¹ x, π⁻¹ y)`).
- **Lewisian relation eligibility** restricts `π` to **automorphisms** of `M`: `∀ x y, M.rel (π x) (π y) = M.rel x y`.
- **Pointwise anchor set `A`** restricts `π` to `∀ a ∈ A, π a = a`.
- **Setwise anchor `S`** (fixing a category without fixing individuals within it) restricts `π` to `∀ x, (π x ∈ S) ↔ (x ∈ S)`.

An object `x : Fin n` is **uniquely identified** under an admissible class `G` of permutations (containing `id`) when every `π ∈ G` satisfies `π x = x`. All objects are **globally identified** when every `π ∈ G` equals `id`.

## Controls and witnesses

Compare four concrete 4-element structures (`n = 4`):

1. **Empty relation (`K̄_4`)**: `|Aut| = 24`; minimum pointwise anchor set has size `3` (`n − 1`).
2. **Undirected 4-cycle (`C_4`)**: `|Aut| = 8` (dihedral group `D_4`); anchoring `{0}` leaves `{1, 3}` interchangeable (`|Stab({0})| = 2`), while anchoring `{0, 1}` uniquely identifies all 4 objects (`fix(C_4) = 2`).
3. **Directed 4-cycle (`C⃗_4`)**: `|Aut| = 4` (cyclic group `Z_4`); anchoring a **single** object `{0}` uniquely identifies all 4 objects (`fix(C⃗_4) = 1`), whereas fixing `{0, 2}` **setwise** leaves `|Stab_set({0, 2})| = 2` (still ambiguous everywhere!).
4. **Asymmetric 4-node graph (`0 → 1 → 2 → 3`)**: `|Aut| = 1`; Lewisian eligibility alone uniquely identifies all 4 objects with **zero** anchors (`fix = 0`).

## Deliverables

1. Python script verifying the full stabilizer/orbit tables for all four structures and separating pointwise vs. setwise anchoring.
2. Standalone Lean 4.37.0 proofs (`QP1AnchorIdentifiability.lean`) verifying:
   - `putnam_pushforward_preserves_rel`: Every permutation preserves relational truth under pushforward interpretation.
   - `object_identified_iff_orbit_singleton`: Under any permutation group `G`, an object `x` is uniquely identified iff its `G`-orbit is `{x}`.
   - `global_identified_iff_trivial_stabilizer`: An anchor set `A` globally identifies all objects under eligibility iff `Stab_Aut(A) = {id}`.
   - Exact separation witnesses for `C⃗_4` (`dirCycle4_single_anchor_identifies`, `dirCycle4_setwise_anchor_ambiguous`), `C_4` (`undirCycle4_single_anchor_ambiguous`, `undirCycle4_pair_anchor_identifies`), and `path4` (`path4_zero_anchors_identifies`).
