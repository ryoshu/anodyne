# Experiment 3 · Finite-pattern closure and existential witnesses

Lean proves that ordinary fresh semantic permission transport is equivalent to permutation invariance of the ambient finite-pattern closure under the encoded model-set rules and completeness of alternatives. Lean also checks a family of complete modal theories whose closure contains a complete, consistent theory that violates Kroy’s existential witness rule C.E. [Experimental brief](kroy_next_steps_experimental_brief.md) · [Lean proofs](Kant/KroyPatternClosure.lean)

## The closure characterization

At a world `w`, let `A(w)` be its alternatives. A sentence set `T` belongs to the finite-pattern closure of `A(w)` if each finite list of sentences has an alternative matching `T` on both membership and nonmembership. The alternative can vary with the list. Lean defines this closure over all sentence sets in the existing countable-name language.

- `finitePatternTransport_iff_renamed_in_closure` identifies finite pattern transport with every renamed actual alternative lying in the closure.
- `finitePatternTransport_iff_closureInvariant` extends this to every closure point. Pull each finite probe list back by the inverse bijection, use a witness in `A(w)`, and transport its pattern forward. Applying the same argument to the inverse proves invariance onto the closure. This step uses neither completeness nor a compactness theorem.
- `freshPossible_iff_closureInvariant` uses completeness and the model-set rules to turn ordinary fresh transport into finite pattern transport. The earlier conjunction and temporary-name proofs handle jointly transported lists. Completeness and consistency let negated formulas encode nonmembership. The reverse recovers ordinary fresh transport from the permutation swapping the source and a fresh destination.

If the alternatives already contain every finite-pattern limit, the closure characterization reduces to I2. This is `I2_iff_closureInvariant_of_patternClosed`. Joint compactness remains a separate sufficient hypothesis for I2 with complete alternatives, as in the proof note. This experiment uses finite-pattern closure directly and makes no claim identifying it with joint compactness in arbitrary model classes. [Earlier repair](kroy-proof-note.md) · [Joint permission results](Kant/KroyJointPermissions.lean)

## A complete limit theory without an existential witness

World `n` has exactly one individual satisfying the unary predicate `R`, namely the one named `n`. Names rigidly denote natural numbers, and every world accesses every world in the family. Lean evaluates the full quantified modal language and checks all 18 model-set conditions at every member of the family. The shared unary semantics also runs the earlier finite-perturbation countermodel. [Shared semantics](Kant/KroyUnaryModels.lean) · [Earlier countermodel](Kant/KroyCompleteAlternatives.lean)

Take `T` to contain exactly the sentences true at every sufficiently large `n`. A finite list of sentences mentions only finitely many names. Any two sufficiently large chosen names can be exchanged by a permutation fixing those mentioned names. That swap preserves truth across the whole modal model, so the truth of each queried sentence stabilizes. One sufficiently large world therefore agrees with `T` on the whole finite list. Lean verifies that `T` is complete and consistent and belongs to the closure at every world.

Every world satisfies `∃x R(x)`, so this sentence belongs to `T`. For each fixed name `a`, all worlds with `n > a` satisfy `¬R(a)`, so `T` contains every `¬R(a)` and contains no named witness. `limit_violates_existential_witness` checks exactly the failure of C.E. The example also satisfies fresh transport and closure invariance. Thus invariance of the ambient closure does not by itself make the closure a family of legal Kroy alternatives. [Kroy, *Moral Competence*, Part 3, ch. 1, §§7–8](https://doi.org/10.1515/9783110899276)

The build and axiom audit run from the repository root with the pinned Lean toolchain. [Axiom audit](Audit.lean)
