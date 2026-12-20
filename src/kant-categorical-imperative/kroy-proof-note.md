# Swapping names and substituting names in Kroy’s equivalence proof

Moshe Kroy’s *Moral Competence* (1975) claims an equivalence between two formalizations of Kant’s categorical imperative. One direction identifies a swap of two names with substitution for a single name. A Lean countermodel satisfies Kroy’s model-set conditions and falsifies that direction. With complete, jointly compact alternatives, permutation closure is equivalent to transport of semantic permission under fresh substitution.

## 1. The gap

Kroy’s I1 requires that if a sentence `p` is permitted and contains the name `b`, then `∀x P(p[x/b])` holds, where `p[x/b]` replaces `b` by a fresh variable `x`. His I2 requires that if `v` is a deontic alternative of `w`, then the sentence set obtained by applying any bijection of names throughout `v` is also an alternative of `w`. [Kroy, Part 3, ch. 2, §§2–4, pp. 217–221](https://doi.org/10.1515/9783110899276)

In the proof of I2 ⇒ I1, Kroy uses the existential witness rule C.E to obtain a name `a` at which the generalization fails. Between lines 23 and 25 on p. 221 he applies the transposition of `a` and `b` to `p`, then identifies the result with `p[a/b]`, which replaces only `b`. C.E allows a witness name already occurring in `p`. For `p = (a ≠ b)` the transposition gives `b ≠ a`, while the substitution gives `a ≠ a`. [Kroy, pp. 213–214, 221](https://www.scribd.com/document/824396730/Moral-Competence-An-Application-of-Modal-Logic-to-Rationalistic-Psychology-Moshe-Kroy-Z-Library)

## 2. A countermodel to I2 ⇒ I1

Take a world whose only deontic alternative is itself. The names and individuals are indexed by the natural numbers, and each name denotes its corresponding individual. Identity is equality. Interpret a binary predicate `R` as inequality and all other predicates as empty. The model set consists of the sentences true at that world.

Classical truth supplies the propositional rules, and every individual has a name to witness existential claims. Obligation and permission both reduce to truth at the sole alternative, so the deontic rules hold. Every bijection of names induces an automorphism of this interpretation, giving I2. Yet for distinct names `a` and `b`, `P R(a,b)` holds and `∀x P R(a,x)` fails at `x = a`.

Lean checks the 18 propositional, quantified, identity, and deontic conditions encoded from Kroy’s definition, as well as I2 and the failure of I1. It checks the failed instance both with identity and with the binary predicate. [Model and rule encoding](Kant/KroyModelSet.lean) · [Kroy, Part 3, ch. 1, §§5–8, pp. 211–214](https://www.scribd.com/document/824396730/Moral-Competence-An-Application-of-Modal-Logic-to-Rationalistic-Psychology-Moshe-Kroy-Z-Library)

```lean
import Kant.KroyModelSet

open Kant.KroyModelSet

example : ∃ S : ModelSystem Unit, S.Conditions ∧ S.I2 ∧ ¬ S.I1 :=
  modelSetCounterexample
```

## 3. A repaired equivalence

Call a sentence *possible at* `w` if some deontic alternative of `w` contains it. **Fresh permission transport** says that if `p` is possible at `w` and `b` occurs in `p`, then `p[a/b]` is possible there for each name `a` absent from `p`. An alternative is *complete* if it contains either `p` or `¬p` for every sentence `p`. Alternatives are *jointly compact* if any set of sentences whose finite subsets each have a common witness among the alternatives is contained in one alternative.

**Theorem.** Under Kroy’s model-set conditions, if the alternatives at each world are complete and jointly compact, then I2 is equivalent to fresh permission transport. [Lean theorem](Kant/KroyJointPermissions.lean)

For the forward direction, a transposition agrees with substitution on a sentence when the destination name is absent. For the reverse, completeness gives conjunction introduction. If a complete alternative contains both conjuncts, a negated conjunction would force it to contain the negation of one conjunct, violating consistency. Applying fresh transport to the conjunction transports the whole list at once. To implement a bijection on a finite list, move its names to distinct temporary names outside the list and its intended image, then substitute their final names. Every destination is fresh at its step.

It follows that every finite subset of a renamed alternative has a common witness. Joint compactness supplies an alternative containing the whole renamed set. That set is complete, since bijective renaming commutes with negation. Consistency then forces equality, as an extra sentence would occur alongside its negation.

Lean also proves the equivalence using closure under finite membership patterns in place of joint compactness. If permission is read as literal membership of `Pp`, the checked compactness theorem adds a decision for `Pp` at each world where permission is evaluated, so that membership and existence of a witness agree. [Variant theorems](Kant/KroyJointPermissions.lean) · [Axiom audit](Audit.lean)

### Why completeness alone falls short

In a second Lean countermodel, every world sees all the worlds in the system. Each world has a complete theory, and its unary predicate `R` agrees with the even numbers except at finitely many names. Every two-name swap preserves this class, so fresh permission transport holds. The bijection swapping every adjacent even–odd pair sends the theory with `R` true exactly at the even numbers to one with `R` true exactly at the odd numbers. That theory is absent. Thus I2 fails even with complete alternatives, and Lean verifies failure of both joint compactness and closure under finite membership patterns in this model. [Complete-alternative countermodel](Kant/KroyCompleteAlternatives.lean)

## 4. Relation to prior work

The distinction between substitutions and permutations is standard in nominal logic, and joint compactness is a successor-set saturation condition familiar from modal logic. The contribution here is their application to the specific inference in Kroy’s proof, the checked countermodels, and the repaired equivalence. [Moerman and Rot, *Separation and Renaming in Nominal Sets*](https://arxiv.org/abs/1906.00763) · [de Groot and Pattinson, *Hennessy-Milner Properties via Topological Compactness*](https://arxiv.org/abs/2105.01855)

The sources checked yielded no earlier discussion of the inference on p. 221. Singh and Olson criticize Kroy on other grounds. The full text of Kroy’s 1976 article was unavailable for comparison, so priority for this observation remains open. [Singh](https://arxiv.org/abs/2207.10152) · [Olson](https://arxiv.org/html/2604.14254v1) · [Kroy’s 1976 article](https://doi.org/10.1515/kant.1976.67.1-4.192)
