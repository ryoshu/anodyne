# Experiments 4–5 · Uniform witnesses and unary homogeneity

These experiments use the sentence language and ambient finite-pattern closure from Experiment 3. [Final brief](kroy_uniform_witness_indiscernibility_brief.md) · [Experiment 3](kroy-pattern-closure-experiment.md)

## 4. When does closure preserve existential witnesses?

Lean proves `uniformWitness_iff_closureCE`. For each existential template, there is a finite list of names that supplies a witness wherever the existential is present **if and only if** every theory in the ambient finite-pattern closure obeys Kroy’s existential witness rule C.E. The finite list can depend on the template and the alternatives of the evaluation world. Neither direction assumes complete or consistent alternatives. [Uniform witness proofs](Kant/KroyUniformWitness.lean)

The forward proof checks a finite probe containing the existential and its instances at the chosen names. The reverse uses countable diagonal compactness for this specific finitary syntax. Lean enumerates bounded terms, predicates, binders, and modal formulas in finite batches and proves that every sentence appears in a batch. If no finite witness list works, choose an alternative for each bound `n` that contains the existential but omits every instance named below `n`. Repeatedly refine an unbounded pool of indices to make the next finite batch constant. The pools are nested and remain unbounded, so the resulting limit agrees with an actual alternative on each finite probe and retains every eventual membership or exclusion. The limit contains the existential and omits every named instance. The proof uses classical choice and the enumerability of the supplied syntax. [Sentence enumeration](Kant/KroySentenceEnumeration.lean)

`jointCompact_implies_uniformWitness` is a separate argument. It uses completeness to turn absent instances into negated instances, joint compactness to combine the finite constraints in one alternative, and C.E and consistency to rule that alternative out. The proof establishes preservation of C.E alone in the ambient closure. It does not certify all model-set rules there. For complete alternatives, Lean also checks that joint compactness implies finite-pattern closedness. [Closure lemma](Kant/KroyWitnessControls.lean)

## 5. What does compact symmetry force?

Lean proves that complete alternatives satisfying the encoded model-set rules, full permutation symmetry, and uniform witnesses are *unary homogeneous*. Within each alternative, two names agree on every parameter-free unary template in the language. Joint compactness can supply the uniform witness premise. Neither theorem assumes I1. [Homogeneity proofs](Kant/KroyIndiscernibility.lean)

A positive instance forces the corresponding existential by completeness, the rule for negated existentials, universal instantiation, and consistency. If failures are unbounded among the natural-number names, move one failure into each slot of the finite witness list using swaps. Each swap moves a failing name outside the list into the current slot and preserves earlier exclusions. The parameter-free existential is unchanged. This contradicts the uniform witness condition. Thus once a template has a positive instance, every sufficiently large name satisfies it. Applying the same argument to the negated template rules out mixed instances. With full truth semantics and a denoting name for every individual, the conclusion extends to every individual in that domain.

## Checked controls

| Family | Complete | C.E | I2 | Joint compactness | Uniform witnesses | Closure preserves C.E | Unary homogeneous |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Singleton-`R` at a varying name | Yes | Yes | Yes | No | No | No | No |
| Pure equality, infinitely many distinct individuals | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| One asymmetric `R`-world | Yes | Yes | No | Yes | Yes | Yes | No |
| Two names and two symmetric `R`-worlds | Yes | Yes | Yes | Yes | Yes | Yes by the finite witness list | No |
| All-`R` and no-`R` alternatives | Yes | Yes | Yes | Yes | Yes | Yes | Yes, within each alternative |

The two-name row uses a separate two-individual truth-semantic control, with Boolean names and sentences represented by their truth at the two worlds. It checks the relevant decision, witness, renaming, and compactness properties independently of the fixed-`Nat` model-set encoding. The pure equality control still satisfies `0 ≠ 1`, and the parameterized unary template `x = 0` distinguishes those individuals. The all-`R` and no-`R` worlds disagree across alternatives. An empty family uses an empty witness list, and a separate denotation control shows how a free semantic witness may be unnamed when C.E is dropped. [Controls](Kant/KroyWitnessControls.lean)

In the finite-perturbation parity family, the template `R(x)` fails uniform witnessing. The template `R(x) ∨ ∃y R(y)` has a uniform witness at name `0`, since every admitted world still has an even name satisfying `R`. These checks illustrate why the witness condition is per template.

The Lean build and axiom audit cover the prior baseline and the new results. The optional parameter-support bound remains outside this iteration. [Axiom audit](Audit.lean)
