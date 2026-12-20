# Kroy: From local renaming to global moral structure
## Next-step experimental brief

**Purpose:** Extend the existing Lean experiments in small, independently useful steps. This is a research notebook, not a publication plan. A result may be useful even if it does not connect to the broader work on cognition, invariants, or artificial agency.

## Starting point

The attached proof note, *Swapping names and substituting names in Kroy's equivalence proof*, reports the following checked results:

- A countermodel to Kroy's I2 ⇒ I1 under the encoded model-set conditions.
- An equivalence between I2 and fresh permission transport under completeness and joint compactness (or finite membership-pattern closure).
- A complete-alternative countermodel showing that fresh transport alone is insufficient for I2.

These are the baseline to preserve and rerun. Do not redo the entire categorical-imperative project. Integrate the experiments below into the existing repository; first inspect the actual Lean definitions and axiom audit. The current brief proposes experiments, not additional verified results.

**Central distinction:** A bijective exchange of names preserves syntactic identity patterns. A substitution that identifies two previously distinct names need not. Fresh substitution preserves injectivity on the relevant finite support.

## Experiment 1 — Does I1 collapse individuality?

**Priority:** First. Small, sharply scoped, potentially revealing.

### Question

What does unrestricted universalization actually prohibit when identity is included in the language?

### Candidate results

1. Under the encoded model-set conditions and I1, membership of `P(a ≠ b)` at any evaluation world is impossible, for arbitrary names a and b.
2. Preserve the distinction between absence of `P(a ≠ b)` and membership of its negation. Establish the latter only with a relevant decisiveness/completeness assumption.
3. Under complete truth semantics, existential permission, standard identity and witness/naming coverage, I1 forces all names to co-denote in every deontically accessible world. If every individual is denoted, each such world's domain has at most one element.
4. Under a nonempty accessible domain assumption, strengthen "at most one" to "exactly one." Do not conclude that inaccessible or actual worlds necessarily collapse.
5. Optional converse: in a standard semantic class with constant named domains and the requisite modal constraints, determine whether this collapse is enough for I1. State the precise quantification over worlds and interpretations. Do not assume this for partial sets.

### Proof route

Start with `P(a ≠ b)`, apply I1 to b, then instantiate the generalized variable with a. The resulting permission for `a ≠ a` requires an alternative violating the identity condition. If a syntactically distinct b is required at that stage, split off a = b first. In standard semantics an alternative with two distinct named individuals would provide a permission witness for their inequality, giving the contradiction.

### Controls

- Reproduce the existing genuinely distinct-name countermodel to I2 ⇒ I1.
- Construct a one-individual model with many co-denoting names; verify satisfiability, rather than inferring inconsistency of I1 in all model classes.
- Test empty successor sets and incomplete permission sets; distinguish vacuity from substantive collapse.
- Test unnamed individuals if the chosen semantics allows them; no global cardinality result without name coverage.
- Test equality-free language and the existing inequality-like binary predicate separately. The latter may force transport of diagonal instances but does not establish domain cardinality without independent semantic constraints.

**Artifact:** A small module, e.g. `Kant/KroyIndividuality.lean`, stating the weakest syntactic result and separate stronger semantic corollaries. Record which premises each needs.

## Experiment 2 — Audit the other implication (I1 ⇒ I2)

**Priority:** Second, but keep bounded.

### Question

Does Kroy's first implication hold under his original partial model-set rules, or only under richer truth/closure assumptions?

### Method

- Map each step of the first proof (pp. 219–220) to the real encoded rules and the scope of I1.
- Investigate whether applying derived universalization rules to the renamed candidate presupposes that the candidate is already a member of the model system. Also check whether satisfying the necessary obligation constraints is sufficient to be an alternative in the encoded semantics.
- Attempt a minimal model with partial theories, asymmetric name-bearing facts, nonempty accessibility, and no recorded permissions. I1 may hold vacuously while I2 fails. Check every actual condition rather than assuming the example works.
- Then seek a nonvacuous version, if possible: I1 holds with a genuinely name-bearing permitted formula, while I2 fails.
- Compare complete alternatives alone, complete evaluation worlds, completeness at every world, and any exact accessibility characterization. Record how Experiment 1 affects each class.

**Interpretation:** A vacuous countermodel is useful evidence about the expressivity of the original model-set conditions, but not a deep statement about moral universalization. If I1 ⇒ I2 holds under constraints that collapse individuality, label that equivalence as degenerate rather than a successful ethical reconstruction.

**Artifact:** A proof audit and a compact checked result or explicit failed search. If the original semantics rules out the proposed witnesses, record why and stop.

## Experiment 3 — Characterize the exact local/global boundary

**Priority:** Third. This is the most natural connection to the wider invariance work, but no connection is required for success.

### Setup

Let N be an infinite name type, Sent the finitary sentence type, and A(w) the set of complete, consistent deontic alternatives of w. A name permutation acts on sentences and hence on sets of sentences.

Define the finite-pattern closure in the ambient space of *all* sentence sets:

```
T ∈ Closure(A) iff
  for every finite list L of sentences,
  there exists V ∈ A such that
  for every p ∈ L, (p ∈ V ↔ p ∈ T).
```

No topological library is needed initially. This is the product topology on Boolean membership functions in mathematical language; the elementary finite-pattern definition is enough.

### Candidate characterization

Under appropriate syntax and complete, consistent alternatives:

```
FreshTransport(A)
  iff every permutation π maps Closure(A) onto Closure(A).
```

Intermediate target:

```
FreshTransport(A)
  iff for each T ∈ A and permutation π, π(T) ∈ Closure(A).
```

Use completeness and the propositional conditions to encode positive and negative finite membership requirements in a single conjunction. Use fresh temporary names to transport any finite injective mapping on a sentence's support. To extend from T ∈ A to T ∈ Closure(A), pull the finite pattern back along π, witness it in A, and transport the witness; inverse permutations establish equality. The reverse direction uses a single-sentence membership pattern and a transposition with fresh destination.

### Controls and assumption audit

- Reuse the existing finite-perturbation-of-even-numbers model: local pattern transport should hold although the global permutation image is missing.
- Prove explicitly that closedness is sufficient to lift the closure characterization to I2.
- Compare joint compactness to finite-pattern closedness for complete alternatives. For any equivalence using product compactness, identify the assumptions and axioms used. Do not automatically identify compactness with completeness.
- Finite-name controls: any locally injective renaming over finite support extends to a permutation, but fresh-only generation can fail when the name supply is exhausted. State infinite-name or buffer assumptions, and test minimal finite counterexamples.
- Incomplete alternatives: conjunction introduction and converting nonmembership to negation may fail; check necessity of these assumptions instead of hiding them inside the definition.

### Important follow-up: closure can leave the model class

Do NOT interpret every limit point as a legal Kroy alternative. Existential witness rules involve possibly infinitely many names and need not be closed under finite membership patterns.

Candidate control: all named worlds contain exactly one individual satisfying unary R, but the distinguished individual varies over infinitely many names. Every finite collection of requirements consisting of `∃x R(x)` and finitely many instances of `¬R(a)` has a witness; the entire collection lacks a named witness. In a symmetric complete-theory family, try constructing a limit theory containing `∃x R(x)` and `¬R(a)` for every name a, so C.E fails. For a full modal embedding, specify accessibility and demonstrate that the complete theories vary equivariantly with the distinguished name. Nonmodal-only evidence should be labeled as such.

A closure result in an ambient sentence-set space and a valid completion of a deontic model system are different claims.

**Artifact:** A module `Kant/KroyPatternClosure.lean` with abstract closure lemmas, the iff result if verified, and negative controls. Reuse existing finite-pattern proofs rather than duplicating them.

## Experiment 4 — Generalize the transformation distinction (optional)

**Trigger:** Complete or cap Experiments 1–3 first.

Investigate a common taxonomy of permitted transformations:

| Transformation | Invariant to inspect |
|---|---|
| Arbitrary name permutation | Syntactic equality pattern of name occurrences |
| Injective substitution on finite support | The same pattern, on the relevant formula |
| Arbitrary substitution | May collapse that pattern |
| Semantic automorphism of a world | Relations and identity in the interpreted structure |
| Change of roles or policies in a world | A substantive change, not necessarily a symmetry |

Formalize the exact condition for a local substitution to be extendable to a permutation and for fresh transport to induce its permission preservation. Test relational formulas with repeated names. Separate syntactic distinctness from distinct denotation. Do not infer noninstrumental treatment of rational agents from mere label or role symmetry.

If this is already immediate from nominal-set theory or the repository's existing results, tag it as infrastructure and move on.

## Research logging convention

For each experiment, create a compact entry with:

- Original question and candidate statement
- Definitions / model class / assumptions
- Result: proved, refuted, bounded search, or unresolved
- Concrete witness or counterexample
- Negative controls and failure modes
- Exact theorem name, module, commit, build and `#print axioms` audit
- Mathematical interpretation and scope
- Possible relation to other research (optional; label analogies as analogies)
- Next question or reason to stop

Preserve false starts and negative results. Do not add axioms merely to get a green build.

## Completion criteria

- Existing results continue to build.
- New results compile without `sorry`, `admit`, or unreported project axioms.
- Statements of semantic permission and syntactic membership are never conflated.
- Theorems distinguish complete and partial alternatives, finite and infinite name sets, and ambient versus model-valid closure.
- Include actual countermodels when available, not only failed proof search.
- No claim of refuting Kant's philosophical formulations; the target is Kroy's formal reconstruction and what follows from explicitly chosen semantics.
- End the iteration after the first three experiments; revisit the optional generalization only if the results warrant it.

## Possible cross-project relevance (not an objective)

This experiment suite isolates three independent structural transitions:

1. Injective structure-preserving transformations versus many-to-one transformations.
2. Local consistency versus global realizability.
3. Completion in an ambient space versus preservation of an admissible model class.

These may connect to representation identifiability, state invariants, causal grounding, or recursive agency. They may also remain purely logical results. Preserve both possibilities.

**Reference baseline:** Kroy, *Moral Competence*, Part 3, chs. 1–2, especially pp. 213–214 and 217–221, https://doi.org/10.1515/9783110899276 ; the existing `kroy-proof-note.md` and its cited Lean modules. The related 1976 paper is not required for the experiment iteration unless clarifying a technical ambiguity: https://doi.org/10.1515/kant.1976.67.1-4.192

*Status: proposed next experiments. The referenced baseline was reported by the existing proof note; no repository was compiled and no new conjecture was checked in preparing this brief.*
