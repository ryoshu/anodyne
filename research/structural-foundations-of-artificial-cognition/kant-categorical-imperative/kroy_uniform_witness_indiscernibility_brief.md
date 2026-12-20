# Kroy · Uniform witnesses and indiscernibility
## Experiments 4–5 — existential witnessing under global closure

**Purpose:** Finish the current Kroy branch with two tightly scoped formal experiments. Characterize which constraints allow a family of locally compatible theories to remain admissible after closure, and test whether imposing those constraints together with strong symmetry rules restricts the qualitative distinctions a model can represent.

This is an experimental brief, not a publication plan. Neither new target is required to be original or to connect to the wider research program. Preserve useful negative results.

## Baseline to preserve

The existing `kroy-pattern-closure-experiment.md` reports machine-checked results in `Kant/KroyPatternClosure.lean` and related modules:

1. Fresh semantic permission transport is equivalent to permutation invariance of ambient finite-pattern closure, under the stated completeness and model-set assumptions.
2. The earlier complete-alternative countermodel shows this does not entail invariance of the actual alternatives unless the required closure condition holds.
3. A symmetric family whose world n has exactly one individual satisfying R, named n, has a complete, consistent finite-pattern limit theory containing ∃x R(x) but no named witness. The limit violates Kroy's existential witness condition C.E.

Rerun these results and inspect the exact definitions before starting. Reuse the existing syntax, renaming action, model-set rules, closure, and shared unary semantics. Avoid redesigning the entire system.

## Shared notation and scope

- N: name type; infinite for Experiment 5.
- Sent: finitary closed sentences in the existing language.
- A: set of deontic alternatives at a specified evaluation world.
- T ∈ A: a sentence set, not a priori a standard first-order model.
- φ(x): a formula with only the indicated free variable (other parameters, if any, are named constants).
- Eφ: the closed existential sentence ∃x φ(x).
- Wφ(a): the capture-avoiding closed instance φ(a).

C.E for T means that every Eφ in T has at least one Wφ(a) in T.

Define Closure(A) as in Experiment 3: T belongs to Closure(A) iff every finite set/list of sentences has a witness V ∈ A agreeing with T on both membership and nonmembership.

Keep three properties distinct:

- **Completeness:** for each sentence p, p or ¬p belongs to T.
- **Joint compactness:** any (possibly infinite) set of sentences, all of whose finite subsets have a common witness in A, is contained in one member of A.
- **Finite-pattern closedness:** Closure(A) = A in the specified ambient space.

In this brief, mathematical expressions and theorem names are specifications; adapt to the existing Lean API. Do not imply a proof has been completed.

---

# Experiment 4 — Uniform finite witnesses

**Question:** Exactly when does C.E survive ambient finite-pattern closure?

## 4.1 Candidate characterization

Define the uniform finite witness property (UFW):

    UFW(A) :=
      for every existential template φ,
        there is a finite set F ⊆ N such that
          for every T ∈ A,
            Eφ ∈ T → ∃ a ∈ F, Wφ(a) ∈ T.

F may depend on φ and A; it must not depend on the individual alternative T. If no alternative contains Eφ, F may be empty. Do not strengthen this into a single finite set witnessing every existential formula.

Define:

    WitnessClosed(A) :=
      for every T ∈ Closure(A), CE(T).

**Target 4A:**

    UFW(A) ↔ WitnessClosed(A)

State exactly which ambient compactness or countability assumptions the reverse direction requires in Lean. The equivalence is about C.E alone, not preservation of all 18 Kroy model-set conditions. The signed finite-pattern definition makes completeness of A unnecessary for the basic UFW ⇒ WitnessClosed lemma; test whether the full characterization can likewise avoid completeness.

## 4.2 Proof paths

### Forward: UFW ⇒ C.E holds at every limit

Suppose T is in Closure(A), Eφ belongs to T, and no Wφ(a) belongs to T. Choose the finite witness set F for φ.

The finite probe consisting of Eφ and all Wφ(a) for a ∈ F must be matched by an alternative V ∈ A. Then Eφ belongs to V but no Wφ(a) for a ∈ F does, contradicting UFW.

This uses only the signed finite-pattern closure definition. Implement it first.

### Reverse: C.E holds at every limit ⇒ UFW

Preferred compactness argument:

- View the ambient sentence-set space as the product of two-point discrete membership spaces, one coordinate per sentence.
- Each sentence-membership cylinder is clopen. Closure(A) is closed, hence compact in the compact ambient product.
- For a fixed φ, the subspace K = Closure(A) ∩ [Eφ] is compact.
- If every member of Closure(A) satisfies C.E, the cylinders [Wφ(a)] cover K.
- A finite subcover gives the finite F; restrict back to A.

Equivalent contrapositive formulation: if no finite F suffices, every finite collection of signed requirements Eφ present and Wφ(a) absent has a witness in A. Compactness of the ambient closure yields a limit meeting all requirements, contradicting C.E.

The reverse is not merely the definition of finite-pattern closure: it needs a compactness argument establishing a common limit of all the compatible signed constraints.

Implementation options:

1. Use Lean/Mathlib compactness of the Boolean product topology, explicitly connect it to the existing elementary closure definition, and audit once.
2. If simpler in the current countable syntax, enumerate sentences and progressively choose worlds satisfying longer witness-avoidance requirements, then diagonalize to a limit with eventually constant membership for each sentence. Ensure the diagonal subsequence has indices tending to infinity, so each witness exclusion eventually persists. Audit choice/countability assumptions.

Prefer the smaller faithful proof. Do not use an unexplained compactness axiom. Keep the abstract forward lemma independent of the chosen reverse proof.

### Alternative lemma for existing joint compactness

Under complete, consistent alternatives and C.E:

    JointCompact(A) → UFW(A).

If no finite witness set works, each finite subset of the positive sentence set {Eφ} ∪ {¬Wφ(a) | a ∈ N} is contained in some alternative (use completeness to turn absent instances into their negations). Joint compactness gives an alternative containing the entire set. C.E supplies an instance and consistency prohibits its negation.

This is simpler than the full characterization and lets Experiment 5 proceed even if the ambient compactness proof needs more work.

Do NOT claim the converse UFW ⇒ JointCompact: UFW only controls existential witnessing; other closure requirements can fail.

## 4.3 Controls

| Case | Expected behavior / purpose |
|---|---|
| Existing singleton-R family | C.E holds in every actual member. UFW fails: for each finite F choose n outside F. The established limit violates C.E. |
| Empty family or no Eφ possible | UFW is vacuous; no spurious requirement for a nonempty finite set. Discuss separately from nonempty deontic alternatives. |
| Finite family of complete legal alternatives | For each φ choose one witness per alternative containing Eφ. The finite family is closed in the ambient membership topology and UFW holds. |
| Finite name type with valid C.E | Use all names as F. A control for the dependence on an infinite witness supply. |
| Incomplete theories | The basic signed-pattern argument should not require that nonmembership imply negation. The simpler joint-compactness argument does rely on completeness (or an appropriate decision condition). |
| Existing finite-perturbation family | Test whether C.E remains true in closure for selected templates only; do not infer global UFW from atomic R alone. Use quantified/disjunctive templates to challenge the property. |

Verify all statements, including controls, against the existing semantics. If a stronger candidate fails, preserve the counterexample and weaken precisely.

## 4.4 Deliverable

Suggested module: `Kant/KroyUniformWitness.lean`.

Suggested theorem names:

- `uniformWitness_implies_closureCE`
- `closureCE_implies_uniformWitness`
- `uniformWitness_iff_closureCE`
- `jointCompact_implies_uniformWitness`
- `singletonFamily_not_uniformWitness`

Record the actual assumptions, whether the reverse theorem required countability or general compactness, and its trusted-base audit. If only the forward and joint-compact lemmas are completed, mark the full iff unresolved.

---

# Experiment 5 — Indiscernibility under compact symmetry

**Question:** Do global permutation symmetry, joint compactness, and named existential witnessing together preclude qualitative variation among individuals?

The proposed result follows a different route from the earlier I1 individuality-collapse conjecture. Do NOT use I1. The object of investigation is the repaired/global symmetry regime and its additional compactness assumptions.

## 5.1 Primary theorem: name-free unary homogeneity

Let N be infinite. Let A be a family of complete, consistent alternatives satisfying C.E (and quantifier instantiation/dual-negation rules as needed), closed under arbitrary name permutations.

Suppose A additionally satisfies joint compactness, or UFW from Experiment 4.

For any name-free formula φ(x) with only x free:

    For every T ∈ A,
      not (there exist a,b ∈ N such that
             Wφ(a) ∈ T and ¬Wφ(b) ∈ T).

**Equivalent formulation under completeness:**

    Any two named individuals in the same alternative agree on
    each such parameter-free unary definable property.

The target needs more than the bare existential-introduction direction of model-set syntax. To infer Eφ from Wφ(a) in a complete theory, use the encoded dual quantifier/instantiation rules plus completeness and consistency (or explicitly invoke truth semantics). Do the same for E(¬φ). Verify that renaming a name-free template leaves its existential sentence fixed, and commutes with instantiation.

**Semantic corollary (separate):** If every element of an alternative's domain has a denoting name, the result applies to all individuals in that domain. Without this naming assumption, only conclusions about named individuals are justified.

Call this *unary definable homogeneity* in theorem statements. The informal label "indiscernibility collapse" is not an assertion that Leibniz's identity of indiscernibles holds, that all individuals are equal, or that structures lack nontrivial relations.

## 5.2 Candidate proof via uniform witnesses

Assume some T contains a positive instance and a negative instance of φ. Then, under the appropriate rules, both Eφ and E(¬φ) belong to T.

By UFW, choose finite witness sets F+ and F− for the two respective templates.

Because N is infinite and T is complete and consistent, at least one of the following sets is infinite:

    Y+ = {a : Wφ(a) ∈ T}
    Y− = {a : ¬Wφ(a) ∈ T}.

If Y− is infinite, choose a permutation π of N whose image of F+ lies inside Y−. The theory π⁻¹(T) lies in A by permutation closure. Eφ is unchanged by π, but none of its possible witnesses in F+ is present in π⁻¹(T). This contradicts UFW.

If Y+ is infinite, apply the dual argument to F− and E(¬φ).

An empty finite witness set is already impossible when the corresponding existential belongs to a member of A. Account for that case explicitly.

To construct π, show that any injection of a finite set of names into an equally sized selected set extends to a permutation of N, e.g. via the repository's prior finite-support permutation machinery. Do not assume arbitrary many-to-one substitution is a permutation.

This gives:

    CompleteConsistent(A) ∧ CE(A) ∧ PermutationClosed(A)
    ∧ JointCompact(A) ∧ Infinite(N)
      → UnaryHomogeneous(A)

where any additional applicable syntactic laws are stated explicitly. Prefer first proving the result with UFW as the assumption, then using the joint compactness lemma. No ambient topology proof is needed for this route.

## 5.3 Stronger finite-support result (optional, after primary theorem)

Let φ(x) have a finite set S of named parameters. Assume A is invariant under all permutations fixing S pointwise (not necessarily under all permutations).

Let F be a uniform finite witness set for Eφ. For any T ∈ A with Eφ present but no witness among S, define k = |F \ S|. Under completeness and consistency, there must be strictly fewer than k names outside S at which φ fails.

If k = 0, the described T is impossible. Otherwise, if k distinct failing names existed outside S, a permutation fixing S could move F \ S onto those failures, contradicting UFW in the permuted theory.

This is a candidate quantitative statement: where no parameter itself witnesses the formula, the number of counter-witness names outside the support is uniformly bounded.

For S = ∅, a permitted existential instance forces all but finitely many names to satisfy its template. Applying the same conclusion to its negation shows why mixed positive/negative instances are impossible in an infinite name type.

**Caution:** the bound is on names, not distinct domain elements; co-reference changes interpretation. Do not extend the name-free theorem arbitrarily to formulas with fixed parameters. For example x = a distinguishes individuals perfectly well in a pure equality world.

## 5.4 Independence and countermodels

| Remove or alter | Suggested control |
|---|---|
| Joint compactness / UFW | Existing singleton-R family: both R and ¬R hold of individuals in every alternative, but unbounded witnesses and invalid limits remain. |
| Full permutation symmetry | Take a fixed complete world with R true of exactly one named individual, necessarily compact as a singleton family; it is not invariant under arbitrary permutations. |
| Infinite name supply | Use two names denoting distinct individuals, worlds with R true of exactly one, and all symmetric alternatives. Complete legal finite family, joint compactness, permutation closure, mixed R. |
| Named witnessing / naming coverage | Distinguish syntactic homogeneity among names from properties of unnamed elements. A free-witness semantics may admit a world invisible from the existing names; explicitly state what replaces C.E. |
| Name-free restriction | Pure equality with rigid distinct names: φ(x) = (x = a) distinguishes a from b despite global name symmetry of the family. Permuting the parameter changes the formula. |
| Scope of homogeneity | Pure equality with infinite distinct names in one symmetric reflexive world. Verify joint compactness, unary homogeneity, and a true inequality a ≠ b. This refutes any interpretation that the theorem forces numerical identity. |
| Within-world vs across-world distinction | A finite family with R true of all individuals in one world and none in another, with symmetric accessibility. Both worlds can be valid; unary homogeneity does not enforce agreement across alternatives. |

Where a control extends the original language or name-type assumptions, implement separately and note that the original fixed-Nat encoding cannot express it directly. Do not fake finite-name tests by assuming unused names cease to exist.

## 5.5 Deliverable

Suggested module: `Kant/KroyIndiscernibility.lean`.

Suggested theorem names:

- `uniformWitness_symmetry_implies_unaryHomogeneous`
- `jointCompact_symmetry_implies_unaryHomogeneous`
- `supportFixed_symmetry_boundsCounterwitnesses` (optional)
- `unaryHomogeneous_not_individualityCollapse`

If the main statement fails under the actual model-set rules, find the missing bridge rule or a machine-checked countermodel. Keep weaker variants separate and avoid adding substantive assumptions without identifying them.

---

## Cross-experiment results matrix

Complete the following in the repository after verification (not before):

| Model family | Complete | C.E | Symmetric | Joint compact | UFW | Closure preserves C.E | Unary homogeneous |
|---|---|---|---|---|---|---|---|
| Existing singleton-R | Yes | Yes | Yes | No | Expected no | No (baseline) | No |
| One pure equality world, infinite distinct names | Check | Check | Check | Check | Check | Check | Check |
| One asymmetric R-world | Check | Check | No | Check | Check | Check | No |
| Finite-name symmetric R-worlds | Check | Check | Check | Check | Check | Check | No (infinite-name condition absent) |
| All-R / no-R symmetric alternatives | Check | Check | Check | Check | Check | Check | Check (each alternative) |

Rows are candidate test outcomes except where already explicitly reported by the existing experiment.

## Build and experimental record

- Reuse the pinned Lean toolchain and current repository structure.
- Run `lake build` and the existing full `Audit.lean`; append new headline theorems to the audit.
- No `sorry`, `admit`, unreported project axioms, or renaming a hypothesis into a theorem.
- For every theorem record the precise statement, assumptions, proof dependencies, and model class.
- Distinguish verified results, conjectures, countermodels, failed proof attempts, and mere semantic interpretations.
- Preserve old experiments unmodified except for justified shared refactoring.
- Run the noncollapse controls, especially the pure-equality model with multiple distinct individuals.
- Record whether the finite witness characterization is established via general compactness or only for a specific language class.

## Interpretation and stopping rule

Experiment 4 asks whether an infinitary admissibility property can be characterized by a uniform finite resource (a witness budget). Experiment 5 asks what strong global symmetry and that resource constraint imply about within-world qualitative diversity.

Even if successful, these are conditional results in Kroy-style formal semantics. They do not refute Kant, establish a general theory of persons, or identify a categorical imperative with a symmetry group. Their relevance to other structural research threads remains a question.

Possible broader connection: the difference between local compatibility, global completion, and preservation of admissible structure is worth tracking independently of any theory of artificial cognition.

Finish these two experiments, write the result summaries, and pause this branch. The finite-support bound is optional; do not launch a larger Kantian formalization from it unless a later independently motivated question warrants that work.

**References:** The existing experiment 3 note and modules; Kroy, *Moral Competence*, Part 3, ch. 1 §§7–8, https://doi.org/10.1515/9783110899276. The targets are mathematical extensions of the supplied experiment, not statements attributed to Kroy. No new Lean proofs, independent code audit, or novelty search were performed for this brief.
