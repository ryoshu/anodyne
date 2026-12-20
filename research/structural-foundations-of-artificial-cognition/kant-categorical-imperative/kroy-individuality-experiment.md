# Experiment 1 · Does unrestricted I1 collapse individuality?

Lean proves that unrestricted I1 excludes permission to distinguish any two names. Under full truth semantics for identity and permission, this forces all names to co-denote at each accessible world. A reflexive one-individual model satisfies all 18 encoded conditions and I1, and contains a permission involving two different names. [Experimental brief](kroy_next_steps_experimental_brief.md) · [Lean proofs](Kant/KroyIndividuality.lean)

## Syntactic result

`no_permitted_inequality` works with partial model sets. If `P(a ≠ b)` is a member, apply I1 to occurrences of `b` and instantiate the resulting universal formula with `a`. The permission witness rule then gives an alternative containing `a ≠ a`, which the self-identity rule excludes. The only rules used besides I1 are universal instantiation, permission witnesses, and self-identity. The proof covers `a = b` as well as syntactically distinct names. `denies_inequality_of_decision` derives membership of `¬P(a ≠ b)` when the evaluation world decides that permission.

## Domain-size assumptions

1. **Co-denotation at an accessible world.** Suppose distinct denotations there make the corresponding inequality a member. Suppose also that a witness for that inequality at an alternative gives membership of its permission at the evaluation world. Then `accessible_names_codenote` proves that every pair of names denotes the same individual. Full truth semantics supplies both bridges. Under the printed rules, deciding the relevant permission also supplies the second bridge, via `possible_iff_permission_of_decision`.
2. **At most one individual.** Co-denotation plus surjectivity of the name interpretation gives `Subsingleton` by `domain_subsingleton_of_name_coverage`. The result concerns the accessible world. An evaluation world enters this conclusion when it is itself accessible.
3. **Exactly one individual.** `accessible_domain_exactly_one` uses the denotation of name `0` as an inhabitant. With total designation and this nonempty name language, no separate inhabitedness assumption is needed. Lean also verifies another route to the same conclusion. Once names co-denote, truth of `∃x (x ≠ 0)` in a domain with a second individual would trigger Kroy’s existential witness rule. The named instance would contradict co-denotation under sound identity semantics. This route uses full truth for the relevant existential and soundness of named inequalities in place of an explicit coverage premise. Here `0` is a name, and its denotation need not be a number.

## Controls and scope

- **One individual with many names.** `oneIndividual_control` checks the complete truth model over one individual, its nonempty accessibility relation, and I1. In particular it contains `P(0 = 1)`, where `0` and `1` are distinct names that co-denote.
- **Empty and partial model sets.** Empty sentence sets satisfy all encoded rules and I1 with either empty or nonempty accessibility. With nonempty accessibility the example still omits both `P(0 ≠ 1)` and its negation.
- **Unnamed individuals.** `unnamed_individual_control` checks at the denotation layer that all names can co-denote in a two-element domain when coverage is dropped. This control specifies a denotation map. The separate existential-witness theorem explains why the same configuration fails the full-truth witness conditions.
- **Equality-free formula.** `binary_diagonal_permitted` checks that I1 carries `P R(a,b)` to `P R(a,a)` for a binary predicate symbol. A contradiction needs an independent constraint such as irreflexivity. The Lean theorem concerns formula membership.
- **Baseline.** The existing I2 countermodel permits an inequality between genuinely distinct individuals. The axiom audit includes this baseline and the new results. The optional general semantic converse is outside this experiment. [Baseline model](Kant/KroyModelSet.lean) · [Axiom audit](Audit.lean)

The build and audit run from the repository root with `lake build` and `lake env lean research/structural-foundations-of-artificial-cognition/kant-categorical-imperative/Audit.lean`. The starting commit is `539bc6a`.
