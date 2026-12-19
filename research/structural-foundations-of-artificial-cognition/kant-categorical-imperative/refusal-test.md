# Kroy’s equivalence and the refusal test

19 December 2026 · [Research brief](kant_categorical_imperative_research_brief.md) · [Literature review](literature-review.md)

## Kroy’s proof

Kroy’s *Moral Competence*, Part 3, chapter 2, §§2–5, states two conditions. I1 universally generalizes a permission by substituting for an individual name. I2 closes the set of a world’s deontic alternatives under bijective renamings of individual names. The argument works with model sets in Hintikka’s style. Possibility at an alternative supplies permission, and truth at every alternative supplies obligation. The proof discussed here is the book’s proof on pp. 217–223. The 1976 journal article was unavailable, so its formulation remains unverified. [Publisher record](https://www.degruyterbrill.com/document/doi/10.1515/9783110899276/html) · [Searchable book text, “The Formalization of the Imperative”](https://www.scribd.com/document/824396730/Moral-Competence-An-Application-of-Modal-Logic-to-Rationalistic-Psychology-Moshe-Kroy-Z-Library)

The forward direction uses consequences D4 and D5 of I1. Kroy abstracts all the named individuals out of an obligation by quantifying over them, transfers the resulting name-free formula to the permuted model set, and instantiates it there to recover the obligation and its fulfilment. He also uses inverse renaming to transport the requirement that obligations hold within an alternative. This explains why the proof appeals to unrestricted instantiation and to conditions on deontic alternatives, beyond symmetry in the everyday sense. The Lean fragment checks the related semantic transport principle for a fixed set of alternatives. For any given renaming, closure of the alternatives under that renaming is equivalent to permission transport for every claim about the resulting name assignment. The fragment does not embed Kroy’s full quantified deontic calculus.

The reverse direction has a specific gap on the unrestricted reading of I1. At the step between lines 24 and 25 in his proof on p. 221, Kroy swaps names *a* and *b* throughout a formula and identifies the result with replacing only *b* by *a*. When *a* also occurs in the formula, those operations can behave differently. For example, swapping the names in *a ≠ b* yields *b ≠ a*. Replacing only *b* by *a* yields *a ≠ a*.

[The Lean check](Kant/Kroy.lean) uses two distinct individuals and admits the injective valuations of the two names. The admissible valuations are closed under every bijective renaming. The distinctness claim is permitted before and after a swap, and its single-name substitution is impermissible. This is a countermodel to the unrestricted reverse implication in the fixed-domain semantic fragment. It illustrates precisely why that proof step needs a side condition. In the two-name fragment a one-name formula can be transported by a swap without collapsing another name, and Lean checks that restricted result too. An audit of the complete printed calculus would also need to check its rules for names and quantifiers against the original typesetting.

## A causal model of the opportunity to refuse

[The Lean model](Kant/Refusal.lean) uses an organizer and a participant. An organizer who adopts the policy ties primary access to a necessary service to joining a shared project. A participant may physically decline in either institution. Refusal is meaningful in this model when the participant can decline **and keep access to the service**. The project completes when the organizer adopts and the participant joins. Actual adoption starts with the organizer alone. Universal adoption sets both roles to adopt the same role-dependent policy.

The model distinguishes three inputs.

| Input | Alternatives |
| --- | --- |
| Institution | An exclusive provider, or a reciprocal institution in which adoption by the participant opens a second route to access. |
| Roles considered in willing | The organizer role alone, or both affected roles. |
| Necessary condition tested in willing | The ability to obtain access with some choice, or the ability to retain access while declining. |

Loss is computed by comparing access on decline under the given policy with access on decline after the organizer’s adoption is disabled. That intervention keeps the institution and the participant’s adoption fixed. In the actual profile, both institutions exhibit the loss. In the universal profile, the loss persists exactly when there is no reciprocal route. The project remains achievable by joining in the universal profile, so the negative verdict in the strict case comes from the protected choice rather than the failure of the organizer’s project.

## Checked results

Lean proves the exact criterion in this family. Universal willing fails **if and only if** the causal loss persists after universal adoption, the participant role is covered by the will test, and the test requires access while declining. The audit evaluates all eight input combinations. Seven allow universal willing. These are the strict case and its three single-change controls.

| Institution | Roles considered | Necessary condition | Universal willing |
| --- | --- | --- | --- |
| Exclusive | Both affected roles | Access while declining | Fails |
| Reciprocal | Both affected roles | Access while declining | Passes. Common adoption restores the option despite the actual loss. |
| Exclusive | Organizer only | Access while declining | Passes. The loss persists in the omitted participant role. |
| Exclusive | Both affected roles | Access with some choice | Passes. Joining still provides access despite the persistent loss on decline. |

The choice rules compute the availability of refusal independently of the will test. The exact necessity claim ranges over this two-role family. The choice of protected commitment and the inclusion of affected roles remain normative or interpretive premises. The reciprocal route is a causal premise about this institution. Neither the definition of meaningful refusal nor the computed verdict settles Kant’s full Formula of Humanity. O’Neill’s earlier forward argument makes impaired agency a point of contact between the formulas. The Lean example isolates when one specified impairment reaches the particular universal-will test used here. [O’Neill, Kant: Rationality as Practical Reason, pp. 106–107](https://academic.oup.com/edited-volume/34534/chapter-abstract/292950325)

Run from the workspace root with the pinned Lean toolchain.

```sh
lake build
lake env lean research/structural-foundations-of-artificial-cognition/kant-categorical-imperative/Audit.lean
```
