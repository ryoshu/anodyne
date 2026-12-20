# Experiment 2 · Does unrestricted I1 imply I2?

Lean refutes I1 ⇒ I2 under Kroy’s 18 encoded model-set conditions, both with an empty permission record and with a name-bearing permission that generalizes. Lean also proves the implication under a decision condition on permissions for named inequalities. In that case every deontic alternative contains equality for every pair of names, so its own sentence set supplies the renamed image. [Experimental brief](kroy_next_steps_experimental_brief.md) · [Lean proofs](Kant/KroyForward.lean)

## Audit of pp. 219–220

Write `w` for the evaluation set, `v` for its alternative, and `f(v)` for the renamed candidate. Kroy checks three obligation conditions for the proposed edge. The printed clauses C.O*, C.OO*, and C.o constrain edges already present in a model system. Their statements give necessary conditions for the edge. [Kroy, pp. 209–214, 218–220](https://www.scribd.com/document/824396730/Moral-Competence-An-Application-of-Modal-Logic-to-Rationalistic-Psychology-Moshe-Kroy-Z-Library)

| Lines | Move and assumption |
| --- | --- |
| 1–3 | Start with `v` accessible from `w` and form `f(v)`. Being a model set, being a member of this system, and being accessible from `w` are separate requirements. Footnote 6 illustrates preservation of the conjunction rule under renaming. The quantified and modal rules also require witnesses and relations. |
| 4–8 | For an obligation at `w`, use C.OO* on the existing edge to carry it to `v`. Apply D4 there, rename the name-free generalization, and instantiate it at `f(v)` to recover the obligation. The instantiation uses C.U at the candidate. |
| 9–12 | Use D5 at `w` and C.O* on the existing edge to put a quantified content formula in `v`. Rename and instantiate it at `f(v)` to recover fulfilment. This again uses C.U at the candidate. |
| 13–17 | Start with an obligation in `f(v)` and use D4 there. Pull the name-free result back to `v`, then use C.o on the existing incoming edge and C.U to recover the inverse-renamed content. Transport it forward again. Applying D4 at the candidate requires justification because I1 is assumed over the given model system. |

There is also a dependency to check before using D4 and D5. D4 depends on D2, and D5 on D3 and D2. In the printed proof of D2, line 7 of the appendix treats abstracting the witness name after substitution as equivalent to abstracting the original name. If the witness name already occurs, the two can differ. For `p = (a ≠ b)`, replacing `a` by `b` and then abstracting `b` gives `x ≠ x`, while abstracting only `a` gives `x ≠ b`. This flags a proof step, and the Lean countermodel below establishes failure of I1 ⇒ I2 independently of the status of those derived rules. [Kroy, pp. 224–226](https://www.scribd.com/document/824396730/Moral-Competence-An-Application-of-Modal-Logic-to-Rationalistic-Psychology-Moshe-Kroy-Z-Library)

## Checked partial countermodels

Use two unary predicates, `R` and `Q`. The root's alternatives are the set of all `R(n)` and the set `{R(0), R(1), Q(2)}`. Swapping names `1` and `2` produces `{R(0), R(2), Q(1)}`. Both names occur in the original set, so the swap is a bijection even on its occurring names. The renamed set is a member of the system, and it satisfies all three obligation checks because the root and candidate contain no obligations. The root has no edge to it. Lean checks the exact renamed image and the absent edge separately.

- `vacuous_counterexample` starts with no permissions. The root still has nonempty accessibility.
- `nonvacuous_counterexample` includes `P R(n)` for every name and `∀x P R(x)` at the root. The all-`R` alternative witnesses the permissions, and instantiating the generalization gives the recorded permissions. I1 applies to a genuinely name-bearing permitted atom. The root leaves permissions involving `Q` undecided, and the asymmetric alternative still has no accessible renamed image.

## When I1 does imply I2

`I1_implies_I2_of_permission_decisions` needs only a decision on `P(a ≠ b)` at either endpoint of each deontic edge, for each name pair. Experiment 1 excludes positive membership under I1, so the decision supplies `¬P(a ≠ b)`. C.-P yields `O¬(a ≠ b)`. If the decision is at the source, C.O* transports the content to the target. If it is at the target, C.o supplies the content there because that target has an incoming edge. Double-negation elimination gives `a = b` in the target. Identity substitution then preserves membership, and the existing finite-renaming proof extends this to arbitrary bijections. Each alternative is its own image, without assuming compactness or adding edges. [Experiment 1](kroy-individuality-experiment.md) · [Lean proofs](Kant/KroyForward.lean)

Complete alternatives suffice even when the sources are partial. Complete source worlds likewise suffice even with partial alternatives. Completeness at every world implies both conditions. In full truth semantics with rigid identity and naming coverage the collapse also yields the one-individual conclusion from Experiment 1. The theorem identifies why I2 follows under those assumptions. The partial countermodels identify what the obligation checks alone leave undetermined.

The starting commit is `539bc6a`. The project build and `Audit.lean` check the results using the pinned Lean toolchain. [Axiom audit](Audit.lean)
