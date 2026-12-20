# N1 · Two revisions and a return to the starting priority

**Question.** Can two successive choices each improve on the current option under the current priority, return to the starting priority, and end at an option the starting priority ranks strictly below the initial one? Will requiring each move to pass both the pre-move and post-move evaluations rule out that failure? [Literature review](../literature-review.md)

**Status.** Completed with the definitions below. [Results](01-value-revision-results.md)

## Model

An option is a pair `x = (xA, xB)` with attributes in `{0, 1, 2, 3}`. Require `xA ≠ xB`; this keeps the priority rule symmetric without a tie convention. At a state `x`, the priority `focus(x)` is the attribute with the lower level. Define scores for the two priorities by

```text
score A (xA, xB) = 2*xA + xB
score B (xA, xB) = xA + 2*xB
local x y        = score (focus x) y > score (focus x) x
```

Each step may propose any option in the same fixed menu. If it passes the test, it becomes the new state, which determines the next priority by the same rule. The focus update is automatic and fixed throughout the model. Passing the test approves the move under the current score. The model includes no separate deliberation about adopting the next priority.

## Hypothesis and controls

- **Primary search.** Exhaust all ordered triples `(x, y, z)` satisfying `local x y` and `local y z`, with `focus x ≠ focus y` and `focus x = focus z`. Test whether any satisfy `score (focus x) z < score (focus x) x`. The hypothesis is that such a triple exists. The comparison uses the same rubric at both endpoints and compares distinct options by a strict inequality.
- **Fixed-priority control.** Use the same candidate triples with the same focus pattern, but freeze the starting priority for both acceptance checks. Prove that two strict improvements cannot end below the starting option by that priority. Strict transitivity gives the baseline.
- **Two-priority control.** Keep the same focus update, and require each edge `x → y` also to strictly improve under `focus y`. Test that at least one accepted path changes priority and returns under the stronger rule. Prove that none of those paths reverses. On a returning path, the starting priority is used for the first step’s pre-move check and the second step’s post-move check. The resulting two inequalities can be composed without any assumption about the middle priority.

Report the number of accepted returning paths and the number of reversals separately for the main search and both controls. If there is a reversal, record one triple and show both local score comparisons and the endpoint comparison. If the search is empty, report which class of paths was empty or which test rejected all candidates. Keep the menu and weights fixed for the first run.

## Deliverable and scope

Use a finite enumeration as the executable check. A Lean follow-up can verify a concrete witness, if found, and prove the two control implications by transitivity. Keep the full count distinct from any theorem covering arbitrary score scales. Record the definitions, result, and limitations next to this brief.

The experiment tests whether a specified form of local improvement composes when the priority changes with the adopted option. It does not decide whether a revision is justified, whether reflective endorsement is sufficient, or whether a value system can revise the rule by which priorities themselves are generated. Stop after the two-step test and its controls.
