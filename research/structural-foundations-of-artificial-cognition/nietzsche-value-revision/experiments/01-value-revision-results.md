# N1 · Results

**Result.** The exhaustive search found 20 reversals among 166 accepted two-step paths with an intervening priority switch and a return to the starting priority. Both controls accepted paths and admitted zero reversals. [Brief](01-value-revision-brief.md) · [Executable enumeration](01-value-revision.py)

## Counts

The menu contains 12 ordered pairs drawn from `{0, 1, 2, 3}²` with unequal attributes. The run examined all 1,728 ordered triples, including revisits to the starting option. The required switch-and-return pattern holds on 432 triples. All three regimes use those same 432 candidates.

| Acceptance rule | Accepted paths | Strict endpoint reversals |
| --- | ---: | ---: |
| Current priority at each step | 166 | 20 |
| Starting priority fixed for both steps | 38 | 0 |
| Both pre-move and post-move priorities at each step | 4 | 0 |

A separate enumeration using a precomputed score table reproduced all six counts.

## A concrete reversal

Take `x = (0, 3)`, `y = (2, 0)`, and `z = (0, 2)`. The priority sequence is `A → B → A`.

| Comparison | Priority | Before | After |
| --- | --- | ---: | ---: |
| First move `x → y` | A | 3 | 4 |
| Second move `y → z` | B | 2 | 4 |
| Endpoint comparison `x → z` | A | 3 | 2 |

Both moves pass their current evaluation. The final option is strictly worse by the same score used at the starting state, and that priority has returned at the endpoint.

## Why the controls block reversals

- **Fixed priority.** `(0, 1) → (1, 0) → (0, 3)` passes with fixed A scores `1 < 2 < 3`. Every accepted path consists of two strict increases in the same score. Transitivity gives a strict endpoint increase.
- **Both priorities.** `(0, 1) → (2, 1) → (2, 3)` passes. The first move raises A from `1` to `5` and B from `2` to `4`. The second raises B from `4` to `8` and A from `5` to `7`. More generally, the first move passes the starting priority as its pre-move check, and the second passes the same priority as its post-move check because the priority returns. Those two comparisons compose into a strict endpoint increase.

The counts apply to this finite menu and scoring rule. The two control arguments apply to any transitive strict comparison for the starting priority under the stated two-step checks. The endpoint measure evaluates the chosen option under the starting priority. It supplies no independent judgment of whether changing priorities was justified.

## Lean verification

The [Lean file](N1ValueRevision.lean) represents each option by two levels in `Fin 4` and requires them to differ. `concreteReversal` checks the switch and return, both local improvements, and the strict endpoint reversal for the displayed triple. `concreteReversalScores` checks each score in the table.

`fixedPriority_noReversal` and `bothPriorities_noReversal` prove the control results for arbitrary state and priority types and any natural-number score function. The first proof uses the fixed initial priority across both steps. The second uses the return to the initial priority and needs no assumption that the middle priority differs. `fixedPriority_acceptsReturningPath` and `bothPriorities_acceptsReturningPath` verify the displayed control examples, including a strict switch and return. Lean verifies these witnesses and general control implications. The exhaustive counts come from the Python runs.

The Lean axiom report lists no axioms for the two general control results and only `propext` for the concrete checks.

## Longer returning paths

The both-priority graph on the same menu has 12 vertices and 46 directed edges. Breadth-first search from each initial option checked every reachable endpoint for a return to the initial priority with a strictly lower score under that priority. The search has no path-length cutoff. No returning reversal is reachable, so there is no shortest counterexample.

Lean proves this for every finite length. In N1, focusing on the lower attribute gives the smaller of the two scores at the current option. On an accepted step `x → y`, the priority at `y` strictly prefers `y` to `x`. Its score at `x` is at least the score under `x`’s priority there. Thus the score under the currently selected priority strictly increases along the path. If the endpoint returns to the starting priority, the first and last scores use the same rubric. The general path theorem needs the minimum-score property and the destination priority’s approval on each edge.

`bothPriorityReturningPath_noReversal` is axiom-free. Lean also checks an accepted three-step returning path `(0, 1) → (3, 0) → (2, 1) → (2, 3)` with priorities `A → B → B → A` and current-priority scores `1 < 3 < 4 < 7`. The earlier two-step count and control results remain as recorded above. [Lean path proofs](N1ValueRevision.lean)

### Changing the focus rule

Keep the same options and scores. Use the original focus rule except when the two attribute levels sum to 2, where the rule instead gives priority to the higher attribute. This changes the focus of exactly `(2, 0)` and `(0, 2)` and treats the two attributes symmetrically.

The new both-priority graph has 50 edges. Breadth-first search finds a returning reversal in three moves. Lean verifies the following attribute-swapped version of the search witness.

| Option | Focus | A score | B score |
| --- | --- | ---: | ---: |
| `(2, 0)` | A | 4 | 2 |
| `(3, 0)` | B | 6 | 3 |
| `(0, 2)` | B | 2 | 4 |
| `(0, 3)` | A | 3 | 6 |

Both scores improve on the first and last moves. The middle move uses B at both ends and raises B from 3 to 4. The path returns to A with an endpoint drop from 4 to 3. `returningReversal_requires_three_steps` proves the lower bound for arbitrary focus and scoring functions. Zero moves leave the score equal, and every edge of a returning path of one or two moves must pass the starting priority. `threeStepReturningReversal` attains the bound on the original menu.

Some restriction on focus is therefore needed for a guarantee over all focus rules. Minimum-score focus is sufficient. Lean also verifies that a constant priority prevents reversals, even though a constant A priority need not select the minimum score, as `(2, 0)` shows. [Lean counterexample and lower bound](N1ValueRevision.lean)

### Exact classification of focus rules on this menu

Keep the menu and both scores fixed, and allow any deterministic assignment of focus A or B to each option. Lean proves `returningSafe_iff_two_patterns_absent`. A rule admits a returning reversal **exactly when it matches one of these two assignments**. Focus at unlisted options is unrestricted.

| Forbidden assignment | Focus A at both | Focus B at both | Accepted reversal |
| --- | --- | --- | --- |
| 1 | `(2, 0)`, `(0, 3)` | `(3, 0)`, `(0, 2)` | `(2, 0) → (3, 0) → (0, 2) → (0, 3)` |
| 2 | `(3, 0)`, `(1, 3)` | `(3, 1)`, `(0, 3)` | `(3, 0) → (3, 1) → (0, 3) → (1, 3)` |

The all-length reduction uses only the two-priority structure. Split a returning path into segments between consecutive visits to its starting priority. A reversal requires at least one segment to lower the starting-priority score. Any such segment must leave that priority and later return. Its interior uses only the other priority, so a nonempty interior run of steps can be compressed by strict transitivity into one step. A segment with a single interior state already obeys the two-step control. Thus any returning reversal yields a three-step reversal, even when the original path is longer. Lean checks this reduction without using the numeric menu.

For the menu-specific step, Lean checks the score inequalities for all bounded coordinates. It finds two path shapes starting at A. Swapping the attributes produces the paths starting at B and gives the same two assignments in the table. Lean checks that each assignment admits a three-step returning reversal. The prior lower bound excludes shorter reversals. The final classification theorem uses only `propext` in the axiom report. [Lean characterization](N1ValueRevision.lean)

The two assignments disagree at `(3, 0)` and `(0, 3)`, so they are disjoint. Each fixes four options and leaves eight flexible, giving `2 × 2⁸ = 512` unsafe rules and `2¹² − 512 = 3,584` safe rules. The Python run independently checks reachability for all 4,096 assignments and agrees with the classification on each one.

### Which two-priority menus are safe for every focus rule?

Lean proves `allFocusRules_safe_iff_noCrossedChains`. For any menu with natural-number scores A and B, every deterministic focus rule is safe under the two-priority control **if and only if** there are no four options `x, y, z, w` with both strict chains below.

```text
B(x) < B(y) < B(z) < B(w)
A(z) < A(w) < A(x) < A(y)
```

In increasing B-score order, the A-score ranks of those four options are `3, 4, 1, 2`. Other options and score ties elsewhere are allowed. The theorem concerns finite paths and assumes no bound on the size of the menu. [Lean characterization](N1ValueRevision.lean)

If the chains exist, give `x` and `w` focus A and `y` and `z` focus B. They are distinct by the B chain, so this defines a consistent focus assignment. Both scores rise on `x → y` and `z → w`, and B rises on `y → z`. The path returns to A with `A(w) < A(x)`. Conversely, the general reduction gives a three-step reversal from any returning reversal. On those three steps the middle edge must be judged by the other priority at both ends, because any check under the starting priority there would force all three steps to improve under that priority. The resulting inequalities are the two strict chains. If the reversal starts under B, exchanging the two ordered pairs of options puts it in the same form.

This separates the menu-level question from the earlier classification of focus assignments on N1. The two forbidden assignments there arise from the two crossed chains supported by its scores. The general theorem uses the earlier three-step reduction and classical choice of focus on arbitrary states. The axiom report lists only standard Lean axioms.

Run from the repository root.

```sh
python3 research/structural-foundations-of-artificial-cognition/nietzsche-value-revision/experiments/01-value-revision.py
lake env lean research/structural-foundations-of-artificial-cognition/nietzsche-value-revision/experiments/N1ValueRevision.lean
```
