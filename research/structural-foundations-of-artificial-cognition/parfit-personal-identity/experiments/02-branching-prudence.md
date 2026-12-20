# P2 · Prudential concern and dynamic consistency under fission and fusion

**Result.** Pre-fork and post-fork preferences over local sub-plans are dynamically consistent **if and only if** the pre-fork caring weights on the downstream leaves are proportional to the post-fork caring weights (`dynamicallyConsistent_iff_proportional`), and any failure of proportionality yields an explicit two-leaf trade with a **strict preference reversal** (`strict_reversal_of_not_proportional`). This creates a sharp structural split between fission (trees) and fusion (reconvergent diamonds): unnormalized equal-leaf concern stays dynamically consistent on every DAG but falls to clone-stuffing, whereas normalized branch-splitting concern is splitting-invariant and dynamically consistent on every tree yet breaks on **every** asymmetric diamond merge under **any** strictly positive edge-weight kernel. [Literature review](../literature-review.md) · [P1 results](01-branching-identity-results.md) · [Executable search](02-branching-prudence.py) · [Lean proofs](P2BranchingPrudence.lean)

## Model

An agent at stage `u` evaluates a local payoff change `Δ : Fin m → Int` on the `m` terminal leaves reachable from a downstream stage `v` via `eval w Δ = Σ_l w(l) * Δ(l)`, where `w(l) > 0` is the agent’s caring weight on leaf `l`. **Dynamic consistency** between `u` and `v` requires `0 < eval w_u Δ ↔ 0 < eval w_v Δ` for every local trade `Δ`.

Compare two Parfitian caring rules on finite branching and merging DAGs:

- **Unnormalized equal-leaf concern (`w(u, l) = 1` on reachable leaves):** Every reachable future continuer counts equally, 1-for-1.
- **Normalized branch-splitting concern (Greaves/Elga kernel):** At every internal stage `x`, positive transition weights `p(x, y) > 0` summing to `1` split care across outgoing branches, and `w(u, l)` sums the product of edge weights over all directed paths from `u` to leaf `l`.

## Exhaustive enumeration on 4- and 5-stage DAGs

Python tested uniform branch splitting across all 64 four-stage DAGs and all 1024 five-stage DAGs:

| Graph size | Total DAGs | Uniform branch-splitting dynamically consistent | Asymmetric reconvergence (fails for all positive kernels) | Symmetric bypass support yet non-proportional under uniform weights |
| --- | ---: | ---: | ---: | ---: |
| `n = 4` | 64 | 62 | 2 | 0 |
| `n = 5` | 1024 | 894 | 110 | 20 |

Two distinct obstructions appear:

1. **Topological obstruction (asymmetric reconvergence, 2/64 at `n = 4`, 110/1024 at `n = 5`).** Whenever an edge `u → v` has a leaf `l₁` of `v` also reachable from `u` via a bypass avoiding `v`, while another leaf `l₂` of `v` has no bypass, **no** choice of positive edge weights can restore proportionality.
2. **Quantitative obstruction (20/1024 at `n = 5`).** Even when the bypass from `u` reaches the *same* set of leaves as `v`, proportionality still fails unless the bypass leaf-weight vector happens to be proportional to `w(v, ·)`.

## Lean verification

All general theorems and witnesses were verified in standalone Lean 4.37.0 without Mathlib, using only `[propext, Classical.choice, Quot.sound]`:

- `dynamicallyConsistent_iff_proportional`: For strictly positive leaf weights `w_u, w_v`, dynamic consistency holds if and only if `w_u(l₁) w_v(l₂) = w_u(l₂) w_v(l₁)` for all `l₁, l₂`.
- `strict_reversal_of_not_proportional`: Whenever proportionality fails on `(l₁, l₂)` with `w_u(l₁) w_v(l₂) > w_u(l₂) w_v(l₁)`, the explicit two-leaf trade `Δ(l₁) = (w_u(l₁) + 1) w_v(l₂) − 1`, `Δ(l₂) = −(w_u(l₁) + 1) w_v(l₁)` gives `eval w_u Δ > 0` and `eval w_v Δ < 0`.
- `unnormalized_always_consistent` and `unnormalized_clone_stuffing`: Equal-leaf concern is dynamically consistent everywhere, but splitting branch A into 3 identical copies reverses a trade (`+1` per copy of A, `−2` on B) from `−1 < 0` to `+1 > 0`.
- `normalized_splitting_invariant`: Splitting a leaf of weight `w` into `k` shares summing to `w` leaves the value of any uniform payoff unchanged.
- `asymmetric_reconvergence_breaks_all_kernels`: For every positive `p, w₁, w₂, r₁`, pre-fork weights `(p w₁ + r₁, p w₂)` and post-fork weights `(w₁, w₂)` are never dynamically consistent and admit a strict preference reversal.
- `diamond_witness_reversal`: On the 5-stage diamond `0 → {1, 2}`, `1 → {3, 4}`, `2 → {3}`, uniform branch splitting gives `w(0) = (3/4, 1/4)` and `w(1) = (1/2, 1/2)` on `{3, 4}`. The trade `Δ = (+2, −3)` has value `+3/4 > 0` before the fork and `−1/2 < 0` after the fork.

## Scope and next questions

The theorems establish an exact tension between **splitting invariance** and **dynamic consistency under fusion** for linear caring measures over terminal leaves. Open follow-ups for P3 include: (1) characterizing the exact graph class where *some* positive branch-splitting kernel is dynamically consistent (separating the 20 symmetric-bypass DAGs at `n = 5` from the 110 asymmetric-reconvergence DAGs), and (2) testing non-linear or state-contingent caring rules on merging histories.

## Reproduction

From the project root with the pinned Lean 4.37.0 toolchain on `PATH`:

```sh
p2=research/structural-foundations-of-artificial-cognition/parfit-personal-identity/experiments
python3 "$p2/02-branching-prudence.py"
lake env lean "$p2/P2BranchingPrudence.lean"
```
