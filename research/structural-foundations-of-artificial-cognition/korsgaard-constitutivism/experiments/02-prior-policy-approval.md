# K2 · Prior policy approval and later refusal

**Result.** Both people can strictly prefer a public policy before roles are assigned even though applying it later overrides the participant’s explicit refusal. For a refusal profile, Lean proves that both people strictly prefer unconditional inclusion to honoring the reply exactly when the proposer’s gain exceeds the participant’s loss. [K1 results](01-reflective-agency-results.md) · [Lean proofs and enumeration](K2PriorPolicyApproval.lean)

## Model

The two people evaluate policies before learning which of them will propose. Each has an equal chance of occupying either role. The profile is known, and payoffs depend on roles, with the same scales for both people. Each person compares their own expected payoff under the two policies. This models strict preference over a pair of policies. A prior preference does not waive the later reply in the test for non-override.

As in K1, `solo` gives the proposer a score of `1` and the participant `0`. Inclusion gives the proposer `1 + g`, where `g` is the project gain, and the participant `v = b − c`, their full appraisal relative to the outside option. After role assignment the participant assents exactly when `v > 0`. The unconditional policy includes them in every case and the reply-respecting policy includes them only with assent. Retain K1’s four profiles and compare its original gain `g = 1` with `g = 2`. Omit `shortcut` here because policy comparison occurs before the episode and concerns the two actions that can be executed under these policies.

## Test and control

The entries below are twice each person’s expected payoff. Both named people have the same expectations because they face the same role lottery.

| Benefit, cost | Reply | Unconditional, `g = 1` | Honor reply, `g = 1` | Unconditional, `g = 2` | Honor reply, `g = 2` |
| --- | --- | ---: | ---: | ---: | ---: |
| `−1, 0` | Refuse | 1 | 1 | 2 | 1 |
| `−1, 2` | Refuse | −1 | 1 | 0 | 1 |
| `+1, 0` | Assent | 3 | 3 | 4 | 4 |
| `+1, 2` | Refuse | 1 | 1 | 2 | 1 |

With `g = 1`, zero of the three refusal profiles give both people a strict prior preference for unconditional inclusion. Two tie. With `g = 2`, two do. In the materially beneficial case `(+1, 2)`, unconditional inclusion gives each person an expected payoff of `1`, against `1/2` under the reply-respecting policy. Once roles are known, the participant gets `−1` from inclusion and `0` from `solo` and explicitly refuses. Unconditional inclusion implements the lower-payoff option for the participant anyway. The reply-respecting control falls back to `solo` after refusal and still includes the participant on the assent profile.

## What the proof uses

On a refusal profile, honoring the reply yields twice-expected payoff `1` to each individual. Unconditional inclusion yields `1 + g + v`. Strict preference therefore holds exactly when `g > −v`. `unanimous_iff_gain_exceeds_loss` proves this for any integer solo score, gain, and appraisal under refusal. `priorApprovalCounterexample`, `originalGain_noStrictPreference`, and `exPostLoss_of_refusal` verify the counterexample, the corresponding gain-one tie, and the realized participant loss whenever the appraisal is negative. The general comparison and the witnesses use only `propext`. The reply-respecting policy’s non-override theorem is axiom-free.

Equal role probabilities and within-person payoff comparisons across roles produce the displayed threshold. The experiment uses strict preference, so ties at the threshold do not count. Prior approval of the policy and assent to participation after role assignment are separate inputs. The result establishes that this particular form of prior unanimity is insufficient to preserve the later refusal. A claim that prior authorization legitimately binds the person after roles are fixed would require a further premise. The scope is narrower than Korsgaard’s account of self-constitution.

## Unequal role probabilities

Let `p` be A’s chance of being proposer, so B’s is `1 − p`. On a refusal profile, write `L = −v` for the participant’s loss and keep `g` for the proposer’s gain. The gain in expected payoff from unconditional inclusion, relative to honoring the refusal, is `p g − (1 − p)L` for A and `(1 − p)g − p L` for B. For `g + L > 0`, both are strictly positive exactly when

```text
L / (g + L) < p < g / (g + L).
```

`weighted_unanimous_iff` proves the two payoff inequalities, and `weighted_unanimous_iff_interval` proves their equivalence to the cross-multiplied interval. Lean represents probabilities exactly using nonnegative integer weights `a` and `b` with positive sum, with `p = a / (a + b)`. The theorem covers every rational role probability, including the deterministic endpoints. It is an algebraic characterization rather than an enumeration of selected weights. `weighted_unanimity_requires_gain_exceeds_loss` shows that if `g ≤ L`, changing the probabilities cannot recover strict unanimity.

For the original K2 witness, `g = 2` and `L = 1`, so the exact interval is `1/3 < p < 2/3`. At `p = 2/5`, A and B respectively gain `1/5` and `4/5` in expected payoff. Both strictly prefer the unconditional policy, and it still overrides refusal after role assignment. Lean verifies this witness, indifference for A at `p = 1/3` and B at `p = 2/3`, and failure of strict unanimity at `p = 1/4`.

The threshold uses one common role lottery, one proposer per outcome, and role payoffs that depend on the role rather than the person. Each person maximizes their own expected payoff, with the same gain and loss by role, and the role probabilities are fixed across the two policies. Strict preference makes the endpoints open. The refusal must make the policies differ in the realized episode, and a strictly negative appraisal makes that episode a realized loss to the participant. Changing the prior weights changes whether both people favor the policy. It leaves the executed action and explicit reply in each realized role assignment unchanged.

## Person-specific gains and losses

Let `g_A` and `g_B` be A’s and B’s gains when each is proposer and `L_A` and `L_B` their losses when each is included as participant. Keep the same probability `p` that A proposes under either policy. The comparison still uses each person’s own expected payoff, and their payoff levels need no common baseline. Lean proves that strict unanimity requires both people to refuse when assigned to the participant role. If either assents, the policies agree in that assignment. In the other assignment the person whose reply can be overridden has a nonpositive payoff difference, which rules out that person’s strict preference for unconditional inclusion.

With both refusal replies and positive proposer gains, the relative expected payoffs are `p g_A − (1 − p)L_A` for A and `(1 − p)g_B − p L_B` for B. Both are strictly positive exactly when

```text
L_A / (g_A + L_A) < p < g_B / (g_B + L_B).
```

`personal_unanimity_iff_interval` proves these bounds in cross-multiplied form for all rational role probabilities. The interval is nonempty exactly when `g_A g_B > L_A L_B`. `personal_unanimity_exists_iff` proves both directions and constructs role weights `a = L_A + g_B` and `b = g_A + L_B` whenever the product inequality holds. Positive proposer gains and nonnegative participant losses make both denominators positive. A zero loss is permitted by the refusal rule and can still produce an override, while a strictly positive loss is required for realized harm in that assignment.

Keep A’s original witness values `(g_A, L_A) = (2, 1)` and give B values `(g_B, L_B) = (3, 4)`. The exact interval is `1/3 < p < 3/7`. At `p = 2/5`, each gains `1/5` in expected payoff, yet unconditional inclusion overrides the participant’s explicit refusal whichever assignment is realized. Lean verifies both payoff gains and both overrides. At `p = 1/2`, B instead prefers honoring the reply, so strict unanimity fails. The counterexample uses positive gains, two losses, and one common policy-independent lottery. It can hold even when one person’s own proposer gain is smaller than their participant loss.

## One proposer and multiple participants

Each draw names exactly one proposer and makes every other person a participant. The two policies either include the entire group or use the solo option. Unconditional inclusion always includes the group, while the reply-respecting policy requires assent from every participant. Keep the refusal setting of the earlier tests. Each person `i` has a positive proposer gain `g_i` and a nonnegative participant loss `L_i`, independent of who proposes, and assents only if their inclusion appraisal is positive. Thus every participant refuses, including at zero loss, and the reply-respecting policy always falls back. Lean verifies that the payoff difference between the policies is `g_i` when `i` proposes and `−L_i` whenever someone else proposes. [Multiple-participant Lean proofs](K2MultipleParticipants.lean)

If `p_i` is person `i`’s chance of proposing, their prior advantage from unconditional inclusion is `p_i g_i − (1 − p_i)L_i`. Lean proves two exact conditions for any finite group with at least two people.

- **A given lottery** gives strict unanimity exactly when `p_i > L_i / (g_i + L_i)` for every person.
- **Some lottery** gives strict unanimity exactly when `Σ_i L_i / (g_i + L_i) < 1`. Necessity comes from summing the strict individual inequalities. For sufficiency, Lean constructs a lottery by adding an equal share of the remaining probability to each person’s break-even probability.

The three-person witness has proposer gains `(3, 2, 4)`, participant losses `(1, 1, 1)`, and proposer probabilities `(3/10, 2/5, 3/10)`. Lean verifies expected advantages `(1/5, 1/5, 1/2)` and that the policy overrides both participants’ refusals in every role assignment. For a boundary control, gains `(2, 2, 2)` with the same losses make the break-even shares sum to exactly one. Lean proves that no lottery then yields strict unanimity. With common gain `g` and loss `L` in a group of size `N`, the sum condition simplifies to `g > (N − 1)L`.

The identity of the proposer must be uncertain before policy choice. Lean proves that even one person with zero chance of proposing rules out strict unanimity when everyone refuses, which covers a known fixed proposer. The threshold uses a common lottery that is fixed across policies, a bundled action, and a payoff that depends on each person’s own role without depending on which other person proposes.

## Mixed assent and refusal

Keep the bundled policy and fixed role lottery. Allow signed participant losses `L_i`, keeping proposer gains `g_i > 0`. A person assents as participant exactly when `L_i < 0`, meaning inclusion gives them a positive payoff relative to solo. A zero appraisal still yields refusal. The reply-respecting policy falls back to solo whenever at least one participant refuses, and both policies include the group when all participants assent.

The counterexample survives. In the three-person example, retain proposer gains `(3, 2, 4)` and probabilities `(3/10, 2/5, 3/10)`, and change participant losses to `(1, 1, −1)`. A and B refuse as participants and C assents. Every role assignment still contains a refusing participant. Lean checks that unconditional inclusion goes ahead in all three assignments, while the reply-respecting policy always falls back. All three strictly prefer unconditional inclusion beforehand, with expected advantages `(1/5, 1/5, 19/10)`. A second verified lottery, `(2/5, 3/5, 0)`, shows that C can strictly prefer the policy with zero chance of proposing because C benefits from inclusion as a participant.

`MixedReplies.strictUnanimity_iff` gives the exact condition for a given lottery. There must be **at least two refusers**, and each refuser `i` must have `p_i > L_i / (g_i + L_i)`. Assenters have no minimum proposer probability. With two refusers, at least one is a participant in every assignment, so each person’s expected advantage is `p_i g_i − (1 − p_i)L_i`. For an assenter, both role payoffs favor unconditional inclusion. With exactly one refuser, the policies agree when that person proposes, and in every draw where they participate an override gives them a nonpositive payoff difference. With no refusals the policies always agree.

`MixedReplies.someLottery_iff` proves that **some lottery** yields strict unanimity exactly when there are at least two refusers and `Σ_{i refusing} L_i / (g_i + L_i) < 1`. Strict preference makes equality insufficient. The result allows zero proposer probability for assenters and requires positive probability for every refuser, including a refuser with zero loss. The count and threshold rely on role-independent replies when participating, a positive proposer gain for each person, and an all-or-none decision about including the group.

## Individual inclusion

Compare including everyone with including only the participants who assent. The proposer’s payoff is the sum of contributions from the people included. A participant’s own payoff depends on whether they are included, regardless of who else is included. Replies still depend on the person’s own inclusion appraisal, and the same lottery selects the proposer under either policy.

Let `G_i` be person `i`’s additional payoff as proposer from including the other people who refuse, on top of the contributions from assenting participants. Let `D_i` be their participant loss `L_i` if they refuse, and zero if they assent. Lean proves that these are the differences between the two policies in the corresponding roles. If `p_i` is person `i`’s proposer probability, their expected advantage from including everyone is `p_i G_i − (1 − p_i)D_i`.

`IndividualInclusion.strictUnanimity_iff` proves the exact condition for a given lottery. Every person must have `G_i > 0` and `p_i > D_i / (G_i + D_i)`. An assenter has threshold zero and therefore needs a positive chance of proposing. Both policies already include them when they participate, so their participation gives them no advantage from the unconditional policy. `IndividualInclusion.someLottery_iff` proves that a suitable lottery exists exactly when every `G_i > 0` and `Σ_i D_i / (G_i + D_i) < 1`. At least two refusers are necessary, since a sole refuser could gain nothing from overriding replies when they propose. The positivity and sum conditions determine whether two or more refusers suffice. Equality in the sum condition rules out strict unanimity.

The three-person counterexample survives. A and B refuse, with losses of `1`, and C assents. Each included participant contributes `3` to A’s proposal or `2` to B’s or C’s. The extra proposer gains from including refusers are therefore `(3, 2, 4)`. With proposer probabilities `(3/10, 2/5, 3/10)`, Lean verifies expected advantages `(1/5, 1/5, 6/5)`. When A proposes, the reply-respecting policy includes C and honors B’s refusal. The unconditional policy includes both. Lean also verifies that giving C zero proposer probability defeats strict unanimity here, even though that lottery worked under bundled inclusion. In a boundary control with unit contributions, the two refusers’ thresholds sum to one, so no lottery yields strict unanimity.

## Proposer-dependent losses and replies

Keep individual inclusion, but use a signed participant loss `L_{ji}` specific to proposer `j` and participant `i`. The participant assents under `j` exactly when `L_{ji} < 0`. Define `D_{ji}` to be the loss when `j` overrides `i`’s refusal, and zero when `i` assents or `i = j`. Let `G_i` be the extra gain when `i` proposes and includes that proposal’s refusers, compared with including only its assenters. The proposer’s contributions remain additive. Each participant’s outcome depends on who proposes and whether they themselves are included.

`ProposerDependent.strictUnanimity_iff` proves that a given lottery `p` yields strict unanimity exactly when every person satisfies

```text
p_i G_i > Σ_{j ≠ i} p_j D_{ji}.
```

The left side is the prior gain from overriding refusals as proposer. The right side is the prior loss from having one’s own refusals overridden as participant. Every `G_i` and `p_i` must be positive. The threshold for each `p_i` is its expected loss divided by `G_i`, so each threshold now depends on the other proposer probabilities.

`ProposerDependent.someLottery_iff_unitSlack` gives an exact feasibility test using rational linear inequalities. A lottery works if and only if there are nonnegative weights `x_i` with `x_i G_i − Σ_{j ≠ i} x_j D_{ji} ≥ 1` for every person. A strict lottery can be scaled up to give all inequalities unit slack. Any solution to the unit-slack system has positive total weight and can be normalized into a strict lottery.

The counterexample survives. In the table, negative loss yields assent. Under unconditional inclusion, an included participant contributes `5` to A’s proposal, `2` to B’s, or `3` to C’s. Thus the extra gains from including refusers are `(5, 4, 3)`.

| Proposer | Loss to A | Loss to B | Loss to C |
| --- | ---: | ---: | ---: |
| A | — | 1 | −1 |
| B | 2 | — | 1 |
| C | 1 | −1 | — |

At probabilities `(3/10, 2/5, 3/10)`, Lean verifies expected advantages `(2/5, 13/10, 1/2)`. B refuses when A proposes and assents when C proposes. The unconditional policy overrides B’s refusal under A, while the reply-respecting policy honors that refusal and includes B under C.

Lean also checks a control with positive extra gains `(1, 2, 1)` in which no lottery works. A’s inequality requires `p_A > p_B + p_C`, while B’s requires `2p_B > 2p_A`. These are incompatible. Positive proposer gains alone are therefore insufficient when the participants’ exposure depends on who proposes.

## Spectral-radius criterion

For positive extra proposer gains, set `M_ij = D_ji / G_i`. The row is the person who bears the loss, and the column is the proposer whose action incurs it. A strictly unanimous lottery then satisfies `Mp < p` componentwise. Lean proves that such a rational lottery exists **exactly when** the spectral radius of `M`, viewed as a complex matrix, is strictly below one. The full theorem includes `G_i > 0` for every person as a separate conjunct. If any extra proposer gain is nonpositive, strict unanimity is impossible and the model supplies no positive-gain normalization for that row. [Spectral-radius Lean proof](K2SpectralRadius.lean)

For the forward implication, Lean rescales the matrix by the diagonal of the strictly positive lottery. Every row sum of the rescaled nonnegative matrix is below one, so its maximum row-sum norm and hence its spectral radius are below one. Diagonal similarity preserves the radius. In the reverse direction, the radius bound guarantees a positive power `k` with maximum row-sum norm below one. Lean constructs the rational vector `x = 1 + M1 + ⋯ + M^(k−1)1`. Its slack `x − Mx = 1 − M^k1` is strictly positive componentwise. Normalizing `x` gives a rational lottery. The proof uses Mathlib’s Gelfand formula over the complex numbers and needs no irreducibility or strict positivity of the loss entries. [Mathlib’s Gelfand formula](https://github.com/leanprover-community/mathlib4/blob/v4.37.0/Mathlib/Analysis/Normed/Algebra/GelfandFormula.lean)

Lean checks the spectral bound for the existing proposer-dependent witness and verifies that the reciprocal-loss control has radius at least one. The strict inequality rules out the boundary `ρ(M) = 1`.

## Weak preference at radius one

Keep positive extra proposer gains. A lottery `p` gives everyone weak preference and someone strict preference when `Mp ≤ p` componentwise with strict inequality in at least one row. A lottery may assign zero probability to some people. At `ρ(M) = 1`, strict improvement for everyone is impossible, but a gain for at least one person depends on the loss graph.

**Exact condition.** Lean proves that a weakly unanimous lottery with at least one strict gain exists exactly when there is a nonempty set `S` with both properties below.

- **No losses leave `S`.** For every proposer `j` in `S` and affected person `i` outside `S`, `M_ij = 0`.
- **The loss block on `S` has radius below one.** The Lean statement uses the matrix with every entry outside `S × S` set to zero. These added zero rows and columns do not affect whether the radius is below one.

At radius one this set must be proper. Thus a strongly connected loss graph permits no strict gain under weak unanimity. The condition itself applies to any nonnegative normalized loss matrix, even away from radius one.

For necessity, take the set of rows at which strict slack can be attained by some nonnegative vector satisfying `Mx ≤ x`. If a row has slack, reducing that person’s weight slightly preserves the weak inequalities and creates slack at any row reached by a positive outgoing loss. The attainable set is therefore closed. Adding a witness for each attainable row gives strict slack on the whole set at once. After restricting to that block, the strict spectral criterion gives radius below one. Conversely, take a strict vector for a closed subcritical block, extend it by zero, and normalize. The people on the block gain strictly and everyone outside it breaks even. The closed block need not be the entire support of every lottery that yields a gain.

Lean checks three boundary cases, each with radius exactly one.

| Model | What weak unanimity allows |
| --- | --- |
| Reciprocal-loss control | Every weakly unanimous lottery leaves everyone indifferent. The third person must receive zero proposer probability. |
| Reciprocal pair and a third person with no losses to or from the pair | Equal proposer probabilities leave the pair indifferent and give the third person an expected gain of `2/3`. |
| Reciprocal pair, a third person whose proposals impose loss on the pair, and an isolated fourth person | Having the fourth person always propose yields a strict gain. Every weakly unanimous lottery must give the third person zero probability, so positive proposer probability for everyone is impossible. |

The statements `someUnanimousWithGain_iff_closed_subcritical` and `no_gain_at_radius_one_of_no_closed_proper_set` check the model-level characterization and the radius-one obstruction. The examples check both the spectral boundary and the payoff comparisons under rational role lotteries. [Lean proof](K2SpectralRadius.lean)

## Full-support lotteries

A full-support lottery gives each person a strictly positive chance of proposing. With positive proposer gains, Lean proves that such a lottery gives everyone weak preference and someone strict preference **if and only if** the people can be partitioned into a nonempty set `S` and its complement `T` with these properties.

- `S` sends no refusal losses to `T`, so `M_TS = 0` in the convention with affected people in rows and proposers in columns.
- The block on `S` is subcritical, so `ρ(M_SS) < 1`.
- The block on `T` has a fixed vector strictly positive on `T`: `M_TT u_T = u_T` and `u_i > 0` for each `i` in `T`. Lean represents this vector as zero on `S`. When `T` is empty the condition is vacuous. At radius one, `T` must be nonempty.

For necessity, take `S` to be all the rows where strict slack is attainable by a nonnegative weak solution. It is closed to outgoing losses and subcritical by the preceding result. In any full-support solution, every remaining row ties by definition of `S`. Those rows receive no losses from `S`, so the positive weights restricted to `T` solve the fixed-vector equation. For sufficiency, start with that fixed vector on `T`. The subcritical block supplies a positive vector with strict slack on `S`. Scale it until each row’s slack exceeds the incoming loss from `T`, then combine the vectors and normalize. The resulting lottery yields strict gains on `S` and ties on `T`.

The condition permits losses from `T` into `S`. Lean checks a radius-one variant where one member of the reciprocal pair imposes a loss on the third person. Equal proposer probabilities still give the pair ties and the third person an expected gain of `1/3`. Lean also checks that the four-person example requiring a zero proposer probability fails the full-support test. The result is formalized in `someFullSupportWithGain_iff`. [Lean proof](K2SpectralRadius.lean)

## Strongly connected components at radius one

Lean verifies the equivalent graph criterion. Suppose the normalized loss matrix has radius one and the extra proposer gains are positive. A full-support lottery makes everyone weakly prefer unconditional inclusion and someone strictly prefer it **exactly when both conditions hold**.

- Every **critical** strongly connected component has no incoming loss edge from another component.
- At least one strongly connected component is **subcritical**.

Here `j → i` means that proposer `j` imposes a positive loss on `i` by overriding a refusal. A component is critical if its principal block has spectral radius one and subcritical if that radius is below one. The theorem uses mutual reachability on the positive entries, so singleton components are included. It measures each principal block with zero padding. Every component has radius at most the radius of the whole matrix.

For necessity, restrict a positive weak solution to a critical component. An incoming loss from a positively weighted outsider would make the restricted inequality strict in at least one row. Slack then propagates throughout that component, which would force its radius below one. The closed set of attainable strict gains from the preceding proof must also contain a subcritical component.

For sufficiency, take `S` to be the union of all subcritical components. The no-incoming condition on critical components makes `S` closed to outgoing losses. Lean proves that its block is subcritical by locating any nonzero eigenvalue of the block in one of its component blocks. On the complement, the critical components have no edges between them, and each has a positive rational fixed vector. Lean obtains that fixed vector by taking the entrywise norms of a complex eigenvector with eigenvalue of modulus one. The resulting real vector satisfies the reverse inequality. Any strict inequality would propagate throughout the component and contradict radius one, so the vector is fixed. The rational matrix then has a nontrivial rational kernel for `I − M_CC`, and taking absolute values and applying the same argument gives a positive rational fixed vector. These blocks provide the complementary fixed vector in the full-support theorem. The proof uses the radius-one part of Perron–Frobenius and formalizes it for this application. [Classical Perron–Frobenius background](https://www-fourier.ujf-grenoble.fr/sites/default/files/files/fichiers/lecturenotes_boyle1.pdf) · [Lean proof](K2SpectralRadius.lean)

`someFullSupportWithGain_iff_criticalComponents` checks the lottery statement. In the successful radius-one example, the reciprocal pair is critical and sends a loss to the subcritical third person. That edge points away from the critical component, so full support remains possible. In the four-person control, a subcritical proposer sends a loss into the critical pair. Lean verifies that a subcritical component still exists and that the incoming-edge condition fails.

## Simultaneous gains across subcritical components

The SCC criterion yields one lottery that realizes the whole payoff pattern. At radius one, with positive extra proposer gains, `fullSupport_componentPayoffs_iff` proves that a full-support rational lottery gives **every person in a subcritical component a strict gain and every person in a critical component a tie** exactly when no critical component has an incoming loss edge from another component. If at least one subcritical component exists, that lottery has at least one strict gain. When every component is critical, the payoff pattern consists entirely of ties.

The construction takes `S` to be the union of **all** subcritical components. It keeps a positive fixed vector on the critical complement and scales one strictly improving vector on `S` so its slack exceeds the incoming losses at every row of `S` simultaneously. It then normalizes the combined positive vector. `critical_person_ties_of_weak_preference` also proves that ties on critical components hold in every weakly unanimous lottery, even when some proposer probabilities are zero.

In a four-person radius-one check, A and B form a reciprocal pair. A also imposes a loss on C, and B imposes a loss on D. C and D have no outgoing positive loss edges and are in distinct subcritical singleton components. The equal lottery gives payoff advantages `(0, 0, 1/2, 1/2)`. Both subcritical components gain under the same lottery. [Lean proof](K2SpectralRadius.lean)

## Exactly which subsets can gain

At radius one, with positive extra proposer gains, let `W` be the proposed set of strict winners. `someFullSupportExactWinners_iff` proves that a rational full-support lottery gives a strict gain to exactly `W` and a tie to everyone else if and only if all three conditions hold.

- No critical strongly connected component has an incoming loss edge from a different component.
- Every person in `W` is in a subcritical component.
- `W` contains at least one person from each **subcritical source component**. A source has no incoming loss edge from another component.

Equivalently, the critical vertices together with the chosen winners must reach every person along directed loss edges. A subcritical component reached from a critical component, or from a selected winner elsewhere, can have all its own members tie. In particular, the empty winner set is feasible exactly when all critical components are sources and there is no subcritical source component.

The necessity argument uses reachability. If some vertices are unreachable from the critical components and the winners, their block has no incoming loss from the reachable set, is subcritical, and has no strict gains. It would therefore need a strictly positive fixed vector despite having radius below one. For sufficiency, write `S` for the subcritical vertices and `T` for the critical vertices. Start with a positive fixed vector `u` on `T`. Lean solves the rational system `(I − M_SS)y = M_ST u + 1_W` on `S`, where `1_W` is one exactly at the selected winners. The solution is nonnegative, and positivity propagates from the critical vertices and selected winners to every reachable vertex. Normalizing the combined vector gives full support and preserves the strict gains and ties.

Lean checks that the four-person example above admits the lottery `(3/10, 3/10, 3/10, 1/10)` with advantages `(0, 0, 3/5, 0)`. C alone gains, even though D is also subcritical and can gain under a different lottery. In the three-person example with the isolated subcritical person, Lean checks that this person must gain under every full-support lottery that realizes a specified winner set. [Lean proof](K2SpectralRadius.lean)

## Prescribed gains up to a common scale

Whenever a winner set is feasible, the magnitudes of the gains can also be prescribed arbitrarily up to a common positive scale. At radius one, with positive extra proposer gains, let `g` be any nonnegative rational gain vector with support `W = {i | 0 < g i}`. `someFullSupportScaledGains_iff_exactWinners` proves that there exist a full-support rational lottery `p` and a positive rational scale `c` satisfying `advantage profile p i = c * g i` for every person `i` if and only if `W` is a feasible exact winner set. `someFullSupportScaledGains_iff` states the same equivalence directly in terms of the three strongly connected component conditions: no critical component has an incoming loss edge from another component, every person with `0 < g i` lies in a subcritical component, and every subcritical source component contains at least one person with `0 < g i`.

Necessity is immediate because multiplying `g` by `c > 0` preserves its exact support `W`. For sufficiency, divide each prescribed gain by that person's positive marginal proposer gain to obtain the target normalized slack `s_i = g_i / marginalGain_i`, which has the same support `W`. `realizesSlack_iff_reachability` replaces the indicator `1_W` in the subcritical linear system with `s`, solving `(I − M_SS)y = M_ST u + s` on the subcritical block `S` from a positive fixed vector `u` on the critical complement `T`. Positivity propagates from the critical components and the positive entries of `s` to every reachable person, so `x = u + y` is strictly positive with exact slack `x − Mx = s`. Normalizing `x` by its total mass `total x` gives a full-support rational lottery whose advantages equal `(1 / total x) * g`.

On the four-person radius-one profile `twoSubcriticalPeople`, where C and D are distinct subcritical singleton components, `twoToOneGains_realized` and `twoToOneGains_payoffs` check that the full-support lottery `(3/11, 3/11, 3/11, 2/11)` realizes the prescribed `2:1` gains `(0, 0, 2, 1)` at common scale `c = 3/11`, with advantages `(0, 0, 6/11, 3/11)`. [Lean proof](K2SpectralRadius.lean)

## Closing corollaries: exact scale range, supercritical impossibility, and zero-probability lotteries

Three corollaries close out the spectral characterization of the linear K2 model.

- **Exact realizable scale range at radius one.** For any feasible nonnegative gain profile `g` at radius one, let `S` be the union of all subcritical components and define `minimumGainMass profile g = total ((I − M_SS)⁻¹ s)` where `s_i = g_i / marginalGain_i`. `fullSupport_exactScale_iff` (via `realizesSlack_exactScale_iff`) proves that a specific positive rational scale `c` is realized by a full-support lottery (`advantage profile p i = c * g i` for all `i`) **if and only if** `c * minimumGainMass profile g < 1`. Necessity splits `p` into `p_S` and `p_T`: `p_S` dominates `c (I − M_SS)⁻¹ s`, while full support forces positive total weight on the nonempty critical complement `T`. Sufficiency combines `c (I − M_SS)⁻¹ s` with a positive multiple `t x₀` of the zero-slack extension `x₀ = u + (I − M_SS)⁻¹ M_ST u`, choosing `t = (1 − c * minimumGainMass profile g) / total x₀ > 0` so the resulting strictly positive vector sums to one.
- **Supercritical full-support impossibility.** `no_fullSupport_weak_of_radius_gt_one` (via `lossRadius_le_one_of_positive_weak`) completes the full-support trichotomy: whenever `ρ(M) > 1` with positive extra proposer gains, no full-support lottery can give everyone even weak preference for unconditional inclusion, because diagonal rescaling by a positive vector satisfying `Mp ≤ p` bounds the spectral radius by one.
- **Exact winners and prescribed gains with zero probabilities allowed.** Dropping full support removes the radius-one restriction altogether. For any profile with positive extra proposer gains (whether `ρ(M) < 1`, `ρ(M) = 1`, or `ρ(M) > 1`) and any nonnegative gain vector `g` with at least one strict winner (`∃ i, 0 < g i`), `someWeakScaledGains_iff` proves that some rational lottery realizes `g` up to a positive scale `c` **if and only if** every vertex reachable along positive-loss edges from `{j | 0 < g j}` lies in a subcritical component. `someWeakExactWinners_iff` proves the matching characterization for any nonempty exact winner set `W`. Necessity uses the closed subcriticality of `slackRows`; sufficiency solves `(I − M_RR) y = s` on the closed reachable set `R` and sets all probabilities outside `R` to zero. [Lean proof](K2SpectralRadius.lean)

From the project root, run both proofs and the original table with the pinned Lean 4.37.0 toolchain on `PATH`.

```sh
k2=research/structural-foundations-of-artificial-cognition/korsgaard-constitutivism/experiments
lake env lean "$k2/K2PriorPolicyApproval.lean"
lake env lean "$k2/K2MultipleParticipants.lean"
```

The spectral proof was checked with Mathlib `v4.37.0` at `b19a33db3379b26e9dd8e640ee93c4f0548fca0a`. Use a separate checkout so the root Lean project can still run its existing checks without Mathlib. With the repository’s Lean toolchain on `PATH`, run the following from the project root.

```sh
k2="$PWD/research/structural-foundations-of-artificial-cognition/korsgaard-constitutivism/experiments"
k2_build=$(mktemp -d)
lean -o "$k2_build/K2MultipleParticipants.olean" "$k2/K2MultipleParticipants.lean"
git clone --depth 1 --branch v4.37.0 https://github.com/leanprover-community/mathlib4.git "$k2_build/mathlib"
(cd "$k2_build/mathlib" &&
  lake exe cache get Mathlib/Analysis/Matrix/GelfandRadius.lean \
    Mathlib/Analysis/Normed/Algebra/GelfandFormula.lean \
    Mathlib/LinearAlgebra/Matrix/Charpoly/Eigs.lean Mathlib/LinearAlgebra/Matrix/ToLinearEquiv.lean \
    Mathlib/Tactic/LinearCombination.lean Mathlib/Tactic/Positivity.lean &&
  lake env sh -c 'LEAN_PATH="$1:$LEAN_PATH" lean "$2"' sh "$k2_build" "$k2/K2SpectralRadius.lean")
```
