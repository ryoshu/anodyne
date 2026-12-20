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

Equal role probabilities and within-person payoff comparisons across roles produce the displayed threshold. The experiment uses strict preference, so ties at the threshold do not count. Prior approval of the policy and assent to participation after role assignment are separate inputs. The result establishes that this particular form of prior unanimity is insufficient to preserve the later refusal. A claim that prior authorization legitimately binds the person after roles are fixed would require a further premise. K2 tests one lottery over roles and two given policies. The scope is narrower than Korsgaard’s account of self-constitution.

From the project root, run the proof and table with the pinned Lean 4.37.0 toolchain on `PATH`.

```sh
k2=research/structural-foundations-of-artificial-cognition/korsgaard-constitutivism/experiments
lake env lean "$k2/K2PriorPolicyApproval.lean"
```
