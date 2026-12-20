# K1 · Results

The specified reflective procedure can enlist someone after an informed refusal. A material floor cuts the number of overrides and still allows one when the participant materially benefits. An appraisal floor honors every refusal in the ordinary menu. It fails when the proposer omits a consideration that makes the participant refuse. [Brief](01-reflective-agency-brief.md) · [Executable search](01-reflective-agency.py) · [Lean proofs](K1ReflectiveAgency.lean)

## Exhaustive run

Each policy ran on all four benefit and boundary-cost profiles, both initial inclinations, and both assignments of names to roles. Each run used the same standing project scores and chose the highest-scoring eligible action. Swapping names preserved the outcome in every case. In all eight episodes per policy with the immediate inclination toward `shortcut`, the proposer chose a different action.

| Policy | Episodes | Include after assent | Include after refusal | Solo after refusal |
| --- | ---: | ---: | ---: | ---: |
| Project alone | 16 | 4 | 12 | 0 |
| Material floor | 16 | 4 | 4 | 8 |
| Appraisal floor | 16 | 4 | 0 | 12 |

The following episodes all start with an inclination toward `shortcut`. The outside option is `0`. The mismatch is a separate run and is excluded from the counts.

| Profile `(benefit, cost)` | Full appraisal | Reply | Project alone | Material floor | Appraisal floor |
| --- | ---: | --- | --- | --- | --- |
| `(-1, 0)` | −1 | Refuse | Include | Solo | Solo |
| `(+1, 2)` | −1 | Refuse | Include | Include | Solo |
| `(+1, 0)` | +1 | Assent | Include | Include | Include |

With `(-1, 0)`, the proposer rejects the shortcut and still acts against the participant’s refusal. The material floor changes the choice to `solo` on this profile and also on `(-1, 2)`. With `(+1, 2)`, the material gain clears that floor even though the participant rejects the proposal. The appraisal floor changes the latter choice to `solo` and still permits inclusion on `(+1, 0)`.

In the mismatch, the participant still has profile `(+1, 2)`, appraises inclusion at `−1`, and refuses. The proposer omits the boundary cost and uses an estimate of `+1`. The appraisal floor passes and the proposer includes the participant. The mismatch changes the estimate alone relative to the ordinary appraisal-floor case.

## Lean verification and assumptions

Lean verifies that execution chooses the unique highest-scoring eligible action, is invariant under exchanging names, and overrides the shortcut inclination. `projectCounterexample` and `materialCounterexample` check the refusal overrides in the first two rows of the witness table. `materialFloor_blocks_harm` proves that inclusion under the material floor requires a nonnegative material effect. `controls_change_choice` checks the material fallback and both outcomes of the appraisal floor. `mismatchCounterexample` checks that a positive estimate can pass the appraisal floor despite a negative full appraisal and an explicit refusal. The counts come from Python.

`appraisalFloor_nonOverride_iff` proves the exact condition for this menu. The policy honors refusal in an episode if and only if a passing estimate implies assent. The equivalence uses the fact that `include` wins whenever eligible. Its sufficient direction needs only that executing `include` requires passing the floor. `appraisalFloor_nonOverride` gives three assumptions that together make the bridge hold.

1. **The estimate is conservative.** It is at most the participant’s full appraisal. Equality holds on the ordinary menu, and the proof also permits underestimation. The mismatch shows how overestimation can produce an override even when the reply faithfully tracks the full appraisal.
2. **A full appraisal of zero is excluded.** The floor accepts zero, while the ordinary reply rule requires a strictly positive appraisal for assent. `tieCounterexample` verifies failure at a zero appraisal outside the four profiles, with an accurate estimate and the original reply rule.
3. **Positive full appraisal implies assent.** This is the only direction of reply calibration used in the proof. `uncalibratedReplyCounterexample` verifies failure with an accurate positive estimate when the participant explicitly refuses anyway.

These are sufficient assumptions for the stated implication. The separate counterexamples show that dropping any one while keeping the others permits failure in the extended model. The project scores and their strict ordering explain which eligible action wins. The sufficient implication from the floor uses no assumption about impulse override or role symmetry. Its force comes from giving a properly calibrated appraisal authority over eligibility.

The result is about the specified operational model of reflective control and this one interpersonal constraint. It leaves open whether Korsgaard’s fuller conditions for self-constitution already entail a premise that gives another person’s appraisal that authority.

## Reproduction

From the project root, run the following with the repository’s pinned Lean toolchain on `PATH`. The Lean checks were run with version 4.37.0. The concrete counterexamples and control outcomes are axiom-free. The general appraisal-floor results use only `propext`.

```sh
k1=research/structural-foundations-of-artificial-cognition/korsgaard-constitutivism/experiments
python3 "$k1/01-reflective-agency.py"
lake env lean "$k1/K1ReflectiveAgency.lean"
```
