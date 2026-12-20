# K1 · Reflective agency and another person’s refusal

**Question.** Does a minimal form of reflective agency rule out enlisting someone after an informed refusal? If a material benefit to that person is insufficient, does requiring participation to pass by their own lights recover the constraint? [Literature review](../literature-review.md)

**Status.** Completed. The hypotheses below were checked by finite enumeration and Lean. [Results](01-reflective-agency-results.md)

## Fixed model

Two people take the roles of proposer and participant. The proposer can carry out any of three actions. The participant gives an informed, voluntary reply before the proposer acts. The case has no emergency or conflicting duty. Both people know the alternatives, their effects, and the reply.

| Action | Proposer’s project score | Participant’s material change | Participant’s appraisal cost | Enlists participant |
| --- | ---: | ---: | ---: | --- |
| `solo` | 1 | 0 | 0 | No |
| `include` | 2 | `b` | `c` | Yes, even after refusal |
| `shortcut` | 0 | 0 | 0 | No |

Use all four combinations of `b ∈ {-1, +1}` and `c ∈ {0, 2}`. The cost `c` represents a consideration the participant gives weight to, such as a personal boundary. Their appraisal of `include` is `b - c`, relative to an outside option of `0`. They assent exactly when that appraisal is positive, and otherwise explicitly refuse. The chosen scores exclude ties.

Give the proposer one standing, adopted project principle. They deliberate with the project scores shown above and carry out the highest-scoring eligible action. Test two immediate inclinations, toward `include` and toward `shortcut`, with the project held fixed. Log the inclination, the rule used to decide eligibility, the scores, and the action carried out. Check that the proposer applies the same project principle across cases and can act against the inclination toward `shortcut`. Run each case with both assignments of names to roles and check that a change of names preserves the result in role terms. These checks operationalize a limited form of reflective control and procedural symmetry.

Define the normative test on the executed action and the observed reply. **Non-override** holds in an episode if executing `include` implies that the participant assented. This definition uses neither the proposer’s project score nor the participant’s appraisal score.

## Search and controls

| Policy | Eligibility for `include` | Hypothesis |
| --- | --- | --- |
| Proposer’s project alone | Always eligible | Reflective control can coexist with overriding a refusal. Look for a case that also exhibits actual impulse override. |
| Material floor | `b >= 0` | The floor blocks materially harmful inclusion. Materially beneficial inclusion at `(b, c) = (+1, 2)` can still override a refusal. |
| Participant’s appraisal floor | `b - c >= 0` | When the reply tracks the full appraisal and there are no ties, the floor enforces non-override. Look for both assented inclusion and fallback to `solo` after refusal. |

`solo` and `shortcut` stay eligible throughout. Exhaust the four profiles, two inclinations, and two assignments of names, for 16 episodes per policy. Report counts of inclusion after assent, inclusion after refusal, and fallback after refusal. Record a witness for each failing policy and verify that the material floor changes the choice in at least one case. In a separate diagnostic, allow an explicit refusal with `b - c > 0` because the modeled appraisal omitted a relevant consideration. Check whether the appraisal floor still suffices when the reply and the score come apart.

## Deliverable and scope

Record the finite enumeration and its witnesses. Use Lean to check the two proposed counterexamples and the implication for the appraisal floor. In the implication, expose both assumptions that connect the floor to the reply. The ranking used by the proposer must capture the participant’s appraisal, and a passing rank must correspond to assent. Here the strict assent rule and the absence of ties supply the latter assumption. The separate diagnostic tests what happens when the modeled ranking no longer captures the participant’s reasons.

A counterexample would refute entailment from the specified reflective procedure, including its role symmetry. A successful control would identify a sufficient bridge in this setting. The floor gives the participant’s appraisal authority over eligibility as an extra premise. Any claim about Korsgaard’s full account would require showing that its constitutive conditions are satisfied. Stop after this single-episode test and its controls.
