# W1 · Bent-rule underdetermination vs. finite teaching sets

**Result.** Any rule class closed under finite-threshold bending at `f` admits **no** finite teaching set (`no_finite_teaching_set_of_bentClosed`), formalized directly on Kripke’s `plus2` vs. `quus2 N` (`bentPlus2_no_teaching_set`). Restricting the hypothesis class replaces impossibility with exact finite thresholds: integer affine rules (`n ↦ a · n + b`) are never identified by one point (`affine_one_point_ambiguous`) and always identified by any two distinct points (`affine_two_points_identify`); `p`-periodic rules are identified by `[0, ..., p − 1]` (`periodic_prefix_identifies`) and remain underdetermined whenever any residue class modulo `p` is omitted (`periodic_missing_residue_ambiguous`). [Literature review](../literature-review.md) · [Lean proofs](W1RuleIdentifiability.lean)

## Reproduction

```sh
w=research/structural-foundations-of-artificial-cognition/wittgenstein-rule-following/experiments
lake env lean "$w/W1RuleIdentifiability.lean"
```
