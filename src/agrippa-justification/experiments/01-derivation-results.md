# A1 · Derivation results

**Proved.** Adding all claims already derivable from the original roots as premises leaves the set of derivable claims unchanged. The proof expands each added premise into its original finite derivation.

If every rule requires at least one premise, every finite derivation reaches a supplied root. In the two-claim cycle with no roots, neither claim is derivable. A rule with no premises provides a control where a claim is derivable without a supplied root.

## Scope

The model treats rules as given. A root may be false and a rule may be unsound. The theorem establishes derivability under the declared rules, not the truth or independence of evidence. The model permits cycles in the rule set while requiring finite derivation trees.

The expansion result is a standard logical principle. The model supplies a baseline for A2’s proposed evaluation.

## Reproduction

```sh
lake env lean src/agrippa-justification/experiments/A1Derivation.lean
```

Lean accepted the file with no `sorry`. The axiom reports for `adding_derived_lemmas` and `reaches_root` were empty. `ungrounded_cycle` uses `propext`.

[Brief](01-derivation-brief.md) · [Lean proof](A1Derivation.lean)
