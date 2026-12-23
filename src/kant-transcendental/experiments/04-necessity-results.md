# KTA4 · Necessity results

**Proved.** In the model `E(x,w) := w ≤ x` over natural numbers, every world has some individual, yet no individual exists at every world. Existence sets are downward directed in the sense that any two worlds admit a third whose inhabitants exist in both.

For a finite list covering all worlds, nonempty existence sets and this directedness condition imply a common individual. The proof builds a witness by induction on the list. The infinite model shows why a finite cover matters.

## Literature and scope

[Modal Logic](https://plato.stanford.edu/entries/logic-modal/) covers quantified modal semantics and existence predicates. The quantifier distinction is standard. A [Lean treatment of Anderson’s Gödel argument](https://marisstella.app/writing/anderson-godel-de-re-de-dicto-actualist/) also discusses de dicto and de re existence. The present proof adds a finite directedness argument within this simple model; finite intersection reasoning is established mathematics.

Universal accessibility is implicit. The fourth antinomy concerns a necessary being and the explanatory series of conditions. The model does not establish or refute the cosmological argument.

## Reproduction

```sh
lake env lean src/kant-transcendental/experiments/KTA4Necessity.lean
```

[Brief](04-necessity-brief.md) · [Proof](KTA4Necessity.lean)
