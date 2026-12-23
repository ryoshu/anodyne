# KTA3 · Causality results

**Proved.** Two deterministic mechanisms agree on every observed action when the reason equals the latent input. In one mechanism, changing the reason with the latent input fixed changes the action. In the other it does not. No function of the observed action table alone can correctly classify reason control for every mechanism.

**Control.** An intervention setting the reason independently of the latent input separates the two mechanisms. Both mechanisms remain deterministic functions of their inputs.

## Literature and scope

[The causal models chapter of Fairness and Machine Learning](https://www.fairmlbook.org/causal.html) explains the distinction between observation and intervention in structural causal models. The counterexample is a standard confounding pattern. The Lean proof specializes it to Boolean mechanisms and an explicit control predicate.

[Kant’s Critique of Metaphysics](https://plato.stanford.edu/entries/kant-metaphysics/) distinguishes empirical causality and intelligible freedom. Reason control in this model is an intervention property. It does not establish transcendental freedom.

## Reproduction

```sh
lake env lean src/kant-transcendental/experiments/KTA3Causality.lean
```

[Brief](03-causality-brief.md) · [Proof](KTA3Causality.lean)
