# KTA1 · Results

**Proved.** Every finite collection of backward queries has a strict upper bound. For any infinite history, a finite history ending beyond that bound gives the same answers to those queries. No classifier depending only on the fixed queries can correctly classify all histories in both classes.

**Control.** A finite history of known length differs from its infinite extension at the boundary. If all finite lengths are at most a known bound, querying that bound distinguishes the classes uniformly.

The Python enumeration illustrates the construction for binary windows of length 0 through 6. Lean establishes the general statements for arbitrary lengths and finite query lists.

## Scope

The model assumes discrete time, arbitrary event values, observable absence, and no prior upper bound in the impossibility result. The decision theorem covers a fixed finite query set. A terminating adaptive observer can also be analyzed by recording its queries on an infinite history, provided its decisions depend only on its answers.

Kant’s first antinomy also concerns space and the status of the world as a totality. The model isolates an observational question and establishes no conclusion about the age of the actual world or transcendental idealism.

## Prior work

- [Kant’s Critique of Metaphysics](https://plato.stanford.edu/entries/kant-metaphysics/) discusses the first antinomy and Kant’s resolution.
- [Alpern and Schneider, Defining Liveness](https://ecommons.cornell.edu/entities/publication/2ed32f4f-cc5c-413b-ba16-5498641f1939) develops the finite-prefix perspective on safety and liveness. The indistinguishability construction here is an elementary instance of the broader approach.

## Reproduction

```sh
lake env lean src/kant-transcendental/experiments/KTA1FiniteEvidence.lean
python3 src/kant-transcendental/experiments/01-finite-evidence.py
```

[Registered brief](01-finite-evidence-brief.md) · [Lean proof](KTA1FiniteEvidence.lean)
