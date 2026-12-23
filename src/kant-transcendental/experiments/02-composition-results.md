# KTA2 · Composition results

**Proved.** A binary prefix cylinder splits into two disjoint inhabited cylinders. The first child is a proper subset of its parent. In any inhabited system where descent strictly decreases a natural rank, a minimal element exists.

The last statement in the Lean file establishes existence of a minimal element somewhere in the ranked system. Applying it to the subtype of parts below a given part gives the corresponding local statement when the relation is restricted to that subtype.

**Control.** Prefix length increases at each refinement. There is no uniform finite descending rank for all such proper refinements. The split theorem concerns cylinders and their children, not all subsets of streams.

## Literature and scope

[Moraschini, Order and Lattice Based Structures](https://moraschini.github.io/files/teaching/OLBA.pdf) covers atomless and finite Boolean algebras. The mathematical pattern is established. The Lean file gives a concrete cylinder construction and a rank descent argument for the Kant inspired comparison. No new theorem in mereology is claimed.

This model leaves open how physical substance is constituted. Kant’s second antinomy concerns substance and its parts.

## Reproduction

```sh
lake env lean src/kant-transcendental/experiments/KTA2Composition.lean
```

[Brief](02-composition-brief.md) · [Proof](KTA2Composition.lean)
