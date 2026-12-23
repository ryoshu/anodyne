# KTA1 · Finite evidence and a temporal beginning

## Registered question

Can an observer who sees a bounded window of past events decide whether the past has a first event?

## Origin and scope

Kant’s first antinomy concerns the world’s temporal beginning and spatial extent (A426–433/B454–461). This model isolates the temporal evidence question. Kant’s arguments concern the conditions of metaphysical judgment, which the model does not formalize in full.

## Model

Index events backwards from the present by natural numbers. An infinite history has an event value at every index. A finite history of length n has values at indices below n and returns none beyond that boundary. The observer can query values at finitely many indices. Values are arbitrary and may repeat.

## Hypotheses and controls

1. Every finite set of queries to an infinite history can be matched by a finite history.
2. No fixed finite set of queries decides finiteness on all histories.
3. A query at the known boundary of a finite history distinguishes it from its infinite extension. A known upper bound on finite lengths permits a uniform decision.

The third control prevents the model from making every observation uninformative. The first hypothesis assumes unrestricted lengths and no external bound.

## Method and prior work

Use Lean for the general statements and explicit witnesses. Finite observation indistinguishability is a standard idea in trace semantics and safety/liveness analysis. See [Temporal Logic](https://plato.stanford.edu/archives/spr2025/entries/logic-temporal/) and [Kant’s Critique of Metaphysics](https://plato.stanford.edu/entries/kant-metaphysics/). The contribution here is the explicit evidence regime and its boundary cases.

## Stop rule

Record the result as a model of observational limits. A proof about this model does not establish Kant’s transcendental idealism or the actual age of the universe.
