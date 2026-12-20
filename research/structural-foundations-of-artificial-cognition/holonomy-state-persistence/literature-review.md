# Holonomy and state persistence

Can a sequence of individually plausible state transitions compose into a globally inconsistent state history? Following the research map’s methodological discipline, we reserve the term **holonomy** for its actual mathematical structure: parallel transport around closed loops in a discrete connection (a group-valued 1-cochain on a finite context graph). When every local transition looks plausible in isolation yet a closed loop returns to the same context with a shifted state, the connection has **nonzero holonomy**, obstructing any globally consistent state assignment. [Hansen & Ghrist, “Toward a Spectral Theory of Cellular Sheaves” (2019)](https://arxiv.org/abs/1808.01513) · [Robinson, *Topological Signal Processing* (2014)](https://doi.org/10.1007/978-3-642-36104-3)

## Formal structure and architectural question

On a finite graph `G = (V, E)` of contexts (such as rooms, scenes, or checkpoints) with an integer-valued transition connection `ω : V × V → ℤ`, traversing an edge `u → v` shifts the tracked state by `+ω(u, v)` and traversing it in reverse shifts by `−ω(u, v)`.

- **Path independence / global realizability** holds when there exists a global state potential `Φ : V → ℤ` satisfying `Φ(v) − Φ(u) = ω(u, v)` on every edge (`ω = dΦ`).
- **Curvature / nonzero holonomy** occurs when some closed walk `c` from `v₀` back to `v₀` has nonzero net transport `holonomy(ω, c) ≠ 0`.

## Experimental plan

1. **HS1 · Exact discrete holonomy theorem (Lean).** Prove on any finite connected graph that a `ℤ`-connection admits a globally consistent state potential `Φ` **if and only if** every closed walk has zero holonomy (`globallyRealizable_iff_zero_holonomy`), exhibit a locally plausible 3-cycle with nonzero holonomy (`curvedTriangle_nonzero_holonomy`), and prove that coboundary enforcement from an external state store eliminates holonomy identically (`external_store_zero_holonomy`). [HS1 record](experiments/01-discrete-holonomy.md)
2. **HS2 · Empirical multi-step state-drift simulation (Python).** Simulate noisy local transition proposers on a cyclic 6-room state graph across walk lengths `L ∈ {10, 20, 50, 100}`, comparing unenforced local proposals, local-plausibility filtering (`|Δ| ≤ 1`), and deterministic external state enforcement on loop holonomy and global invariant violation rates. [HS2 record](experiments/02-holonomy-simulation.md)
