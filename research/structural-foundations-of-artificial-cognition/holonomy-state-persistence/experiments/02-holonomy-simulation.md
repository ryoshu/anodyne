# HS2 · Empirical multi-step state drift and loop holonomy

**Result.** Across 200 random trajectories per horizon (`L ∈ {10, 20, 50, 100}`) on a 6-room cyclic state graph with locally plausible noisy proposals (`noise_prob = 0.20`, every proposed step in `{-2, ..., +2}`), unenforced local proposals accumulate mean state drift growing from `1.095` (`73.5%` violation rate) at `L = 10` to `3.835` (`90.5%` violation rate) at `L = 100`, with mean loop holonomy `|H|` growing from `0.75` to `2.43`. A local plausibility filter (`|Δ| ≤ 2`) produces **zero** reduction in drift or loop holonomy, whereas deterministic coboundary enforcement from an external state store yields exact `0.000` drift, `0.0%` violation rate, and `0.00` loop holonomy at every horizon. [Literature review](../literature-review.md) · [HS1 record](01-discrete-holonomy.md) · [Simulation script](02-holonomy-simulation.py)

| Horizon `L` | Unenforced mean drift (viol %) | Local filter `\|Δ\| ≤ 2` (viol %) | External store (viol %) | Mean loop `\|H\|` (un / ex) |
| ---: | ---: | ---: | ---: | ---: |
| 10 | `1.095` (`73.5%`) | `1.095` (`73.5%`) | `0.000` (`0.0%`) | `0.75 / 0.00` |
| 20 | `1.570` (`80.0%`) | `1.570` (`80.0%`) | `0.000` (`0.0%`) | `0.97 / 0.00` |
| 50 | `2.330` (`90.0%`) | `2.330` (`90.0%`) | `0.000` (`0.0%`) | `1.55 / 0.00` |
| 100 | `3.835` (`90.5%`) | `3.835` (`90.5%`) | `0.000` (`0.0%`) | `2.43 / 0.00` |

## Reproduction

```sh
python3 research/structural-foundations-of-artificial-cognition/holonomy-state-persistence/experiments/02-holonomy-simulation.py
```
