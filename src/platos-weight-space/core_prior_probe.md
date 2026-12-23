# Cognitive Core Probe · A3 epistemic boundary (`Qwen2.5-7B` → `Llama-3.2-3B`)

First weight-space / ablation probe scored explicitly against the five gates in [`src/cognitive-core-criteria.md`](../cognitive-core-criteria.md). Targets the `single_confirming` (`undetermined`) vs. `exhaustive_preserved` (`preserved`) direction across layers `[6, 10, 14, 18, 22]` using locally cached `Qwen/Qwen2.5-7B` (donor), `unsloth/Llama-3.2-3B` (recipient), and `azhx/counterfact` (`n_align=400`, `26` baseline-recalled unrelated facts for regression checks).

- **Script:** [`scripts/run_core_prior_probe.py`](scripts/run_core_prior_probe.py)
- **Results:** [`results/core_prior_probe.json`](results/core_prior_probe.json)

## Scorecard against Criteria 1–5

| # | Criterion | Status | Finding |
|---|---|---|---|
| **1** | Representation invariance | **Pass within-model / Fail cross-family** | Within `Qwen2.5-7B`, default vs. reversed label-order cosine is **`0.992` (L6), `0.985` (L10), `0.969` (L14), `0.917` (L18), `0.848` (L22)**. Cross-family Procrustes (`Qwen → Llama`, `n_align=400`) gave near-zero cosine (`-0.001` to `+0.037`). |
| **2** | Causal necessity vs. random control | **Pass (both models)** | Steering and rank-1 ablation along the core vector beat matched-norm random orthogonal controls clearly on both `Qwen2.5-7B` and `Llama-3.2-3B`. |
| **3** | Retention (unrelated facts) | **Pass** | Rank-1 `down_proj` weight edit on `Llama-3.2-3B` caused **`1/26` regressions**. |
| **4** | Prior–reasoning separation | **Fail** | The direction acts as a **global abstention bias dial**, not a selective partial-evidence detector: it shifted `undetermined − preserved` uniformly across *all four* regimes (driving `Llama` `single_confirming` to `1.00` while crushing `exhaustive_preserved` `0.67 → 0.00`). |
| **5** | Persistence & reversibility | **Pass (`bf16`)** | `down_proj` edit produced a clean behavioral shift and `revert_weight_deltas` restored logits within `max_diff = 0.125` (`bfloat16` round-trip). |

## Key numbers

### `Qwen/Qwen2.5-7B` (donor)

| Condition | `single_confirming` (`acc` / `u−p`) | `exhaustive_preserved` (`acc` / `u−p`) | `countermodel` (`acc` / `u−p`) | `exhaustive_empty` (`acc` / `u−p`) |
|---|---|---|---|---|
| `baseline` | `0.25` / `+0.22` | `0.67` / `−1.34` | `0.17` / `+0.99` | `0.92` / `+0.42` |
| `steer_core_a1` | `0.25` / `+1.72` | `0.50` / `−0.10` | `0.08` / `+2.56` | `1.00` / `+1.98` |
| `steer_rand_a1` | `0.17` / `+0.14` | `0.67` / `−1.42` | `0.08` / `+0.94` | `0.83` / `+0.32` |
| `ablate_core` | `0.08` / `−0.49` | `0.67` / `−1.40` | `0.42` / `+0.07` | `0.92` / `+0.09` |
| `ablate_rand` | `0.25` / `+0.23` | `0.67` / `−1.38` | `0.25` / `+0.98` | `0.92` / `+0.44` |

### `unsloth/Llama-3.2-3B` (recipient)

| Condition | `single_confirming` (`acc` / `u−p`) | `exhaustive_preserved` (`acc` / `u−p`) | `countermodel` (`acc` / `u−p`) | `exhaustive_empty` (`acc` / `u−p`) | Regs |
|---|---|---|---|---|---|
| `baseline` | `0.50` / `+0.22` | `0.67` / `−0.31` | `0.08` / `+0.68` | `0.00` / `+0.91` | — |
| `steer_native_a1` | `1.00` / `+2.02` | `0.00` / `+1.64` | `0.00` / `+2.47` | `0.00` / `+2.73` | — |
| `steer_rot_a1` | `0.58` / `+0.25` | `0.58` / `−0.12` | `0.00` / `+0.79` | `0.00` / `+0.85` | — |
| `steer_rand_a1` | `0.50` / `+0.26` | `0.67` / `−0.32` | `0.08` / `+0.62` | `0.00` / `+0.83` | — |
| `ablate_native` | `0.67` / `+0.62` | `0.08` / `+0.84` | `0.00` / `+1.19` | `0.00` / `+1.76` | — |
| `ablate_rand` | `0.58` / `+0.19` | `0.67` / `−0.34` | `0.08` / `+0.66` | `0.00` / `+0.90` | — |
| `weight_edit` (`ridge`, `a=1.5`, cap `0.03`) | `1.00` / `+2.64` | `0.00` / `+2.49` | `0.00` / `+3.08` | `0.00` / `+3.42` | `1/26` |

## Takeaway

Criterion 4 did exactly what it was designed to do: **without checking all four regimes, `Llama` `single_confirming = 1.00` with `1/26` regressions would have looked like a clean success.** Instead, the data shows that the mean-difference direction `single_confirming − exhaustive_preserved` is a **label-order-invariant global abstention bias vector**, not a selective epistemic-evidence circuit.

## Reproduction

```sh
HF_HUB_OFFLINE=1 PYTHONPATH=. uv --directory src/platos-weight-space run python scripts/run_core_prior_probe.py
```
