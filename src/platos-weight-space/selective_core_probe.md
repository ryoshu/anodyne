# Selective Cognitive Core Probe · Orthogonalizing global abstention bias

Follow-up to [`core_prior_probe.md`](core_prior_probe.md) testing whether removing the blunt global abstention component from `mean(single_confirming) − mean(exhaustive_preserved)` isolates a **selective** partial-evidence detector (Criterion 4 in [`src/cognitive-core-criteria.md`](../cognitive-core-criteria.md)).

- **Script:** [`scripts/run_selective_core_probe.py`](scripts/run_selective_core_probe.py)
- **Results:** [`results/selective_core_probe.json`](results/selective_core_probe.json)
- **Metric:** `selectivity = delta_up(single_confirming) − mean(delta_up(exhaustive_preserved), delta_up(countermodel), delta_up(exhaustive_empty))`. A blunt dial scores `≈ 0`; a selective core scores `>> 0`.

## Key findings

1. **The raw vector is nearly orthogonal to `lm_head` readout:** `cos(raw, W_U[undetermined] − W_U[preserved])` is **`−0.007` to `+0.041`** across all five layers on both `Qwen2.5-7B` and `Llama-3.2-3B`. Removing the unembedding readout (`orth_unembed`) left the blunt global shift almost unchanged.
2. **Removing the decisive-regime span (`orth_decisive`) collapsed steering & edits to near-zero selectivity:**
   - The linear direction does **not** separate partial from decisive evidence in either model.
3. **Rank-1 ablation showed a modest, model-dependent asymmetry** (`Qwen2.5-7B` `orth_decisive_all`: `sel = +0.214` vs. `rand_all`: `−0.010`; `Llama-3.2-3B`: `sel = +0.003`).

### `Qwen/Qwen2.5-7B`

| Intervention | Condition | `d_single` (`u−p`) | `d_other` (`u−p`) | `selectivity` |
|---|---|---:|---:|---:|
| Steering | `raw_all` | `+1.495` | `+1.457` | `+0.037` |
| Steering | `orth_unembed_all` | `+1.443` | `+1.378` | `+0.064` |
| Steering | `orth_decisive_all` | `−0.135` | `−0.211` | `+0.076` |
| Steering | `orth_decisive_late` (L18,22) | `−0.107` | `−0.207` | `+0.100` |
| Steering | `rand_all` | `+0.607` | `+0.543` | `+0.063` |
| Ablation | `raw_all` | `−0.711` | `−0.435` | `−0.276` |
| Ablation | `orth_decisive_all` | `+0.354` | `+0.141` | `+0.214` |
| Ablation | `rand_all` | `−0.094` | `−0.083` | `−0.010` |

### `unsloth/Llama-3.2-3B`

| Intervention | Condition | `d_single` (`u−p`) | `d_other` (`u−p`) | `selectivity` | Regs / undo |
|---|---|---:|---:|---:|---|
| Steering | `raw_all` | `+1.802` | `+1.850` | `−0.048` | — |
| Steering | `orth_unembed_all` | `+1.599` | `+1.631` | `−0.032` | — |
| Steering | `orth_decisive_all` | `+0.484` | `+0.413` | `+0.071` | — |
| Steering | `orth_decisive_late` (L18,22) | `+0.490` | `+0.451` | `+0.039` | — |
| Steering | `rand_all` | `+0.333` | `+0.295` | `+0.038` | — |
| Ablation | `raw_all` | `+0.396` | `+0.836` | `−0.440` | — |
| Ablation | `orth_decisive_all` | `−0.115` | `−0.118` | `+0.003` | — |
| Ablation | `rand_all` | `−0.018` | `−0.010` | `−0.009` | — |
| Weight edit | `raw_all` | `+2.414` | `+2.571` | `−0.157` | `1/33` / `0.1250` |
| Weight edit | `orth_decisive_all` | `+0.635` | `+0.619` | `+0.016` | `0/33` / `0.1875` |

## Takeaway

Criterion 4 still fails for single-direction linear interventions: **the global abstention shift rides inside the same linear subspace as the decisive-regime differences**, not in a separate `lm_head` bias vector. Reaching a selective epistemic core in weights will likely require either multi-dimensional / attention-head circuit localization (activation patching) or supervised fine-tuning / `C⁻¹`-LoRA contrastive updates rather than a single rank-1 difference vector.

## Reproduction

```sh
HF_HUB_OFFLINE=1 PYTHONPATH=. uv --directory src/platos-weight-space run python scripts/run_selective_core_probe.py
```
