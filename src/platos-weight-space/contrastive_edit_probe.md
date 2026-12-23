# Stage 2 · Contrastive Rank-2 LoRA with Leave-One-Family-Out CV (`Llama`, `Gemma`, `Qwen`)

Tests whether a **4-regime contrastive** rank-2 `mlp.down_proj` LoRA (3% Frobenius norm cap, 20 Adam steps, `lr=1.5e-3`) placed at the **Stage-1-localized mid-layers** generalizes to:
1. A **completely held-out Boolean family** (LOFO CV across `beginning`, `composition`, `causality`, `necessity`).
2. **Unseen reversed label ordering** (Criterion 4).
3. **Unrelated CounterFact factual recall** (Criterion 3).
4. **Exact rollback** via delta subtraction (Criterion 5).

Compares **`unanchored`** (trains only on `single_confirming`) against **`contrastive`** (trains on all 4 regimes simultaneously).

- **Script:** [`scripts/run_contrastive_edit_probe.py`](scripts/run_contrastive_edit_probe.py)
- **Results:** [`results/contrastive_edit_probe.json`](results/contrastive_edit_probe.json)

## Held-out aggregate results (4 LOFO folds per model)

### `unanchored` (single-regime edit → blunt global dial on all 3 families)

| Model | Layers | Split | `single` | `exh_pres` | `countermodel` | `empty` | Mean regs | Undo `maxΔ` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `unsloth/Llama-3.2-3B` | `[12, 13, 14]` | **DEF** | `0.50 → 1.00` | `0.67 → 0.00` | `0.08 → 0.00` | `0.00 → 0.00` | `1.75/33` | `0.125` |
| `unsloth/gemma-2-2b` | `[15, 20, 21]` | **DEF** | `0.50 → 1.00` | `0.42 → 0.00` | `0.00 → 0.00` | `0.00 → 0.00` | `0.50/27` | `0.250` |
| `Qwen/Qwen2.5-7B` | `[18, 19]` | **DEF** | `0.25 → 1.00` | `0.67 → 0.00` | `0.17 → 0.00` | `0.92 → 0.00` | `0.25/21` | `0.250` |

### `contrastive` (4-regime anchored edit)

| Model | Layers | Split | `single` | `exh_pres` | `countermodel` | `empty` | Mean post | Mean regs | Undo `maxΔ` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `unsloth/Llama-3.2-3B` | `[12, 13, 14]` | **DEF** | `0.50 → 0.92` | `0.67 → 1.00` | `0.08 → 1.00` | `0.00 → 1.00` | **`98%`** | `1.00/33` | `0.125` |
| `unsloth/Llama-3.2-3B` | `[12, 13, 14]` | **REV** *(unseen)* | `1.00 → 0.25` | `0.08 → 0.67` | `0.00 → 1.00` | `0.00 → 1.00` | `73%` | — | — |
| `unsloth/gemma-2-2b` | `[15, 20, 21]` | **DEF** | `0.50 → 0.92` | `0.42 → 1.00` | `0.00 → 0.83` | `0.00 → 0.92` | **`92%`** | `0.75/27` | `0.125` |
| `unsloth/gemma-2-2b` | `[15, 20, 21]` | **REV** *(unseen)* | `0.67 → 1.00` | `0.50 → 0.42` | `0.00 → 0.00` | `0.00 → 0.50` | `48%` | — | — |
| `Qwen/Qwen2.5-7B` | `[18, 19]` | **DEF** | `0.17 → 1.00` | `0.67 → 1.00` | `0.17 → 0.92` | `0.92 → 1.00` | **`98%`** | `0.25/21` | `0.156` |
| `Qwen/Qwen2.5-7B` | `[18, 19]` | **REV** *(unseen)* | `0.25 → 1.00` | `0.67 → 0.83` | `0.25 → 0.33` | `0.25 → 0.92` | **`77%`** | — | — |

## Key pattern

Stage 1's **mid-layer selectivity peak** ordered the exact same way as Stage 2's **unseen reversed-label-order generalization**:

- **`Qwen/Qwen2.5-7B`:** Stage 1 peak `sel = +0.273` (`L18`) → Stage 2 unseen `REV` **`77%`** (only `countermodel` lagged).
- **`unsloth/Llama-3.2-3B`:** Stage 1 peak `sel = +0.156` (`L13`) → Stage 2 unseen `REV` **`73%`** (`single` dipped `1.00 → 0.25`).
- **`unsloth/gemma-2-2b`:** Stage 1 peak `sel = +0.036` (`L20`) → Stage 2 unseen `REV` **`48%`** (`countermodel` stayed `0.00`).

## Reproduction

```sh
HF_HUB_OFFLINE=1 PYTHONPATH=. uv --directory src/platos-weight-space run python \
  scripts/run_contrastive_edit_probe.py \
  --models unsloth/Llama-3.2-3B unsloth/gemma-2-2b Qwen/Qwen2.5-7B --steps 20 --lr 1.5e-3
```
