# Stage 1 · Layer × Component Activation Patching (`Qwen2.5-7B`, `Llama-3.2-3B`, `gemma-2-2b`)

Full-depth sweep of last-token `attn`, `mlp`, and `resid` outputs (246 sites across 3 model families). At each site, adds the mean difference `mean(single_confirming) − mean(exhaustive_preserved)` and measures the `(undetermined − preserved)` margin shift across all four A3 regimes.

- **Script:** [`scripts/run_activation_patching.py`](scripts/run_activation_patching.py)
- **Results:** [`results/activation_patching.json`](results/activation_patching.json)
- **Selectivity:** `sel = 0.5*(du_single + du_exh) − 0.5*(du_cm + du_empty)`

## Key finding: mid-layer selectivity vs. late-layer global dial

Earlier multi-layer probes missed selectivity because **massive late-layer global shifts drowned out sharper mid-layer sites**:

- **`Qwen/Qwen2.5-7B` (28 layers):**
  - Late layers (`L22–L27 resid`) are huge blunt dials (`du_exh = +1.18 to +1.49`, `sel = −0.070 to −0.306`).
  - **`L18` (64% depth) spikes in selectivity across all three components:** `L18 resid` **`sel = +0.273`** (`du_exh=+0.268, du_cm=−0.159, du_emp=−0.016`), `L18 attn` **`sel = +0.221`**, `L18 mlp` **`sel = +0.202`**.
- **`unsloth/Llama-3.2-3B` (28 layers):**
  - Late layers (`L19–L23 resid`) are blunt dials (`du_exh = +0.65 to +0.77`, `sel = −0.047 to +0.033`).
  - **`L12–L14` (43–50% depth) peaks in selectivity:** `L13 resid` **`sel = +0.156`** (`du_exh=+0.383, du_cm=+0.208, du_emp=+0.156`), `L14 resid` **`sel = +0.112`**, `L12 attn` **`sel = +0.086`** (`du_cm=−0.003, du_emp=−0.021`).
- **`unsloth/gemma-2-2b` (26 layers):**
  - **Sign-flipped and nearly non-selective:** top-magnitude sites (`L21 attn`, `L25 resid`, `L21 resid`) shift all four regimes *negative* (`−0.20 to −0.30`) with `sel ≈ 0.00` (max `sel = +0.036` at `L20 resid`).

## Top sites per model

| Model | Peak magnitude site | `du_exh` | `sel` | Peak selectivity site | `du_exh` | `du_cm` | `du_emp` | `sel` |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `Qwen/Qwen2.5-7B` | `L27 resid` | `+1.492` | `−0.070` | `L18 resid` | `+0.268` | `−0.159` | `−0.016` | **`+0.273`** |
| `unsloth/Llama-3.2-3B` | `L20 resid` | `+0.766` | `+0.033` | `L13 resid` | `+0.383` | `+0.208` | `+0.156` | **`+0.156`** |
| `unsloth/gemma-2-2b` | `L21 attn` | `−0.302` | `−0.005` | `L20 resid` | `−0.083` | `−0.177` | `−0.156` | **`+0.036`** |

## Next stage

Feed the localized peak layers (`Qwen: [18, 19]`, `Llama: [12, 13, 14]`, `Gemma: [15, 20, 21]`) into **Stage 2** ([`scripts/run_contrastive_edit_probe.py`](scripts/run_contrastive_edit_probe.py)): rank-2 `mlp.down_proj` LoRA with **leave-one-family-out CV**, comparing `unanchored` vs. 4-regime `contrastive` training on held-out families, reversed label order, unrelated CounterFact recall, and exact undo.
