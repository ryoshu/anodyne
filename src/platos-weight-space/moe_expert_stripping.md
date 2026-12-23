# Cognitive Core Campaign 4 · MoE Expert-Level Fact Stripping (`Qwen3-30B-A3B`)

Tests the MoE Cognitive Core hypothesis from Campaign 3: because a Mixture-of-Experts
router already partitions general syntax/extraction from entity-specific factual lookup
at the **expert** level, pruning routed experts by router activation mass on cognitive
primitives (`A3` + `ARC-Easy` train) should strip encyclopedic trivia **more cleanly**
than dense MLP channel slicing.

## Setup

- **Model:** `mlx-community/Qwen3-30B-A3B-4bit` (`30.5B` total / `3.3B` active, `48` MoE
  layers, `128` routed experts/layer, `top-8`, `enable_thinking=False`).
- **Calibration (zero overlap with eval, zero trivia):** Cumulative top-8 router
  probability mass per expert across `52` `A3` Boolean extraction reports (`a3_only`) and
  `100` `ARC-Easy` **train** questions (`multiskill_50_50`: 50/50 normalized mass).
- **Held-out evaluation:** `60` baseline-recalled CounterFact trivia facts, `64`
  out-of-domain `GA4` software-verification reports (full greedy JSON generation →
  deterministic policy), and `100` `ARC-Easy` **test** questions.
- **Expert pruning:** Masking pruned experts to `-1e9` before router softmax (exact
  equivalent of physically deleting those experts from `switch_mlp` and `gate`) across
  `25%` (`96` kept), `50%` (`64` kept), `75%` (`32` kept), and `87.5%` (`16` kept).

## Results (Pareto frontier)

| Method | Experts pruned | Kept / 128 | Held-out CounterFact (`60`) | Held-out OOD `GA4` (`64`) | `GA4` valid JSON | `ARC-Easy` test (`100`) |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline** | `0%` | `128` | `100.0%` | `100.0%` | `100.0%` | `98.0%` |
| `random` | `25.0%` | `96` | `15.0%` | `62.5%` | `82.8%` | `88.9%` |
| `random` | `50.0%` | `64` | `11.7%` | **`0.0%`** | `0.0%` | `44.4%` |
| `random` | `75.0%` | `32` | `0.0%` | **`0.0%`** | `0.0%` | `26.3%` |
| `random` | `87.5%` | `16` | `0.0%` | **`0.0%`** | `0.0%` | `31.3%` |
| `a3_only` | `25.0%` | `96` | `36.7%` | `100.0%` | `100.0%` | `76.8%` |
| **`a3_only`** | **`50.0%`** | **`64`** | **`5.0%`** | **`100.0%`** | `100.0%` | `45.5%` |
| **`a3_only`** | **`75.0%`** | **`32`** | **`0.0%`** | **`98.4%`** | `98.4%` | `37.4%` |
| `a3_only` | `87.5%` | `16` | `0.0%` | `0.0%` | `0.0%` | `26.3%` |
| `multiskill_50_50` | `25.0%` | `96` | `35.0%` | `100.0%` | `100.0%` | `96.0%` |
| **`multiskill_50_50`** | **`50.0%`** | **`64`** | **`8.3%`** | **`100.0%`** | **`100.0%`** | **`96.0%`** |
| `multiskill_50_50` | `75.0%` | `32` | `0.0%` | `3.1%` | `3.1%` | `76.8%` |
| `multiskill_50_50` | `87.5%` | `16` | `0.0%` | `0.0%` | `0.0%` | `62.6%` |

## Interpretation

1. **MoE expert stripping beats dense MLP slicing cleanly:** At `50%` experts pruned
   (`64/128` kept per layer—deleting half of all routed experts), `multiskill_50_50`
   wiped out **`91.7%` of held-out CounterFact trivia (`100.0% → 8.3%`)** while retaining
   **`100.0%` (`64/64`)** on held-out OOD `GA4` extraction **and `96.0%` on held-out
   `ARC-Easy` test** (**`98.0%` of baseline**, vs. `81.8%` on dense `Qwen2.5-7B` at `50%`
   MLP pruning). Matched `random` expert pruning at `50%` collapsed `GA4` to **`0.0%`**
   and `ARC-Easy` to `44.4%`.
2. **Complete trivia erasure (`0.0%`) at `75%` experts pruned (`a3_only`):** Deleting
   **75% of all routed experts** (`32/128` kept) annihilated **`100.0%` of held-out
   CounterFact trivia (`0.0%` recall)** while still holding **`98.4%` (`63/64`)** on
   held-out OOD `GA4` extraction.
3. **Why `multiskill_50_50` drops `GA4` at `75%` (`32` experts) while keeping `ARC` at
   `76.8%`:** At `32` experts/layer, splitting the budget 50/50 between `A3` and `ARC`
   crowds out a few JSON-formatting experts needed by `GA4`, whereas `64` experts/layer
   (`50%` pruned) comfortably fits **both** the extraction core and the `ARC-Easy`
   reasoning core (`100.0%` `GA4` + `96.0%` `ARC-Easy`) with `91.7%` of trivia gone.

## Reproduction

```sh
cd src/platos-weight-space
HF_HUB_OFFLINE=1 /Users/ryoshu/.pyenv/versions/3.11.14/bin/python -B scripts/run_moe_expert_stripping.py
```

- [Runner](scripts/run_moe_expert_stripping.py)
- [Raw results](results/moe_expert_stripping.json)
