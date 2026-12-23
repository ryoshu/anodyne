# Cognitive Core Campaign 3 · Fact-Stripping MLP Structured Pruning (Criterion 3)

Following Campaign 2 ([`extraction_core_results.md`](extraction_core_results.md))—which
showed that `Qwen2.5-7B-Instruct`'s 100%-reliable structured extraction is **distributed**
rather than a 4D linear residual subspace—this experiment tests **Criterion 3 (Compact
Sufficiency & Retention)** via **structured MLP channel pruning**.

**Question:** Can we prune MLP channels calibrated solely on **52 Boolean `A3` extraction
prompts** to strip encyclopedic factual trivia (**held-out CounterFact**) while retaining
out-of-domain structured extraction (**held-out `GA4`, 64 software-verification reports**)?

## Method

- **Model:** `Qwen/Qwen2.5-7B-Instruct` (`28` layers, `18,944` SwiGLU MLP channels/layer).
- **Disjoint splits (zero leakage):**
  - *Calibration:* `52` `A3` Boolean extraction prompts (`default` JSON) and `80`
    baseline-recalled CounterFact facts (`cf_cal`, drawn from the first 1,500 CounterFact
    rows).
  - *Held-out evaluation:* `80` disjoint baseline-recalled CounterFact facts (`cf_eval`),
    `64` out-of-domain `GA4` software-verification reports (full greedy JSON generation
    `max_new_tokens=64` → deterministic policy), and `100` `ARC-Easy` test questions.
- **Channel importance:** Wanda/Minitron-style output contribution norm
  $s_c^{(\ell)}(D) = \mathbb{E}_{x \in D}[\,|z_c^{(\ell)}(x)| \cdot \|W_{\text{down}, :, c}^{(\ell)}\|_2\,]$
  on `A3` (`s_a3`) and `cf_cal` (`s_cf`).
- **Three pruning arms** across per-layer MLP sparsities `20%`, `35%`, `50%`, `65%`:
  1. `random`: zero a random `p` fraction of MLP channels per layer.
  2. `extraction_keep`: keep the top `(1 - p)` channels ranked by `s_a3`.
  3. `contrastive_fact_strip`: prune the lowest `log((s_a3 + 1e-6) / (s_cf + 1e-6))`.

## Results (Pareto frontier)

| Method | MLP pruned | Held-out CounterFact trivia (`80`) | Held-out OOD `GA4` policy (`64`) | `GA4` scope | `GA4` valid JSON | `ARC-Easy` (`100`) |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline** | `0%` | `98.8%` | `100.0%` | `100.0%` | `100.0%` | `98.0%` |
| `random` | `20%` | `40.0%` | `14.1%` | `14.1%` | `14.1%` | `89.9%` |
| `random` | `35%` | `27.5%` | `0.0%` | `0.0%` | `0.0%` | `64.6%` |
| `random` | `50%` | `10.0%` | `0.0%` | `0.0%` | `0.0%` | `31.3%` |
| `random` | `65%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `28.3%` |
| **`extraction_keep`** | **`20%`** | `45.0%` | **`100.0%`** | `100.0%` | `100.0%` | `87.9%` |
| **`extraction_keep`** | **`35%`** | **`28.7%`** | **`100.0%`** | `100.0%` | `100.0%` | `74.8%` |
| **`extraction_keep`** | **`50%`** | **`11.2%`** | **`100.0%`** | `100.0%` | `100.0%` | `52.5%` |
| **`extraction_keep`** | **`65%`** | **`10.0%`** | **`100.0%`** | `100.0%` | `100.0%` | `37.4%` |
| `contrastive_fact_strip` | `20%` | `0.0%` | `57.8%` | `73.4%` | `100.0%` | `39.4%` |
| `contrastive_fact_strip` | `35%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `25.2%` |
| `contrastive_fact_strip` | `50%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `26.3%` |
| `contrastive_fact_strip` | `65%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `26.3%` |

## Interpretation

1. **Positive Criterion 3 result — an extractable structured subnetwork core exists:**
   Calibrating MLP importance on **52 Boolean `A3` prompts alone** (`extraction_keep`)
   and pruning **65% of all MLP channels across all 28 layers** wiped out **90% of
   held-out CounterFact factual trivia (`98.8% → 10.0%`)** while retaining **100.0%
   (`64/64`, `100.0%` valid JSON)** on held-out out-of-domain software-verification
   extraction (`GA4`, both `ci_log` and `pr_narrative`). Matched `random` pruning
   collapsed `GA4` to `14.1%` at `20%` and **`0.0%`** at `35%–65%`.
2. **Separation of trivia vs. science facts vs. pure extraction:** At `35%` MLP pruned,
   `extraction_keep` already cuts CounterFact trivia by 71% (`28.7%`) while holding `GA4`
   at `100.0%` and `ARC-Easy` at `74.8%`. Pushing to `65%` strips both CounterFact
   (`10.0%`) and fact-dependent `ARC-Easy` science questions (`37.4%`) while leaving
   pure structured extraction (`GA4`) completely intact (`100.0%`).
3. **Why ratio pruning (`contrastive_fact_strip`) collapsed:** High-magnitude shared
   language/syntax backbone channels fire strongly on *both* `A3` and CounterFact, giving
   a ratio near `1` that ranks below noisy channels with tiny `CF` denominators. Ranking
   directly by `s_a3` (`extraction_keep`) preserves the shared syntax + extraction core
   while naturally dropping trivia-only MLP channels.

## Reproduction

```sh
cd src/platos-weight-space
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=. .venv/bin/python -B scripts/run_fact_stripping_pruning.py
```

- [Runner](scripts/run_fact_stripping_pruning.py)
- [Raw results](results/fact_stripping_pruning.json)
