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

## Stress tests on the 65% `A3`-only core (`run_pruned_core_stresstest.py`)

Testing where the 65% `A3`-only core breaks revealed that `65%` sits right on the knife-edge:

- **Sparsity cliff (`GA4` policy / CounterFact):** `65%`: `100.0%` / `10.0%` → **`70%`**: `60.9%` / `8.8%` → `75%`: `56.2%` / `2.5%` → `80%`: `32.8%` / `0.0%` → `85%`: `10.9%` / `0.0%`.
- **Stage 0 invariance on `GA4` at `65%`:** `permuted` scope `100.0%` (`71.9%` exact, `0` parse errors), `inverted` (`partial`) `90.6%` (`89.1%` exact, `0` parse errors), `adversarial` `92.2%` (`5` parse errors), `default` `82.8%` (`11` parse errors).
- **Messy real-world CI/pytest logs (unseen 5-field JSON schema, 8 logs):** `0%` baseline hit `87.5%` exact (`95.0%` field acc, `100%` valid JSON), while `65%` `A3`-only dropped to **`12.5%`** (over-specialized to the 3-field schema at the cliff edge; at `50%` `A3`-only held **`62.5%` exact / `90.0%` field acc**).
- **Absent-context abstention (40 held-out CF facts):** `0%` baseline already abstained `100.0%` (`0%` leak); `65%` slipped to `85.0%` (`5%` leak).

## Multi-skill calibration & physical checkpoint export (`build_multiskill_core.py`)

Mixing `50%` `A3` extraction + `50%` `ARC-Easy` **train** split (`multiskill_50_50`, zero overlap with `ARC-Easy` test and zero CounterFact trivia) rescued general reasoning while preserving fact stripping:

| Arm | MLP pruned | Params | CounterFact (`80`) | `GA4` (`64`) | `ARC-Easy` test (`100`) | Messy CI (`8`, exact / field) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | `0%` | `7.62B` | `98.8%` | `100.0%` | `98.0%` | `87.5%` / `95.0%` |
| `a3_only` | `50%` | `4.76B` | `11.2%` | `100.0%` | `52.5%` | `62.5%` / `90.0%` |
| **`multiskill_50_50`** | **`50%`** | **`4.76B`** | **`8.8%`** | **`98.4%`** | **`80.8%`** | `50.0%` / `67.5%` |
| `a3_only` | `65%` | `3.91B` | `10.0%` | `100.0%` | `37.4%` | `12.5%` / `12.5%` |
| `multiskill_50_50` | `65%` | `3.91B` | `3.8%` | `100.0%` | `63.6%` | `12.5%` / `25.0%` |

**Standalone physical export (`cache/qwen2.5-core-multiskill-50pct`, `intermediate_size = 9472`):** Physically slicing `gate_proj`, `up_proj`, and `down_proj` and reloading via standard `AutoModelForCausalLM.from_pretrained(...)` with **zero custom hooks** produced a **`4.76B` (`-37.5%` parameters)** checkpoint running at **`174.2 tok/s`** vs. `137.1 tok/s` baseline (**`1.27×` faster**), scoring **`98.4%`** on held-out OOD `GA4`, **`81.8%`** on held-out `ARC-Easy` test (`83.5%` of baseline, clearing Criterion 3's ≥80% target), and **`8.8%`** on held-out CounterFact trivia (**91% of memorized trivia stripped**).

## Cross-family replication (`run_pruning_crossfamily.py`)

Testing the identical `A3`-calibrated (`a3_only`) and multi-skill (`multiskill_50_50`) MLP pruning protocol on two additional model families (`unsloth/Llama-3.2-3B`, SwiGLU; `unsloth/gemma-2-2b`, GeGLU) using a 2-shot `A3` JSON prefix confirmed that the separation replicates across all three families, with the safe pruning ceiling scaling with model width (`35%` at 2.6B–3.2B vs. `65%` at 7.6B):

| Model | Arm | MLP pruned | CounterFact (`80`) | Held-out OOD `GA4` (`64`) | `GA4` valid JSON | `ARC-Easy` test (`100`) |
|---|---|---:|---:|---:|---:|---:|
| `Llama-3.2-3B` (`3.21B`) | Baseline | `0%` | `98.8%` | `100.0%` | `100.0%` | `82.8%` |
| `Llama-3.2-3B` | `random` | `35%` | `0.0%` | **`0.0%`** | `0.0%` | `20.2%` |
| `Llama-3.2-3B` | **`a3_only`** | **`35%`** | **`25.0%`** | **`96.9%`** | `100.0%` | `40.4%` |
| `Llama-3.2-3B` | **`multiskill_50_50`** | **`20%`** | **`33.8%`** | **`100.0%`** | `100.0%` | **`72.7%`** (`87.8%` base) |
| `gemma-2-2b` (`2.61B`) | Baseline | `0%` | `97.5%` | `92.2%` | `100.0%` | `75.8%` |
| `gemma-2-2b` | `random` | `35%` | `10.0%` | **`0.0%`** | `0.0%` | `27.3%` |
| `gemma-2-2b` | **`a3_only`** | **`35%`** | **`20.0%`** | **`89.1%`** (`96.6%` base) | `100.0%` | `34.3%` |
| `gemma-2-2b` | **`multiskill_50_50`** | **`20%`** | **`41.2%`** | **`95.3%`** | `100.0%` | **`58.6%`** (`77.3%` base) |

At `35%` MLP pruning, `random` pruning collapsed `GA4` to **`0.0%`** on both `Llama-3.2-3B` and `gemma-2-2b`, whereas `a3_only` wiped out **75–80% of held-out CounterFact trivia** while retaining **`96.9%`** (`Llama`) and **`89.1%`** (`Gemma`, `96.6%` of baseline) with `100.0%` valid JSON.

## Reproduction

```sh
cd src/platos-weight-space
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=. .venv/bin/python -B scripts/run_fact_stripping_pruning.py
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=. .venv/bin/python -B scripts/run_pruned_core_stresstest.py
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=. .venv/bin/python -B scripts/build_multiskill_core.py --export-sparsity 0.50
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=. .venv/bin/python -B scripts/run_pruning_crossfamily.py
```

- [Sweep runner](scripts/run_fact_stripping_pruning.py) · [Sweep JSON](results/fact_stripping_pruning.json)
- [Stress test runner](scripts/run_pruned_core_stresstest.py) · [Stress test JSON](results/pruned_core_stresstest.json)
- [Multi-skill & export runner](scripts/build_multiskill_core.py) · [Export JSON](results/multiskill_core.json)
- [Cross-family runner](scripts/run_pruning_crossfamily.py) · [Cross-family JSON](results/pruning_crossfamily.json)
