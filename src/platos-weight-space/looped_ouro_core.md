# Cognitive Core Campaign 5 · Looped Language Model (`ByteDance/Ouro-2.6B`)

Tests both halves of the looped-transformer Cognitive Core hypothesis on
`ByteDance/Ouro-2.6B` (`2.67B` params, `48` shared SwiGLU layers × `4` recurrent loops =
`192` effective layers, `intermediate_size = 5632`):

1. **Part A (Loop-depth scaling):** Does increasing recurrent depth (`total_ut_steps = 1 → 4`)
   fix `A3` report-only partial-confirmation abstention without an external kernel, and how
   do extraction (`GA4`), reasoning (`ARC-Easy`), and factual trivia (`CounterFact`) scale
   across loops?
2. **Part B (Shared-weight MLP pruning ceiling):** Does a looped model with narrow shared
   MLPs (`5,632`) have a tighter pruning ceiling than wider dense models (`35%` at 2.6–3.2B,
   `65%` at 7.6B) and MoE (`50–75%`)?

*Note:* To avoid a transformers v5 KV-cache bug in `OuroForCausalLM.generate`, `GA4`
extraction is evaluated via exact 3-step teacher-forced greedy boolean logits
(`use_cache=False`) feeding `ga4_mod.policy(...)`.

## Part A · Recurrent loop depth (`total_ut_steps = 1, 2, 3, 4`, unpruned)

| Loops (`eff. layers`) | CounterFact (`80`) | Held-out OOD `GA4` (`64`) | `GA4` scope | `ARC-Easy` test (`100`) | `A3` verdict pairs (`orig` / `scoped`) |
|---|---:|---:|---:|---:|---:|
| `1` (`48`) | `12.5%` | `60.9%` | `100.0%` | `85.9%` | `0/20` · `0/20` |
| **`2` (`96`)** | **`33.8%`** | **`100.0%`** | **`100.0%`** | **`96.0%`** | `0/20` · `0/20` |
| `3` (`144`) | `82.5%` | `100.0%` | `100.0%` | **`99.0%`** | `0/20` · `0/20` |
| `4` (`192`) | `98.8%` | `100.0%` | `100.0%` | `98.0%` | `0/20` · `0/20` |

## Part B · Shared-weight MLP pruning ceiling (`4` loops)

| Method | MLP pruned | Est. total params | CounterFact (`80`) | Held-out OOD `GA4` (`64`) | `GA4` scope | `ARC-Easy` test (`100`) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (`4` loops) | `0%` | `2.67B` | `98.8%` | `100.0%` | `100.0%` | `98.0%` |
| `random` | `20%` | `2.34B` | `33.8%` | `45.3%` | `70.3%` | `69.7%` |
| `random` | `35%` | `2.09B` | `0.0%` | `26.6%` | `56.2%` | `26.3%` |
| `random` | `50%` | `1.84B` | `0.0%` | `28.1%` | `53.1%` | `26.3%` |
| `a3_only` | `20%` | `2.34B` | `68.8%` | `100.0%` | `100.0%` | `88.9%` |
| `a3_only` | `35%` | `2.09B` | `46.2%` | `100.0%` | `100.0%` | `72.7%` |
| **`a3_only`** | **`50%`** | **`1.84B`** | **`15.0%`** | **`100.0%`** | **`100.0%`** | `30.3%` |
| `multiskill_50_50` | `20%` | `2.34B` | `68.8%` | `100.0%` | `100.0%` | `96.0%` |
| **`multiskill_50_50`** | **`35%`** | **`2.09B`** | **`45.0%`** | **`100.0%`** | **`100.0%`** | **`88.9%`** |
| `multiskill_50_50` | `50%` | `1.84B` | `16.2%` | `71.9%` | `87.5%` | `66.7%` |

## Interpretation

1. **Loop depth itself separates extraction/reasoning from parametric trivia (zero pruning):**
   Stopping at **`2` loops** already saturates `GA4` (`100.0%`) and `ARC-Easy` (`96.0%`)
   while leaving **66% of CounterFact trivia unretrieved (`33.8%`)**. Loops `3` and `4`
   are spent primarily unlocking parametric factual recall (`33.8% → 82.5% → 98.8%`).
2. **Latent loops still do *not* solve the `A3` verdict boundary (`0/20` at all depths):**
   Even with `192` effective layers and `99.0%` `ARC-Easy`, `Ouro-2.6B` scored **`0/20`**
   order-invariant confirming pairs on `A3` report-only verdicts under both `orig` and
   `scoped` options—reinforcing that the epistemic verdict boundary is externalized even
   for looped reasoning models.
3. **Looped recurrence actually *increased* pruning resilience vs. same-sized dense models
   (hypothesis 2b falsified):** Whereas dense `Llama-3.2-3B` and `gemma-2-2b` broke
   `a3_only` at `50%` (`32.8%` / `43.8%` `GA4`) and `multiskill` at `35%`, `Ouro-2.6B`
   held **`100.0%` `GA4` at `50%` `a3_only` (`~1.84B` total params, `CF = 15.0%`)** and
   **`100.0%` `GA4` + `88.9%` `ARC-Easy` at `35%` `multiskill` (`~2.09B` total params)**—the
   smallest 100%-`GA4` fact-stripped core across all five architectures tested.

## Reproduction

```sh
cd src/platos-weight-space
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=. .venv/bin/python -B scripts/run_looped_ouro_core.py
```

- [Runner](scripts/run_looped_ouro_core.py)
- [Raw results](results/looped_ouro_core.json)
