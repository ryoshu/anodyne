# Cognitive Core Campaign 6 · Looped MoE (`thinkingmachines/Inkling-2-Mini`)

Tests the **Looped MoE** architecture (`mlx-community/Inkling-2-Mini-OptiQ-4bit`, loaded
via `mlx-optiq` + `mlx-lm`): `26.4B` physical params (`~3.4B` active), `24` physical MoE
layers (`128` routed experts/layer, `top-8`) where middle layers `6–17` loop **3×** (`48`
effective layers). Combines the loop-depth sweep from Campaign 5 (`Ouro-2.6B`) with the
expert-level fact stripping from Campaign 4 (`Qwen3-30B-A3B`).

## Part A · Loop depth sweep (`1, 2, 3` loops on layers `6–17`, unpruned)

| Loops (`eff. layers`) | CounterFact (`60`) | `ARC-Easy` test (`100`) | `GA4` TF-JSON* (`64`) | `A3` verdict pairs (`orig` / `scoped`) |
|---|---:|---:|---:|---:|
| `1` (`24L`) | `76.7%` | `67.7%` | `87.5%` | `0/20` · `0/20` |
| **`2` (`36L`)** | `86.7%` | **`96.0%`** | `75.0%` | `0/20` · `0/20` |
| `3` (`48L`) | `100.0%` | **`97.0%`** | `75.0%` | `0/20` · `0/20` |

## Part B & C · Expert-level fact stripping (`3` loops, plus `2` loops + `50%`)

| Loops & method | Experts pruned (kept / 128) | CounterFact (`60`) | `ARC-Easy` test (`100`) | `GA4` TF-JSON* (`64`) |
|---|---:|---:|---:|---:|
| `3L` Baseline | `0%` (`128`) | `100.0%` | `97.0%` | `75.0%` |
| `3L` `random` | `25%` (`96`) | `58.3%` | `89.9%` | `75.0%` |
| `3L` `random` | `50%` (`64`) | `31.7%` | `82.8%` | `87.5%` |
| `3L` `random` | `75%` (`32`) | `26.7%` | **`28.3%`** | `60.9%` |
| `3L` `a3_only` | `25%` (`96`) | `61.7%` | `84.8%` | `73.4%` |
| `3L` `a3_only` | `50%` (`64`) | `26.7%` | `63.6%` | `71.9%` |
| `3L` `a3_only` | `75%` (`32`) | `10.0%` | `40.4%` | `42.2%` |
| `3L` `multiskill_50_50` | `25%` (`96`) | `56.7%` | `97.0%` | `76.6%` |
| `3L` `multiskill_50_50` | `50%` (`64`) | `28.3%` | **`96.0%`** | `67.2%` |
| **`3L` `multiskill_50_50`** | **`75%` (`32`)** | **`16.7%`** | **`94.9%`** (`97.8%` base) | `32.8%` |
| `2L` `multiskill_50_50` | `50%` (`64`) | `46.7%` | `89.9%` | `75.0%` |

*\*Methodological caveat & Experiment 14 + Campaign 6b native-thinking follow-ups:* `Inkling-2-Mini` is an always-thinking reasoning model whose chat template expects a `<|content_thinking|>` trace before answering. Teacher-forcing `{"exhaustive":` directly after the assistant prompt skipped its thinking block and capped baseline `GA4` at `75.0%`. Follow-ups with native thinking enabled ([Exp 14](../kant-transcendental/experiments/14-rl-thinking-a3-verdicts-results.md) & [Campaign 6b](core_wake_sleep_and_exports.md)) resolved both questions:
- **Unpruned `0%` baseline:** **`GA4 = 93.8%` (`15/16` parsed and `15/15` exact)**, AND **`A3 orig_think = 48/48` (`16/16` partial, `4/4` order-invariant confirming pairs)** — the first model in the project to break the unmodified A3 report-only partial-confirmation wall.
- **`50%` `multiskill_50_50` pruned (`64/128` experts, standalone physical export `9.16 GB` on disk, zero hooks):** Verified on a **single unified `--schema-cal` exported checkpoint** ([run_inkling2_export_and_parity.py](scripts/run_inkling2_export_and_parity.py), [inkling2_export_parity.json](results/inkling2_export_parity.json), sliced in `6.5s` with zero re-quantization): **`CF = 25.0%` (`-75.0%` trivia)**, **`ARC-Easy = 96.0%`** (`99.0%` of base), **`GA4 = 100.0%` (`16/16`)**, AND **`A3 orig_think = 47/48` (`3/4` order-invariant confirming pairs)** (`27.7 tok/s` without `DSpark`). This closes the mask-parity loose end and makes `Inkling-2-Mini` (`50%`) a standalone Cognitive Core that also solves unmodified A3 verdicts.
- **`75%` `multiskill_50_50` pruned (`32/128` experts, `~7.8B` / `~4.5 GB`):** Generative `<|content_thinking|> + JSON` collapses even with schema calibration (`GA4 = 6.2%`; `25.0%` without) while 1-token `ARC-Easy` stays `94.9%`, matching `Qwen3-30B-A3B`'s `75%` generative cliff.

## Interpretation

1. **Looped MoE holds `94.9%` `ARC-Easy` even at `75%` experts deleted (`32/128` kept):**
   Deleting three-quarters of all routed experts (`26.4B → ~7.8B` total params, `~4.5 GB`
   4-bit) via `multiskill_50_50` wiped out **`83.3%` of CounterFact trivia (`16.7%`)**
   while retaining **`94.9%` on held-out `ARC-Easy` test** (**`97.8%` of baseline**, vs.
   **`28.3%`** for random pruning at `75%`, and vs. `76.8%` on non-looped `Qwen3-30B-A3B`
   at `75%` `multiskill_50_50`). Looping + MoE gave the highest high-sparsity reasoning
   retention across all six campaigns.
2. **Loop 2 drives reasoning (`67.7% → 96.0%` `ARC-Easy`), while experts store trivia
   even in loop 1:** Unlike looped-dense `Ouro-2.6B` (`12.5%` CounterFact at 1 loop),
   `Inkling-2-Mini` already recalled `76.7%` of CounterFact at 1 loop because its 128
   routed experts act as wide factual lookup tables on pass 1.
3. **Verdict boundary remains `0/20` without thinking/external policy:** Forced 1-token
   `A3` report-only verdicts stayed `0/20` across all loop depths (`1`–`3`).

## Reproduction

```sh
cd src/platos-weight-space
HF_HUB_OFFLINE=1 /Users/ryoshu/.pyenv/versions/3.11.14/bin/python -B scripts/run_inkling2_looped_moe.py
```

- [Runner](scripts/run_inkling2_looped_moe.py)
- [Raw results](results/inkling2_looped_moe.json)
