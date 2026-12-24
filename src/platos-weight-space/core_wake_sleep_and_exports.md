# Cognitive Core Extensions · Adaptive Export, Inkling-2-Mini 50% Control & Wake–Sleep Bridge

Consolidates three follow-up campaigns extending Campaigns 3–6 and bridging them with [Doctor Sleep](../doctor-sleep/RESULTS.md).

---

## 1. Campaign 4b · Layer-Adaptive Expert Pruning & Physical Standalone MLX Export (`Qwen3-30B-A3B-4bit`)

- **Script:** [run_qwen3_adaptive_export.py](scripts/run_qwen3_adaptive_export.py)
- **Raw results:** [qwen3_adaptive_export.json](results/qwen3_adaptive_export.json)

Compares uniform vs. global-threshold layer-adaptive (`min_k=16`) `multiskill_50_50` expert allocation across `K ∈ {64, 48, 40, 32}` (out of `128` experts/layer), then physically slices the sharpest stock-`mlx_lm`-loadable core along expert axis `0` (zero re-quantization) to `cache/qwen3-30b-a3b-core-4bit`.

| Arm | Avg `K` (`[min..max]`) | Layer Profile (`E / M / L`) | CounterFact (`60`) | Held-out `GA4` (`64`) | `ARC-Easy` (`100`) |
|---|---:|---|---:|---:|---:|
| `uniform_k64_50pct` | `64.0` (`[64..64]`) | `64.0 / 64.0 / 64.0` | `3.3%` | **`100.0%`** | **`95.0%`** |
| `uniform_k48_62.5pct` | `48.0` (`[48..48]`) | `48.0 / 48.0 / 48.0` | **`1.7%`** | **`100.0%`** | `85.9%` |
| `adaptive_k48_62.5pct` | `48.0` (`[38..58]`) | `48.8 / 46.3 / 48.9` | `3.3%` | `93.8%` | **`89.9%`** |
| `uniform_k40_68.75pct` | `40.0` (`[40..40]`) | `40.0 / 40.0 / 40.0` | `0.0%` | `40.6%` | `81.8%` |
| `adaptive_k40_68.75pct` | `40.0` (`[29..49]`) | `40.8 / 38.6 / 40.6` | `3.3%` | `45.3%` | **`84.9%`** |
| `uniform_k32_75pct` | `32.0` (`[32..32]`) | `32.0 / 32.0 / 32.0` | `0.0%` | `0.0%` | `57.6%` |
| `adaptive_k32_75pct` | `32.0` (`[24..40]`) | `32.1 / 30.5 / 33.4` | `1.7%` | `0.0%` | **`64.6%`** |
| **Standalone MLX export (`K=64`, `8.4 GB`, zero hooks)** | `64` | `64 / 64 / 64` | **`3.3%`** (`-96.7%`) | **`100.0%`** | **`93.9%`** (`67.1 tok/s`) |

- **Layer-adaptive allocation consistently beats uniform on `ARC-Easy`** at every high sparsity (`+4.0%` at `K=48`, `+3.1%` at `K=40`, `+7.0%` at `K=32`), automatically preserving more experts in early/late layers than middle layers.
- **Razor-sharp generative `GA4` cliff between `K=48` (`100.0%`) and `K=40` (`40.6%`)**, dropping to `0.0%` at `K=32` (`75%`).
- **Physical standalone MLX export verified:** Slicing `uniform_k64_50pct` took `8.7s` (zero re-quantization), shrank disk size from `~16.0 GB → 8.4 GB` (`-47.5%`), and loaded fresh via stock `mlx_lm.load()` with zero hooks (`CF 3.3%`, `GA4 100.0%`, `ARC 93.9%`).

---

## 2. Campaign 6b · `Inkling-2-Mini` at `50%` Pruning & Schema-Calibration Double-Control

- **Script:** [run_inkling2_50pct_gen.py](scripts/run_inkling2_50pct_gen.py)
- **Raw results:** [inkling2_50pct_gen.json](results/inkling2_50pct_gen.json) · [inkling2_50pct_schema_control.json](results/inkling2_50pct_schema_control.json) · [inkling2_75pct_schema_control.json](results/inkling2_75pct_schema_control.json)

| `Inkling-2-Mini` (`multiskill_50_50`) | `GA4` w/o schema cal | `GA4` WITH `A3_SCHEMA_PROMPT` | `A3 orig_think` (`48`) | `ARC-Easy` (`100`) | CounterFact (`60`) |
|---|---:|---:|---:|---:|---:|
| `0%` base (`128/128`, `26.4B`) | — | `93.8%` (`15/16`) | **`48/48`** (`4/4` pairs) | `97.0%` | `100.0%` |
| **`50%` pruned (`64/128`, `~14.0B` / `~8.0 GB`)** | `6.2%` (`1/16`) | **`100.0%` (`16/16`)** | **`47/48`** (`3/4` pairs) | **`96.0%`** | **`28.3%`** (`-71.7%`) |
| `75%` pruned (`32/128`, `~7.8B` / `~4.5 GB`) | `25.0%` (`4/16`) | `6.2%` (`1/16`) | — | **`94.9%`** | **`16.7%`** (`-83.3%`) |

- **Double-control discovery:** Calibrating `Inkling-2-Mini` on raw `A3` records without `A3_SCHEMA_PROMPT` inadvertently pruned its JSON-formatting experts (`GA4 = 6.2%` at `50%`) even while preserving unmodified `A3 orig_think` at **`47/48`** (`0` unparsed). Including `A3_SCHEMA_PROMPT` in calibration lifted `50%` `GA4` from **`6.2% → 100.0%` (`16/16`)** in `3m36s` — turning `Inkling-2-Mini` (`50%`) into the **only fact-stripped Cognitive Core in the project that retains `100% GA4`, `96% ARC-Easy`, AND `47/48` unmodified `A3` verdicts**.
- **At `75%` (`32/128` experts), the generative collapse is genuine** (`6.2%` even with schema calibration), matching `Qwen3-30B-A3B`'s `75%` generative cliff (`0.0%` `GA4` at `K=32`).

---

## 3. Campaign 7 · Doctor Sleep (Geometric Wake–Sleep) on the Fact-Stripped Cognitive Core

- **Script:** [run_core_wake_sleep.py](scripts/run_core_wake_sleep.py)
- **Raw results:** [core_wake_sleep.json](results/core_wake_sleep.json)

Tests whether our physically sliced **`4.76B` Fact-Stripped Cognitive Core** (`cache/qwen2.5-core-multiskill-50pct`, `d_in = 9472`, `CF 8.8%`) can absorb `B = 200` brand-new counterfactual facts via Doctor Sleep's online `float64` $C^{-1}$-LoRA **Wake** + 50-step unlabeled rank-8 WikiText-2 **Sleep** (every 100 edits, layers `[8, 9, 10]`) without degrading `GA4` or `ARC-Easy`, compared head-to-head against the unpruned **`7.62B` Base** (`d_in = 18944`).

| Checkpoint | `core_4.76B` Recall | `base_7.62B` Recall | `core_4.76B` WT2 | `base_7.62B` WT2 | `core_4.76B` $R_C/R_{C,0}$ | `base_7.62B` $R_C/R_{C,0}$ | `core_4.76B` `GA4` / `ARC` | `base_7.62B` `GA4` / `ARC` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_base` | — | — | `68.55` | `9.78` | `1.00×` | `1.00×` | `98.4%` / `81.8%` | `100.0%` / `98.0%` |
| `B100_pre_sleep` | `44.0%` | `58.0%` | `70.53` | `10.05` | `1.11×` | `1.02×` | `100.0%` / `78.8%` | `100.0%` / `98.0%` |
| `B100_post_sleep` | `44.0%` | `59.0%` | **`38.34`** | `8.05` | `1.11×` | `1.02×` | **`100.0%`** / `79.8%` | `100.0%` / `98.0%` |
| `B200_pre_sleep` | **`35.5%`** | `30.5%` | `38.78` | `8.20` | `1.10×` | `1.07×` | **`100.0%`** / **`81.8%`** | `100.0%` / `97.0%` |
| **`B200_post_sleep`** | **`35.5%`** | **`30.0%`** | **`34.34`** | **`7.81`** | **`1.10×`** | **`1.07×`** | **`100.0%`** / **`81.8%`** | **`100.0%`** / **`98.0%`** |

### Key Findings
1. **End-to-end "Strip → Freeze Core → Write New Memory" loop works:** By `B = 200`, the **`4.76B` Fact-Stripped Cognitive Core beat the unpruned `7.62B` Base on new-fact recall (`35.5%` vs. `30.0%`, `+5.5 pts`)** while holding **`100.0%` `GA4`** (`+1.6 pts` above its `B0` baseline) and exact **`81.8%` `ARC-Easy`**, and staying well below Doctor Sleep's `1.22×` saturation thermostat (`R_C / R_{C,0} = 1.10×`).
2. **Sleep heals pruning perplexity by `-50%` with zero recall loss:** Just 100 steps of unlabeled rank-8 WikiText-2 Sleep on 3 layers cut `core_4.76B`'s WT2 PPL in half (`68.55 → 38.34 → 34.34`) while losing **`0.0%`** of consolidated facts (`44.0% → 44.0%`, `35.5% → 35.5%`).
3. **12.5× faster continual editing wall-clock:** Because halving `d_in` (`18944 → 9472`) shrinks each float64 covariance matrix by `4×` (`2.87 GB → 0.72 GB`), `core_4.76B` completed the entire `B = 200` Wake–Sleep run in **`12.8 min`** vs. **`160.3 min`** on `base_7.62B`.
