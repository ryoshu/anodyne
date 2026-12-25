# Stripping LLMs to a Cognitive Core: Dense vs. MoE vs. Looped Dense vs. Looped MoE

*Can you delete the encyclopedia out of a language model and keep the reasoning engine? We tested that question under one unified, random-controlled protocol across all four modern transformer families—Dense, MoE, Looped Dense, and Looped MoE—on a single 48 GB Apple Silicon laptop.*

---

Andrej Karpathy has popularized a compelling framing of modern LLMs: they are a relatively compact **Cognitive Core**—syntax, structured extraction, algorithmic manipulation, reasoning—wrapped in a massive, blurry **encyclopedia** of memorized trivia. If you are running local agents that already have tools, databases, and search, paying memory bandwidth on every generated token to haul around trivia about 19th-century geography feels deeply wasteful.

Over the last few months, we ran six experimental campaigns in [Anodyne](../README.md) to test whether that separation is real—not just as a metaphor, but as a physical weight-space surgery you can run in seconds with zero retraining. We tested four distinct architecture families under the same disjoint evaluation suite:

- **Dense:** `Qwen2.5-7B-Instruct`, `Llama-3.2-3B`, `gemma-2-2b`
- **MoE:** `Qwen3-30B-A3B` (4-bit MLX, `128` routed experts/layer, `top-8`)
- **Looped Dense:** `ByteDance/Ouro-2.6B` (`48` shared layers × up to `4` recurrent loops = `192` effective layers)
- **Looped MoE:** `thinkingmachines/Inkling-2-Mini` (4-bit MLX, `24` physical layers with middle layers `6–17` looped `3×` = `48` effective layers, `128` experts/layer)

Along the way, several intuitions broke cleanly. Some things we expected to work failed completely; some things we expected to be brittle survived 75% deletion without a single gradient step.

---

## The Evaluation Protocol (Zero Leakage, Hard Controls)

Before pruning anything, we needed a testbed that couldn't be gamed by memorizing prompt templates or gaming multiple-choice logits:

1. **Calibration (zero trivia, zero eval overlap):**
   - `a3_only`: Just **52 narrow Boolean-logic extraction prompts** (`A3`), where the model reads a short verification report and extracts a 3-field JSON object (`exhaustive`, `valid_input_seen`, `counterexample_seen`).
   - `multiskill_50_50`: A 50/50 normalized mix of those 52 `A3` prompts + 100 `ARC-Easy` **train** questions.
2. **Held-out Evaluation:**
   - **Parametric Trivia (`CounterFact`):** 60–80 disjoint facts the unpruned model already recalls (`~98–100%` baseline). We want this to **drop**.
   - **Out-of-Domain Structured Extraction (`GA4`):** 64 software-verification reports (CI logs and PR narratives—a completely different domain from Boolean logic), evaluated via full greedy JSON generation fed into a deterministic verdict policy. We want this to **stay at 100%**.
   - **General Reasoning (`ARC-Easy` test):** 100 held-out test questions. We want this to **stay high**.
   - **Hard Epistemic Reasoning (`A3` report-only verdicts):** Can the model resist the partial-confirmation fallacy (refusing to say a universal claim is "preserved" when only *one* case was checked) across all 4 cyclic `A–D` option permutations?
3. **Random-pruning control:** Every sparsity level is compared against matched random channel or expert deletion.

---

## Finding 1: The Core Is a Distributed Subnetwork, Not a 4D Linear Direction

Before pruning a single weight, we asked the cleaner mechanistic-interpretability question: is structured scope extraction (`exhaustive` vs. `partial`) just a compact low-rank linear subspace you can ablate or graft across domains?

On `Qwen2.5-7B-Instruct`, behavioral extraction was rock-solid—**`464/464` (`100.0%`)** across default JSON, permuted keys, polarity-inverted keys (`"partial"` instead of `"exhaustive"`), and adversarial distractors. When we swept the residual stream with standard unembedding orthogonalization ($W_U[\text{"true"}] - W_U[\text{"false"}]$ projected out), late layers `L22–L27` lit up with a massive **`+0.906`** cross-domain alignment (`A3 ↔ GA4`).

That looked like a textbook "universal reasoning direction"—until our **polarity-flip control** caught it. When we inverted the JSON key so that *exhaustive* required emitting `"false"` instead of `"true"`, the late-layer alignment stayed strongly positive (`+0.482 → +0.701`) with the *output token*, not the semantic concept. Even after projecting out the 1D unembedding vector, late layers carry a multi-dimensional `"true"`/`"false"` output subspace.

Decomposing the 2×2 factorial (`{default, inverted} × {exhaustive, partial}`) did isolate a genuine semantic readout at **`L20–L22`** (`cos_sem = +0.594` to `+0.610`). Yet when we ablated or grafted that rank-4 semantic subspace onto held-out `GA4`, it had **`0.0%` causal effect**—while grafting the late `L23–L25` output subspace flipped `100%` of default prompts and `0%` of polarity-inverted prompts.

**Takeaway:** Even a 100%-reliable intrinsic skill is not a tiny 4D plug-in circuit. It is a **distributed subnetwork**. That immediately pointed us toward structured pruning instead of low-rank activation steering.

---

## Finding 2: Across Dense Model Scales, the Extraction Core Barely Grows

We applied Wanda/Minitron-style output-contribution scoring—$s_c^{(\ell)}(D) = \mathbb{E}_{x \in D}[\,|z_c^{(\ell)}(x)| \cdot \|W_{\text{down}, :, c}^{(\ell)}\|_2\,]$—to prune dense MLP channels across three model families (`Qwen2.5-7B`, `Llama-3.2-3B`, `gemma-2-2b`), calibrated on just 52 `A3` prompts.

| Model | Total MLP Width | Safe `a3_only` Prune | Retained Channels / Layer | CounterFact Trivia | Held-out OOD `GA4` | Matched Random `GA4` |
|---|---:|---:|---:|---:|---:|---:|
| `Llama-3.2-3B` (SwiGLU) | `8,192` | `35%` | **`5,325`** | `25.0%` (`-75%`) | **`96.9%`** | `0.0%` |
| `gemma-2-2b` (GeGLU) | `9,216` | `35%` | **`5,990`** | `20.0%` (`-80%`) | **`89.1%`** (`96.6%` base) | `0.0%` |
| `Qwen2.5-7B` (SwiGLU) | `18,944` | `65%` | **`6,630`** | `10.0%` (`-90%`) | **`100.0%`** | `0.0%` |

Look at the "Retained Channels / Layer" column. As total MLP width more than doubled (`8.2k → 9.2k → 18.9k`), the retained OOD-extraction core barely grew (`5.3k → 6.0k → 6.6k`). Scaling dense MLPs adds disproportionately more factual lookup capacity around a roughly fixed-width extraction core.

We also verified that this isn't just a mask trick. Mixing `50%` `A3` + `50%` `ARC-Easy` train (`multiskill_50_50`) at `50%` MLP pruning and **physically slicing** `gate_proj`, `up_proj`, and `down_proj` produced a standalone **`4.76B`** `Qwen2.5` checkpoint (`-37.5%` params, zero custom hooks, `1.27×` faster at `174.2 tok/s`) that shed **`91%` of CounterFact trivia (`8.8%`)** while holding **`98.4%` `GA4`** and **`81.8%` `ARC-Easy` test**.

*(Note: A ratio-based "contrastive" pruning score `log(s_a3 / s_cf)` collapsed completely at 20% sparsity. Shared syntax/backbone channels fire on both `A3` and trivia, giving a ratio near `1` that ranks below noisy channels. Simply keeping top `s_a3` channels naturally preserves the shared syntax + extraction backbone while dropping trivia-only channels.)*

---

## Finding 3: Loop Depth Alone Separates Reasoning from Trivia (Flipping the Looped-LM Narrative)

Both ByteDance (`Ouro`) and Thinking Machines (`Inkling-2`) frame recurrent looping cleanly: **parameters store facts, loops perform reasoning and manipulation.**

When we swept recurrent depth (`1 → 4` loops = `48 → 192` effective layers) on unpruned **`Ouro-2.6B`**, we found something that flips that narrative on its head:

| `Ouro-2.6B` Loops (`eff. layers`) | CounterFact Trivia (`80`) | Held-out OOD `GA4` (`64`) | `ARC-Easy` Test (`100`) | `A3` Verdicts (`orig` / `scoped`) |
|---|---:|---:|---:|---:|
| `1` (`48`) | `12.5%` | `60.9%` | `85.9%` | `0/20` · `0/20` |
| **`2` (`96`)** | **`33.8%`** | **`100.0%`** | **`96.0%`** | `0/20` · `0/20` |
| `3` (`144`) | `82.5%` | `100.0%` | `99.0%` | `0/20` · `0/20` |
| `4` (`192`) | `98.8%` | `100.0%` | `98.0%` | `0/20` · `0/20` |

With **zero pruning**, stopping `Ouro-2.6B` at **2 loops** already saturates `GA4` (`100.0%`) and `ARC-Easy` (`96.0%`) while leaving **66% of CounterFact trivia unretrieved (`33.8%`)**. Loops 3 and 4 are overwhelmingly spent unpacking parametric trivia (`33.8% → 82.5% → 98.8%`).

Pair that with **`Inkling-2-Mini`** (Looped MoE), which already pulls **`76.7%` of CounterFact on pass 1** while `ARC-Easy` jumps from `67.7% → 96.0%` on pass 2. The mechanistic contrast is crystal clear:
- In a tiny **looped dense** model (`2.6B`), facts are densely superposed in shared weights and require extra recurrent passes (`3–4`) to decompress.
- In a **looped MoE**, wide routed experts give pass-1 factual lookup, freeing loop 2 to drive reasoning.

Even more surprisingly, we hypothesized that shared weights in a looped model would be *more* brittle to MLP pruning. The opposite happened: at 4 loops, `Ouro-2.6B` tolerated **more** pruning than same-sized dense models—holding **`100.0%` `GA4` at `50%` `a3_only` (`~1.84B` params, `CF 15.0%`)** and **`100.0%` `GA4` + `88.9%` `ARC-Easy` at `35%` `multiskill` (`~2.09B` params)**, making it the smallest 100%-`GA4` core in the entire study.

---

## Finding 4: MoE Expert Stripping & The 1-Token MCQ vs. Generative Pruning Trap

Because an MoE router already partitions syntax, formatting, and entity trivia at the expert level, ranking routed experts by cumulative top-8 router probability mass gives even cleaner separation—and lets us slice quantized 4-bit MLX checkpoints directly on disk along expert axis `0` in **6.5–8.7 seconds with zero re-quantization**.

On **`Qwen3-30B-A3B-4bit`** (`128` experts/layer):
- At **`50%` experts deleted (`64/128` kept, `8.4 GB` standalone MLX checkpoint)**, `multiskill_50_50` erased **`96.7%` of CounterFact trivia (`3.3%` left)** while holding **`100.0%` `GA4`** and **`93.9–96.0%` `ARC-Easy`** (`67–92 tok/s` on M5 Pro, vs. `0.0%` `GA4` / `44.4%` `ARC` for random pruning).
- At **`75%` experts deleted (`32/128` kept)**, `a3_only` wiped **`100.0%` of CounterFact (`0.0%`)** while keeping `98.4%` `GA4`.
- Global-threshold layer-adaptive allocation (`min_k=16`) consistently beat uniform pruning on `ARC-Easy` at high sparsities (`+4.0%` at `K=48`, `+7.0%` at `K=32`), automatically preserving more experts in early and late layers than middle layers.

Then we tested **`Inkling-2-Mini-OptiQ-4bit`**—a model Thinking Machines *already* pruned from `384 → 128` experts during training and healed on **1 trillion tokens**. We zero-shot pruned it **another `75%` (`128 → 32` experts, `~7.8B` total)** with **zero retraining**. On `ARC-Easy`, it still held **`94.9%`** (beating non-looped `Qwen3-30B-A3B` at `75%` by `+18` points, `76.8%`, and random pruning at `28.3%`) while erasing `83.3%` of CounterFact.

**Here is the trap we almost fell into—and why 1-token MCQ benchmarks are dangerous for pruning research:**

When we evaluated that same `75%`-pruned `Inkling-2-Mini` on **multi-token generative `<|content_thinking|> + JSON` (`GA4`)**, it collapsed to **`6.2%–25.0%`** (all parse failures—failing to emit valid closed JSON). Non-looped `Qwen3-30B-A3B` hit the exact same generative cliff between `K=48` (`100.0%` `GA4`) and `K=32` (`0.0%` `GA4`).

At **`50%` pruning (`64/128` experts)**, we uncovered something even more revealing about functional expert modularity:
- Calibrating `Inkling-2-Mini` on raw `A3` prompts *without* JSON-schema wrapping left `GA4` at **`6.2%` (`1/16`)**, even while `ARC-Easy` stayed `96.0%` and unmodified `A3` reasoning verdicts held **`47/48`**.
- Adding just **26 schema-wrapped prompts** to router calibration jumped `GA4` from **`6.2% → 100.0%` (`16/16`)**—actually *beating* the unpruned `93.8%` base—while keeping `47/48` on unmodified `A3` verdicts and `96.0%` on `ARC-Easy`.

Reasoning, structured JSON formatting, and encyclopedic trivia occupy **partially separable expert subsets**. If your calibration set omits schema tokens, you can surgically delete JSON formatting while leaving deep reasoning intact.

---

## Finding 5: Zero-Shot Boolean Algebra of MoE Experts & The Readout Law (`NW-5`)

That schema modularity raised a deeper question: **can you compose a custom MoE Cognitive Core zero-shot using Boolean set operations over skill-calibrated expert masks?**

On `Qwen3-30B-A3B-4bit`, we calibrated router activation masks across six disjoint domains (`Logic A3`, `JSON Schema`, `Science ARC`, `Code`, `Math`, and `CounterFact Trivia`). Pairwise Jaccard overlap at `K = 32` cleanly isolated trivia (`0.156–0.194` overlap with reasoning domains vs. `0.547` for `Logic ↔ Schema` and `0.404` for `Code ↔ Math`), yielding a compact 5-way reasoning intersection nucleus (`M_nuc`, `avg_K = 13.1` at `K = 32` / `23.3` at `K = 64`).

| Zero-Shot Mask Composition (`Qwen3-30B-A3B-4bit`) | Avg. Experts Kept (`/128`) | CounterFact Trivia | Held-out OOD `GA4` | Held-out `Code` |
|---|---:|---:|---:|---:|
| `unpruned_base` | `128.0` | `100.0%` | `100.0%` | `100.0%` |
| `M_nuc` alone | `13.1` | `0.0%` | `0.0%` | `0.0%` |
| `M_nuc ∪ Schema` | `34.2` | `3.3%` | **`100.0%`** | `12.5%` |
| `M_nuc ∪ Code ∪ Schema` | `50.2` | `3.3%` | **`100.0%`** | **`87.5%`** |
| **`(M_nuc ∪ Code ∪ Schema) \ Trivia`** | **`42.8` (`66.6%` pruned)** | **`0.0%`** | **`100.0%`** | **`87.5%`** |

Without a single gradient step, adding `Schema` to the nucleus flipped `GA4` from `0% → 100%`; adding `Code` flipped `Code` from `12.5% → 87.5%`; and subtracting top trivia experts erased CounterFact to **`0.0%`** at **`66.6%` total sparsity** while preserving **`100.0%` `GA4`** and **`87.5%` `Code`**.

We also tested **layer-asymmetric `50%` carving** (`early_heavy [96, 56, 40]` vs. `uniform [64, 64, 64]` vs. `late_heavy [40, 56, 96]` at the exact same `~8.4 GB` budget). The split was razor-sharp: **`early_heavy` matched unpruned `ARC-Easy` (`97.0%`) and `GA4` (`100%`)**, whereas **`late_heavy` achieved the highest continual-memory Wake recall (`82.5%` vs. `77.5%`, even beating unpruned `80.0%`)**—proving that early experts govern general reasoning while late experts govern downstream memory readout.

---

## The Cross-Architecture Pareto Frontier

| Architecture | Top Winner | Core Params (Active) | Standalone 4-Bit Disk | Trivia Stripped (`CF`) | Held-out OOD `GA4` | Held-out `ARC-Easy` | Unmodified `A3` Verdicts |
|---|---|---|---:|---:|---:|---:|---|
| **MoE** (`Qwen3-30B-A3B`) | `50%` `multiskill` (sliced MLX) | `16.03B` (`3.3B`) | **`8.4 GB`** | **`-96.7%`** (`3.3%`) | **`100.0%`** | **`93.9–96.0%`** | `0/16` (needs scoped opts) |
| **Looped MoE** (`Inkling-2-Mini`) | `50%` `multiskill + schema` (sliced MLX) | `~14.0B` (`3.4B`) | **`9.16 GB`** | **`-75.0%`** (`25.0%`) | **`100.0%`** | **`96.0%`** | **`47/48`** (`3/4` pairs) |
| **Dense** (`Qwen2.5-7B`) | `50%` `multiskill` (sliced `bf16`) | **`4.76B`** (`4.76B`) | `~2.7 GB` (`9.5 GB` `bf16`) | **`-91.1%`** (`8.8%`) | **`98.4%`** | **`81.8%`** | `0/20` |
| **Looped Dense** (`Ouro-2.6B`) | `35%` `multiskill` (`4L`) | **`~2.09B`** (`2.09B`) | `~1.2 GB` (`4.2 GB` `bf16`) | `-54.5%` (`45.0%`) | **`100.0%`** | **`88.9%`** | `0/20` |

Two models define the practical local frontier:
- **`Qwen3-30B-A3B` (`8.4 GB` standalone MLX)** is the speed and trivia-stripping champion (`-96.7%` CounterFact, `100%` `GA4`, `93.9%` `ARC-Easy`, `67–92 tok/s`), ideal when paired with an external deterministic policy kernel.
- **`Inkling-2-Mini` (`9.16 GB` standalone MLX)** is the only fact-stripped Cognitive Core in our entire study that also breaks the unmodified `A3` partial-confirmation wall (`47/48` order-invariant verdicts alongside `100%` `GA4` and `96%` `ARC-Easy`).

---

## Reproducing the Experiments

All scripts, raw JSON results, and standalone MLX slicers live in [`src/platos-weight-space/`](../src/platos-weight-space/):
- Dense pruning & physical export: [`fact_stripping_pruning.md`](../src/platos-weight-space/fact_stripping_pruning.md)
- MoE expert stripping & 8.4 GB MLX export: [`moe_expert_stripping.md`](../src/platos-weight-space/moe_expert_stripping.md) · [`core_wake_sleep_and_exports.md`](../src/platos-weight-space/core_wake_sleep_and_exports.md)
- Looped Dense (`Ouro-2.6B`): [`looped_ouro_core.md`](../src/platos-weight-space/looped_ouro_core.md)
- Looped MoE (`Inkling-2-Mini` & 9.16 GB export): [`inkling2_looped_moe.md`](../src/platos-weight-space/inkling2_looped_moe.md)
- Linear subspace negative result: [`extraction_core_results.md`](../src/platos-weight-space/extraction_core_results.md)

*(If you want to see how we write new continual memories back onto these frozen 4-bit cores without mutating base weights, see [Post 2: Doctor Sleep in MLX](02-doctor-sleep-in-mlx.md). For why almost every model fails the `A3` epistemic boundary—and how to externalize it—see [Post 3: Externalized Epistemic Boundaries](03-externalized-epistemic-boundaries.md).)*
