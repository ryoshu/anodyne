# Cognitive Core Campaign · Synthesis (Criteria 1–5)

Consolidates four progressive weight-space experiments testing whether the **A3 epistemic boundary** (`single_confirming` → `undetermined` vs. decisive `preserved` / `refuted` / `inconsistent`) can be localized and edited inside frozen weights, scored strictly against [`src/cognitive-core-criteria.md`](../cognitive-core-criteria.md).

## Progression

1. **[`core_prior_probe.md`](core_prior_probe.md)** — Mean-difference vector `single_confirming − exhaustive_preserved` across `[6, 10, 14, 18, 22]`.
   - High within-model label-order invariance (`Qwen` `0.848–0.992`), near-zero cross-family Procrustes alignment (`−0.001` to `+0.037`), low regressions (`1/26`), clean `bf16` undo (`0.125`).
   - **Failed Criterion 4:** acted as a blunt global abstention dial (`Llama`: `single 1.00`, `exh_pres 0.00`).
2. **[`selective_core_probe.md`](selective_core_probe.md)** — Orthogonalized out `W_U[undetermined] − W_U[preserved]` and the decisive-regime span.
   - Raw vector was nearly orthogonal to `lm_head` (`cos = −0.007 to +0.041`). Stripping decisive regimes collapsed steering & rank-1 edits to near-zero selectivity.
   - **Result:** a single 1D linear residual direction cannot separate partial from decisive evidence.
3. **[`activation_patching.md`](activation_patching.md)** — Full-depth sweep (246 sites across `Qwen`, `Llama`, `Gemma`).
   - Revealed **why** multi-layer probes missed selectivity: late layers act as massive blunt dials, while **mid-layers carry sharper selective signal** (`Qwen L18: +0.273`, `Llama L13: +0.156`, `Gemma L20: +0.036`).
4. **[`contrastive_edit_probe.md`](contrastive_edit_probe.md)** — Rank-2 `mlp.down_proj` LoRA at Stage-1-localized layers with **leave-one-family-out CV**.
   - `unanchored` edits recreated the blunt global dial (`1.00 / 0.00 / 0.00 / 0.00`) on all 3 families.
   - `contrastive` 4-regime edits hit **`98%` (`Qwen`), `98%` (`Llama`), `92%` (`Gemma`)** on held-out families with **`0.25–1.00` regressions** and clean `bf16` undo (`0.125–0.156`).
   - **Cross-stage link:** Stage 1 mid-layer selectivity predicted Stage 2 generalization to *unseen reversed label order*: `Qwen (+0.273 → 77%)` > `Llama (+0.156 → 73%)` > `Gemma (+0.036 → 48%)`.
5. **Strict Lean-enumerated 4-shuffle follow-ups ([`lean_lofo.md`](lean_lofo.md), [`lean_order_augmentation.md`](lean_order_augmentation.md), [`lean_paired_training.md`](lean_paired_training.md), [`lean_pair_objective.md`](lean_pair_objective.md))** — Held-out report formats, nearby-layer controls, and 4 balanced unseen label orders on Lean-verified matched coverage pairs.
   - **Layer-selection control (`lean_lofo`):** Selected layers beat nearby controls on Gemma (`75/192` vs. `65/192`), trailed on Llama (`73/192` vs. `78/192`), and tied on Qwen (`88/192` each). Requiring all 4 unseen shuffles yielded only `9/32` (Qwen), `6/32` (Gemma), and `0/32` (Llama).
   - **Matched coverage pairs (`lean_order_augmentation`, `lean_paired_training`, `lean_pair_objective`):** Across 30 rendered Lean-verified pairs (same witness and counts, differing only in partial vs. exhaustive coverage), **every training arm scored `0/30`** under all 4 unseen shuffles—whether trained with default order, mixed label orders, matched pairs, or an explicit weaker-verdict margin penalty (individual-shuffle pairs reached at most `8/120`–`13/120`, trading partial accuracy against exhaustive accuracy).
   - All weight restorations matched original tensors and held-out label logits **exactly**.

## Final scorecard against Criteria 1–5

| # | Criterion | Status | Evidence |
|---|---|---|---|
| **1** | Representation invariance | **Within-model Pass / Cross-family Fail** | Within-model label-order cosine `0.85–0.99`; Procrustes `Qwen → Llama` near `0`. |
| **2** | Causal necessity vs. control | **Mixed** | Steering/ablation beat random orthogonal controls on fixed wording, but localized layers did not reliably beat nearby-layer LoRA controls on unseen wording (`lean_lofo`: Qwen tied `88/192`, Llama trailed `73/192` vs. `78/192`). |
| **3** | Retention (unrelated facts) | **Pass** | `0.25/21` (`Qwen`), `1.00/33` (`Llama`), `0.75/27` (`Gemma`) mean regressions on held-out CounterFact facts. |
| **4** | Prior–reasoning separation | **Fail (1D) / Fails strict 4-shuffle gate (`0/30`)** | 1D vectors collapse to global dials. Localized rank-2 contrastive LoRA separates all 4 regimes on **fixed-wording held-out families** (`92–98%`), but under unseen wording and 4 unseen balanced label orders, **every LoRA variant scored `0/30`** on matched Lean coverage pairs. |
| **5** | Persistence & reversibility | **Pass (exact)** | Clean weight-baked edits and reversible restore (`maxΔ = 0.125–0.156` in `bf16` unmerge; exact tensor and logit restoration via saved copies in `lean_*`). |

## What this means for the *Cognitive Core* question

1. **Simple 1D steering doesn't isolate epistemic structure**—it only moves a blunt output prior.
2. **Depth matters on fixed wording, but doesn't survive strict format/order invariance:** Mid-layer rank-2 contrastive LoRA can re-wire the 4-regime boundary out-of-family (`92–98%`) with <1 regression, yet fails (`0/30`) when evaluated on Lean-verified matched coverage pairs across unseen report formats and 4 unseen balanced label orders, and does not consistently outperform nearby control layers.
3. **Externalized boundary:** Together with the unedited behavioral dissection in [`src/kant-transcendental/`](../kant-transcendental/research-summary.md) (`08`–`12`), the A3 epistemic boundary behaves as an **externalized boundary** rather than a compact, order-invariant intrinsic core—matching the Agrippa / GA3 results.

## Limitations & open follow-ups

- All 4 Boolean families share a compact symbolic structure; out-of-domain transfer to software-verification reports is tested in [`GA4`](../grounded-agent-architecture/experiments/04-code-coverage-transfer.md) (`64/64` via structured JSON → deterministic policy).
- Regression checks used `21–33` baseline-recalled CounterFact facts per model; larger `ARC-Easy` / `ZsRE` sweeps are worth running before claiming broad retention.
- **Campaign 2 (positive-side intrinsic core test — completed):** [`extraction_core_results.md`](extraction_core_results.md) ran Criteria 1–4 on **structured scope extraction** (`A3` ↔ `GA4`) in `Qwen2.5-7B-Instruct`. Behaviorally, extraction was **100.0% (`464/464`)** across default, permuted keys, polarity inversion (`partial`), and adversarial distractors, with a real cross-domain semantic readout at `L20–L22` (`cos_sem = +0.610`). However, ablating or grafting that `r=4` semantic subspace produced **`0.0%`** effect on held-out `GA4`, while the only causally decisive compact subspace (`L23–L25`, `50%` ablation drop, `100%` default graft) proved to be a surface `"true"`/`"false"` dial (`0%` polarity-consistent flip). **Takeaway:** even a 100%-reliable intrinsic competence behaves as a *distributed* computation rather than a compact, isolable low-rank circuit.
- **Campaign 3 (fact-stripping structured MLP pruning, 3-family replication & physical export — positive Criterion 3 result):** [`fact_stripping_pruning.md`](fact_stripping_pruning.md) pruned MLP channels calibrated on `A3` (and `A3 + ARC-Easy train`) across **all three model families**:
  - `Qwen2.5-7B-Instruct` (`7.62B`): `65%` `A3`-only pruning wiped CounterFact `98.8% → 10.0%` while holding `GA4` at `100.0%` (vs. `0.0%` random). Physically slicing `50%` `multiskill_50_50` exported a standalone **`4.76B` (`-37.5%` params, `1.27×` faster at `174.2 tok/s`, zero hooks)** checkpoint with **`8.8%` CounterFact (`-91%` trivia)**, **`98.4%` `GA4`**, and **`81.8%` `ARC-Easy` test** (`83.5%` of baseline).
  - `Llama-3.2-3B` (`3.21B`, SwiGLU) & `gemma-2-2b` (`2.61B`, GeGLU): At `35%` MLP pruning, `random` collapsed `GA4` to `0.0%` on both, whereas `a3_only` stripped `75–80%` of CounterFact trivia (`25.0%` / `20.0%`) while retaining **`96.9%`** (`Llama`) and **`89.1%`** (`Gemma`, `96.6%` of baseline) with `100%` valid JSON; `20%` `multiskill_50_50` hit `100.0%` `GA4` / `72.7%` `ARC` (`87.8%` base) on Llama and `95.3%` `GA4` / `58.6%` `ARC` on Gemma. The removable trivia fraction scales cleanly with model width (`35%` at 2.6–3.2B vs. `65%` at 7.6B).
- **Campaign 4 (MoE expert-level fact stripping on `Qwen3-30B-A3B` — strongest Criterion 3 separation):** [`moe_expert_stripping.md`](moe_expert_stripping.md) pruned `25%–87.5%` of the `128` routed experts/layer using router activation mass on `A3` (+ `ARC-Easy` train). At **`50%` experts pruned (`64/128` kept, `16.03B` total / `3.3B` active)**, `multiskill_50_50` wiped out **`91.7%` of CounterFact trivia (`100% → 8.3%`)** while retaining **`100.0%` (`64/64`) held-out OOD `GA4`** and **`96.0%` held-out `ARC-Easy` test** (`98.0%` of baseline, vs. `0.0%` `GA4` / `44.4%` `ARC` for random pruning). At **`75%` experts pruned (`32/128` kept, `8.78B` total / `3.3B` active)**, `a3_only` erased **`100.0%` of CounterFact trivia (`0.0%`)** while still holding **`98.4%` (`63/64`)** on held-out `GA4`.
- **Campaign 5 (Looped Language Model — `ByteDance/Ouro-2.6B`):** [`looped_ouro_core.md`](looped_ouro_core.md) tested both loop depth (`1 → 4` recurrent loops = `48 → 192` effective layers) and shared-weight MLP pruning (`20% / 35% / 50%`):
  - **Loop depth separates reasoning/extraction from trivia with zero pruning:** Stopping at `2` loops already hit **`100.0%` `GA4` + `96.0%` `ARC-Easy`** while leaving `66%` of CounterFact trivia unretrieved (`33.8%`); loops `3–4` mainly unlocked parametric CounterFact recall (`33.8% → 82.5% → 98.8%`).
  - **Verdict boundary stays externalized:** `A3` report-only verdicts scored **`0/20`** at every loop depth (`1`–`4`, both `orig` and `scoped`).
  - **Smallest 100%-`GA4` core (`~1.84B`):** At `4` loops, `Ouro-2.6B` tolerated *more* pruning than same-sized dense models—holding **`100.0%` `GA4` at `50%` `a3_only` (`~1.84B` params, `CF = 15.0%`)** and **`100.0%` `GA4` + `88.9%` `ARC-Easy` at `35%` `multiskill` (`~2.09B` params, `CF = 45.0%`)**.
- **Campaign 6 (Looped MoE — `thinkingmachines/Inkling-2-Mini`, `26.4B` / `3.4B` active, `24` phys layers with `6–17` looped 3×, `128` experts):** [`inkling2_looped_moe.md`](inkling2_looped_moe.md) confirmed that combining looping with MoE yields the **highest high-sparsity reasoning retention** of all tested architectures: at **`75%` experts pruned (`32/128` kept, `~7.8B` total / `~4.5 GB` 4-bit)**, `multiskill_50_50` wiped out **`83.3%` of CounterFact trivia (`16.7%`)** while holding **`94.9%` `ARC-Easy` test** (**`97.8%` of baseline `97.0%`**, vs. **`28.3%`** random and `76.8%` on non-looped `Qwen3-30B-A3B` at `75%`). Loop 2 drove the main `ARC-Easy` jump (`67.7% → 96.0%`), while forced 1-token `A3` verdicts stayed `0/20` across all loop depths. *(Note: skipping `Inkling-2-Mini`'s always-on `<think>` block confounded teacher-forced `GA4` JSON at `75%` baseline.)*

## Cross-campaign leaderboard & Pareto frontier (top winner per campaign)

| Rank | Campaign & Architecture | Top Winner | Core Params (Active) | Final Weight Size (`bf16` / `4-bit`) | Trivia Stripped (`CF`) | Held-out OOD `GA4` | Held-out `ARC-Easy` | Measured `tok/s` (M5 Pro, `B=1`) |
|---:|---|---|---|---:|---:|---:|---:|---:|
| **1** | **C4 · MoE** (`Qwen3-30B-A3B`) | `multiskill_50_50` (`50%`, `64/128` exp) | `16.03B` (`3.3B`) | `~32.1 GB` / **`~9.0 GB`** | **`-91.7%`** (`8.3%`) | **`100.0%`** | **`96.0%`** (`98%` base) | **`92.2`** (4-bit MLX) |
| **2** | **C6 · Looped MoE** (`Inkling-2-Mini`) | `3L multiskill_50_50` (`75%`, `32/128` exp) | `~7.8B` (`3.4B`) | `~15.6 GB` / **`~4.5 GB`** | **`-83.3%`** (`16.7%`) | *n/a*\* | **`94.9%`** (`98%` base) | `33.0` (`43.7` at `2L`, 4-bit MLX)\*\* |
| **3** | **C3 · Dense** (`Qwen2.5-7B-Instruct`) | `multiskill_50_50` (`50%`, **sliced standalone**) | **`4.76B`** (`4.76B`) | **`9.5 GB`** / **`~2.7 GB`** | **`-91.1%`** (`8.8%`) | **`98.4%`** | **`81.8%`** (`84%` base) | **`29.2`** (`bf16` MPS, `1.61×` vs. `18.1` base) |
| **4** | **C5 · Looped Dense** (`Ouro-2.6B`) | `35% multiskill_50_50` (`4L`) | **`~2.09B`** (`2.09B`) | **`~4.2 GB`** / **`~1.2 GB`** | **`-54.5%`** (`45.0%`) | **`100.0%`** | **`88.9%`** (`91%` base) | `6.7` (`13.0` at `2L`, `bf16` MPS, no KV cache) |
| **5** | **C2 · Linear Subspace** (`Qwen2.5-7B-Instruct`) | `r=4` `sem_core` (`L20–L22`) | 4D residual subspace | `~86 KB` (on 15.2 GB base) | — | `0%` graft / `0%` ablate | — | — |
| **6** | **C1 · Verdict Boundary** (`Qwen`/`Llama`/`Gemma`) | Rank-2 `mlp.down_proj` LoRA (`lean_*`) | Rank-2 MLP adapter | `~180 KB` (on 15.2 GB base) | — | **`0/30`** pairs (4-shuffle) | — | — |

*\*`Inkling-2-Mini` is an always-thinking model, so skipping its `<think>` block confounded teacher-forced `GA4` JSON (`75%` base); its unconfounded comparison is CounterFact vs. `ARC-Easy`.*  
*\*\*Measured without `DSpark` speculative decoding (`~2.5–3×` decode speedup puts `Inkling-2-Mini` into the `~80–100 tok/s` range on par with `Qwen3-30B-A3B` at half the 4-bit footprint).*

**Pareto frontier:** Three points are undominated—**`Qwen3-30B-A3B` (`50%`, `~9.0 GB`, `92.2 tok/s`)** for peak non-thinking speed and separation (`100%` `GA4`, `96%` `ARC`, `-91.7%` trivia); **`Inkling-2-Mini` (`75%`, `~4.5 GB`)** for peak reasoning-per-GB (`94.9%` `ARC`, `-83.3%` trivia); and **`Qwen2.5-7B` sliced (`4.76B`, `~2.7 GB` 4-bit / `9.5 GB` bf16)** or **`Ouro-2.6B` (`~1.2 GB` 4-bit)** for minimum dense footprint.
