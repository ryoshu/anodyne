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
- **Campaign 3 (fact-stripping structured MLP pruning & physical export — positive Criterion 3 result):** [`fact_stripping_pruning.md`](fact_stripping_pruning.md) pruned `20%–65%` of all MLP channels across all 28 layers of `Qwen2.5-7B-Instruct`. At `65%` `A3`-only pruning (the exact cliff edge before `70%` drops to `60.9%`), CounterFact trivia collapsed `98.8% → 10.0%` while `GA4` held `100.0%` (vs. `0.0%` random), though `ARC-Easy` fell to `37.4%` and unseen 5-field messy CI logs fell to `12.5%`. Mixing `50% A3 + 50% ARC-Easy train` (`multiskill_50_50`) at `50%` MLP pruning and **physically slicing** `gate_proj`/`up_proj`/`down_proj` exported a standalone **`4.76B` (`-37.5%` params, `1.27×` faster at `174.2 tok/s`)** standard HuggingFace checkpoint (zero hooks) that stripped **91% of CounterFact trivia (`8.8%`)** while retaining **`98.4%` held-out OOD `GA4`** and **`81.8%` held-out `ARC-Easy` test** (`83.5%` of baseline—clearing Criterion 3 on both tasks).
