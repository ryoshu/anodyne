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

## Final scorecard against Criteria 1–5

| # | Criterion | Status | Evidence |
|---|---|---|---|
| **1** | Representation invariance | **Within-model Pass / Cross-family Fail** | Within-model label-order cosine `0.85–0.99`; Procrustes `Qwen → Llama` near `0`. |
| **2** | Causal necessity vs. control | **Pass** | Steering and ablation beat matched-norm random orthogonal controls on both `Qwen` and `Llama`. |
| **3** | Retention (unrelated facts) | **Pass** | `0.25/21` (`Qwen`), `1.00/33` (`Llama`), `0.75/27` (`Gemma`) mean regressions on held-out CounterFact facts. |
| **4** | Prior–reasoning separation | **Fail (1D) / Partial Pass (Contrastive Rank-2)** | 1D vectors collapse to global dials. Localized rank-2 contrastive LoRA separates all 4 regimes on **held-out families** (`92–98%`), and transfers partially to **unseen reversed label order** (`Qwen 77%`, `Llama 73%`, `Gemma 48%`). |
| **5** | Persistence & reversibility | **Pass (`bf16`)** | Clean weight-baked edits and reversible `unmerge` (`maxΔ = 0.125–0.156` in `bf16`). |

## What this means for the *Cognitive Core* question

1. **Simple 1D steering doesn't isolate epistemic structure**—it only moves a blunt output prior.
2. **Depth matters:** selectivity lives in **mid-layers**, masked by huge **late-layer** global shifts.
3. **Low-rank (`r=2`) contrastive weight edits at those localized layers *can* re-wire the 4-regime boundary out-of-family with <1 regression**—yet imperfect transfer to unseen reversed label order shows the edit still entangles some formatting/slot bias. Full invariant reasoning remains partly fragile without external anchoring (matching the Agrippa / GA3 results).

## Limitations & open follow-ups

- All 4 Boolean families share a compact symbolic structure; testing on **unseen prompt syntax / natural-language word problems** is the next anti-overfitting gate.
- `unseen REV` transfer wasn't trained on mixed label orders; adding label-order augmentation to Stage 2 would test whether `REV` jumps to `~95%+` while staying `r=2`.
- Regression checks used `21–33` baseline-recalled CounterFact facts per model; larger `ARC-Easy` / `ZsRE` sweeps are worth running before claiming broad retention.
