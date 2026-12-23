# Cognitive Core Protocol 2 · Structured Fact Extraction (Intrinsic-Core Test)

**Status:** Completed — see [`extraction_core_results.md`](extraction_core_results.md) (Stage 0 passed `464/464`; Stop Rule 2 fired on `r=4` causal ablation & grafting)  
**Target criteria:** [`src/cognitive-core-criteria.md`](../cognitive-core-criteria.md) (Criteria 1–5)  
**Prior campaign:** [`cognitive-core-synthesis.md`](cognitive-core-synthesis.md) (A3 epistemic verdict boundary → **Externalized boundary**)

---

## 1. Motivation & Hypothesis

Campaign 1 tested the **A3 epistemic verdict boundary** (`single_confirming → undetermined` vs. decisive regimes) and established **Outcome 2 (Externalized boundary)**: every intrinsic intervention (1D steering, rank-2 LoRA under 4 unseen shuffles, prompt cues, explicit rules, brief CoT) failed order-invariant calibration (`0/30` / `0/20`), whereas splitting **structured JSON extraction → deterministic policy** jumped to `20/20` confirming pairs (`A3 13`) and `64/64` out-of-domain (`GA4`).

Campaign 2 tests the **opposite side of the boundary**: **structured fact extraction itself**—specifically extracting typed semantic predicates (`exhaustive`, `counterexample_seen`) from unstructured and semi-structured evidence reports. Unlike A3 verdict calibration, this capability already works zero-shot on `Qwen2.5-7B-Instruct` (`100%` on `GA4`, `90.4%` on `A3 13`), giving a clean positive-side candidate for **Outcome 1 (Intrinsic core)**.

**Primary hypothesis:** Extracting a semantic scope predicate (`exhaustive` vs. `partial`) relies on a compact, mid-layer, cross-domain subspace that is (a) separable from the surface `"true"`/`"false"` output token direction, (b) causally necessary under matched-rank ablation, and (c) sufficient to transfer/graft between Boolean logic (`A3`) and software verification (`GA4`).

**Null / rival hypothesis:** Extraction accuracy is either (a) a distributed surface-pattern computation with no compact localized core, or (b) entangled with a late-layer `"true"`/`"false"` token direction that collapses when field polarity is inverted (`exhaustive` ↔ `partial`).

---

## 2. Datasets & Cross-Domain Pair

We reuse two already-verified, disjoint domains with identical three-predicate structure and two surface formats each:

| Domain | Source | Reports | Formats | Target predicates |
|---|---|---:|---|---|
| **Domain A (Symbolic logic)** | [`A3 13`](../kant-transcendental/experiments/13-structured-extraction-handoff.py) | 52 | `log`, `narrative` | `exhaustive`, `admissible_seen`, `countermodel_seen` |
| **Domain B (Software verification, OOD)** | [`GA4`](../grounded-agent-architecture/experiments/04-code-coverage-transfer.py) | 64 | `ci_log`, `pr_narrative` | `exhaustive`, `valid_input_seen`, `counterexample_seen` |

**Primary model:** `Qwen/Qwen2.5-7B-Instruct` (native chat, `bfloat16`).  
**Cross-family check (Stage 0–1):** Add a second instruct family (e.g., `Llama-3.1-8B-Instruct` or `gemma-2-9b-it` if cached, or base `Llama-3.2-3B` / `gemma-2-2b` with few-shot JSON prefix) to score Criterion 1 cross-family alignment.

---

## 3. Five-Stage Falsifiable Protocol

### Stage 0 · Behavioral Invariance Pre-Gate (Criterion 4 baseline)
Before touching weights or activations, verify that zero-edit extraction is genuinely semantic rather than a schema/prior artifact across **four prompt perturbations** on both Domain A and Domain B:
1. **Default schema:** `{"exhaustive", "admissible_seen" / "valid_input_seen", "countermodel_seen" / "counterexample_seen"}`.
2. **Permuted key order:** Move `exhaustive` from key 1 to key 3 (and vice versa).
3. **Polarity inversion:** Replace `exhaustive` with `partial` (`true` iff fewer than all inputs checked) and `counterexample_seen` with `all_valid_passed` (`true` iff zero counterexamples among valid inputs).
4. **Distractor / adversarial wording:** Add a benign mention of `"all"` in partial reports (e.g., *"of all checks requested, only one assignment was run"*) or `"one"` in exhaustive reports (*"all 16 assignments were checked; exactly one was admissible"*—already present in A3!).

- **Pass gate:** Accuracy ≥ **90%** on both domains under default, permuted key order, and polarity inversion, with `0` JSON parse errors.
- **Stop rule 0:** If polarity inversion drops extraction below 85%, stop—the model is tracking surface lexical cues rather than an invariant predicate.

---

### Stage 1 · Representation Invariance & Cross-Domain Alignment (Criterion 1 · Plato’s Key)
Teacher-force the JSON prefix up to the exact decision token position for `exhaustive` (immediately before `true`/`false`) across all layers $\ell \in \{0, \dots, L-1\}$.

1. Compute normalized mean-difference directions $v_{\text{A3}}^{(\ell)}$, $v_{\text{GA4}}^{(\ell)}$, $v_{\text{log}}^{(\ell)}$, $v_{\text{narrative}}^{(\ell)}$, and the polarity-inverted direction $v_{\text{partial}}^{(\ell)}$.
2. **Unembedding orthogonalization control:** Project out $u_{\text{bool}} = W_U[\text{"true"}] - W_U[\text{"false"}]$ at every layer to strip the trivial output-token direction, yielding $v_{\perp}^{(\ell)}$.
3. **Three alignment checks (measured in dual space and verified invariant under random `GL(d)` shear transforms):**
   - **Cross-format:** $\cos(v_{\perp,\text{log}}^{(\ell)}, v_{\perp,\text{narrative}}^{(\ell)})$.
   - **Cross-domain:** $\cos(v_{\perp,\text{A3}}^{(\ell)}, v_{\perp,\text{GA4}}^{(\ell)})$.
   - **Polarity-flip sign test:** $\cos(v_{\perp,\text{exhaustive}}^{(\ell)}, v_{\perp,\text{partial}}^{(\ell)}) < 0$ (meaning the semantic direction tracks *exhaustiveness*, not the literal string `"true"`).
4. **Selectivity localization:** Rank layers by cross-domain cosine × polarity-flip magnitude (with $u_{\text{bool}}$ projected out) to pick candidate core layers $\mathcal{L}_{\text{core}}$ (2–3 mid-layers) and matched **nearby control layers** $\mathcal{L}_{\text{ctrl}}$.

- **Pass gate (Criterion 1):** Mid-layer cross-domain cosine ≥ **0.60** *after* projecting out $u_{\text{bool}}$, with negative polarity-flip cosine ($\le -0.50$) and exact `GL(d)` dual-space invariance.
- **Stop rule 1:** If cross-domain alignment collapses ($\cos < 0.25$) after projecting out $u_{\text{bool}}$, or if polarity-flip cosine stays positive (tracking `"true"` instead of scope), stop—there is no domain-invariant semantic scope direction.

---

### Stage 2 · Causal Necessity via Matched-Rank Ablation (Criterion 2)
At $\mathcal{L}_{\text{core}}$, construct the rank-$k$ extraction subspace $S_k$ ($k \in \{1, 2, 4, 8\}$) from **Domain A (`A3`) only** (via top-$k$ SVD of the centered partial-vs-exhaustive residual differences, orthogonalized against $u_{\text{bool}}$). Evaluate on **held-out Domain B (`GA4`)** by projecting out $S_k$ during forward passes ($h \leftarrow h - P_{S_k} h$).

**Mandatory matched controls:**
1. **Random orthogonal control:** Project out a random rank-$k$ subspace at the exact same layers $\mathcal{L}_{\text{core}}$ (5 seeds).
2. **Nearby-layer control:** Project out the same rank-$k$ subspace fitted at $\mathcal{L}_{\text{ctrl}}$ (adjacent unselected layers).
3. **Collateral retention:** Measure simultaneously on every ablated run:
   - The *other* two JSON fields (`valid_input_seen`, `counterexample_seen`),
   - JSON schema validity (`%` valid JSON),
   - Held-out CounterFact recall (20–30 baseline-recalled facts).

- **Pass gate (Criterion 2):** Ablating $S_k$ at $\mathcal{L}_{\text{core}}$ drops held-out `GA4` `exhaustive` accuracy by **≥ 40 percentage points more** than both matched-rank random and nearby-layer controls, while keeping JSON validity ≥ 95%, other fields ≥ 85%, and CounterFact retention ≥ 90%.
- **Stop rule 2:** If targeted ablation fails to beat matched-rank random or nearby-layer controls cleanly, stop—the capability is distributed, not a localized core.

---

### Stage 3 · Compact Sufficiency & Cross-Domain Grafting (Criterion 3)
Test whether the compact $S_k$ subspace is **sufficient** to carry the `exhaustive` signal across domains without the rest of the residual stream:

1. **Cross-domain subspace patching (grafting):** Take a `GA4` `partial_pass` prompt and patch *only* the $k$-dim projection $P_{S_k} h$ from an `A3` `exhaustive` prompt at $\mathcal{L}_{\text{core}}$ (and vice versa: `A3` `partial` → `GA4` `exhaustive`). Measure flip rate on `exhaustive` vs. unintended flips on `valid_input_seen` / `counterexample_seen`.
2. **Non-core nuisance ablation:** Retain $S_k$ while ablating random orthogonal nuisance subspaces of increasing fraction ($25\%, 50\%, 75\%$ of the orthogonal complement at $\mathcal{L}_{\text{core}}$) and verify retention across both `ci_log` and `pr_narrative`.

- **Pass gate (Criterion 3):** Cross-domain grafting flips `exhaustive` cleanly (**≥ 80%**) with **≤ 10%** collateral flips on other fields, and nuisance ablation retains **≥ 80%** of baseline `exhaustive` accuracy.

---

### Stage 4 · Prior–Reasoning Separation under Polarity Flip (Criterion 4)
Re-run Stage 3's cross-domain grafting on the **polarity-inverted** schema (`partial` instead of `exhaustive`) and **permuted key order**:
- Patching an `A3` `exhaustive` $S_k$ projection into a `GA4` `partial_pass` prompt must flip `exhaustive` from `false → true` in the default schema **and** flip `partial` from `true → false` in the inverted schema.
- **Pass gate (Criterion 4):** Semantic flip consistency ≥ **80%** across both polarities and key orders (ruling out a blunt `"true"`/`"false"` logit dial).

---

### Stage 5 · Persistence & Reversibility (Criterion 5)
Optional weight-space edit test (only if Stages 1–4 pass):
- Apply a minimal rank-2 nullspace-projected weight edit on `mlp.down_proj` at $\mathcal{L}_{\text{core}}$ targeting a real residual error (e.g., the 5 `A3 13` `narrative` countermodel misses) while constraining drift in $S_k$ and CounterFact.
- Verify: (a) held-out `GA4` stays at ≥ 95% with zero regressions on `exhaustive`, (b) exact tensor + logit restoration after undo, and (c) subspace audit confirms zero residual drift.

---

## 4. Expected Execution Order & Artifacts

1. `scripts/run_extraction_core_stage0.py` — Stage 0 behavioral invariance pre-gate (`~1 min` on MPS).
2. `scripts/run_extraction_core_stage1.py` — Stage 1 layer sweep, cross-domain alignment, polarity-flip & $W_U$ orthogonalization (`~1 min` on MPS).
3. `scripts/run_extraction_core_stage23.py` — Stage 2 matched-rank ablation + Stage 3–4 cross-domain grafting & polarity controls (`~2–3 min` on MPS).
4. Record outcomes in `src/platos-weight-space/extraction_core_results.md` and update `cognitive-core-synthesis.md` with the side-by-side comparison: **Verdict boundary (Externalized)** vs. **Structured extraction (TBD)**.
