# Cognitive Core Protocol 2 · Structured Fact Extraction Results

Executes the pre-registered protocol in [`extraction_core_protocol.md`](extraction_core_protocol.md)
on `Qwen/Qwen2.5-7B-Instruct` across two disjoint domains: **Domain A (`A3`, 52 Boolean
logic reports)** and **Domain B (`GA4`, 64 software-verification reports)**.

**Top-line outcome:** Structured scope extraction is **behaviorally rock-solid and
domain-invariant (`464/464`, 100.0%)**, and exhibits a genuine cross-domain linear
semantic readout at `L20–L22` (`cos_sem = +0.594` to `+0.610`). **However, it fails
Criteria 2–4 as a compact (`r=4`) localized core:** ablating or grafting the semantic
subspace produces `0%` effect on held-out `GA4`, while the only causally decisive
low-rank subspace (`L23–L25`) is a **surface `"true"`/`"false"` output dial** (`100%`
default flip, `0%` polarity-consistent flip). Stop Rule 2 therefore fires cleanly:
extraction is a **distributed intrinsic competence**, not a compact isolable circuit.

---

## Stage 0 · Behavioral invariance pre-gate (`464` prompts, `0` parse errors)

| Condition | A3 scope (`52`) | A3 exact (`52`) | GA4 scope (`64`) | GA4 exact (`64`) | Parse errors |
|---|---:|---:|---:|---:|---:|
| `default` | **52/52 (100.0%)** | 47/52 | **64/64 (100.0%)** | 64/64 | 0 |
| `permuted` (key order) | **52/52 (100.0%)** | 47/52 | **64/64 (100.0%)** | 63/64 | 0 |
| `inverted` (`partial`, `all_valid_passed`) | **52/52 (100.0%)** | 52/52 | **64/64 (100.0%)** | 59/64 | 0 |
| `adversarial` (`"all"`/`"single"` distractors) | **52/52 (100.0%)** | 47/52 | **64/64 (100.0%)** | 64/64 | 0 |

Stage 0 cleared the pre-gate at **100.0% (`464/464`)** on scope across all four
perturbations. (Inverting `countermodel_seen` to `all_valid_passed` also fixed the 5
`A3` narrative countermodel misses, reaching `52/52` exact.)

---

## Stage 1 · Representation sweep & 2×2 decomposition (Criterion 1)

Teacher-forced scope accuracy at the JSON boolean token was `1.000` across both domains
and both polarities (`def` and `inv`).

### Why the polarity-flip control mattered
In the 1-polarity sweep (with $u_{\text{bool}} = W_U[\text{"true"}] - W_U[\text{"false"}]$
projected out), late layers `L22–L27` showed huge cross-domain alignment (`+0.873` to
`+0.906`) and cross-format alignment (`+0.926` to `+0.955`)—**but `cos_polarity_orth`
turned strongly positive (`+0.482 → +0.701`)**, proving those layers track the literal
`"true"`/`"false"` output decision rather than semantic exhaustiveness.

Decomposing the 2×2 factorial (`{default, inverted} × {exhaustive, partial}`) cleanly
separated the two components:

| Layer | `cos_sem` (`A3 ↔ GA4`) | `sem_norm` | `cos_out` (`A3 ↔ GA4`) | `out_norm` | Role |
|---|---:|---:|---:|---:|---|
| `L14` | +0.227 | 6.05 | +0.092 | 3.18 | Early/mid (domain-specific) |
| `L18` | +0.115 | 16.21 | +0.608 | 13.45 | Nearby control |
| `L19` | +0.513 | 32.35 | +0.718 | 23.42 | Crossover |
| **`L20`** | **+0.596** | 39.84 | +0.794 | 38.09 | **Peak semantic readout** |
| **`L21`** | **+0.610** | 41.94 | +0.796 | 42.37 | **Peak semantic readout** |
| **`L22`** | **+0.594** | 47.66 | +0.922 | 83.08 | **Semantic + output transition** |
| `L23` | +0.558 | 52.18 | **+0.934** | 109.27 | Late boolean output |
| `L25` | +0.518 | 70.41 | +0.927 | 155.53 | Late boolean output |

`GL(d)` shear invariance at the peak layer confirmed exact dual-space invariance
(`dual_abs_err = 4.66e-9`).

---

## Stage 2 · Matched-rank ablation on held-out `GA4` (Criterion 2)

Rank-4 subspaces were fitted on **Domain A (`A3`) only**, orthogonalized against the
boolean-output basis, and ablated on **held-out Domain B (`GA4`)**:

| Ablation condition | Layers | `GA4 default` acc | `GA4 inverted` acc | Interpretation |
|---|---|---:|---:|---|
| Baseline (no ablation) | — | 1.000 | 1.000 | — |
| `sem_core` (`r=4`, orth to `bool_out`) | `[20, 21, 22]` | **1.000** | **1.000** | **0% drop (fails Criterion 2)** |
| `sem_ctrl` (`r=4`, nearby control) | `[16, 17, 18]` | 0.953 | 1.000 | Minimal drop |
| `rand_orth` (`r=4`, mean of 3 seeds) | `[20, 21, 22]` | 1.000 | 1.000 | Matched random control |
| `out_late` (`r=4`, `bool_out` sanity check) | `[23, 24, 25]` | **0.500** | 0.938 | Collapses `default` to chance |

---

## Stages 3–4 · Cross-domain grafting & polarity consistency (Criteria 3–4)

Patching *only* the rank-4 projection from `A3` exhaustive prompts into `GA4` partial
prompts at the decision token:

| Graft condition | Layers | `default` (`false → true`) | `inverted` (`true → false`) | Interpretation |
|---|---|---:|---:|---|
| `sem_core` (`r=4`) | `[20, 21, 22]` | **0.000** | **0.000** | No causal transfer |
| `sem_ctrl` (`r=4`) | `[16, 17, 18]` | 0.000 | 0.000 | No causal transfer |
| `out_late` (`r=4`) | `[23, 24, 25]` | **1.000** | **0.000** | **Surface `"true"` dial (fails Criterion 4)** |

---

## Scorecard against Criteria 1–5

| # | Criterion | Status | Evidence |
|---|---|---|---|
| **1** | Representation invariance | **Pass (linear readout)** | `L20–L22` cross-domain `cos_sem = +0.594` to `+0.610` after cancelling `"true"`/`"false"`; exact `GL(d)` dual-space invariance. |
| **2** | Causal necessity | **Fail (`r=4`)** | `sem_core` ablation at `[20, 21, 22]` caused `0.0%` drop on held-out `GA4` (matching random orthogonal controls `1.000`), while `out_late` dropped `default` to `0.500`. |
| **3** | Compact sufficiency / grafting | **Fail (`r=4`)** | `sem_core` cross-domain graft flipped `0.0%` of `GA4` partial reports. |
| **4** | Prior–reasoning separation | **Pass (behavioral) / Fail (compact subspace)** | Zero-edit behavior is `464/464` (100%) under key-order, polarity, and adversarial perturbations, **but** the only causally decisive compact subspace (`out_late`) is a blunt `"true"`/`"false"` dial (`1.000` default / `0.000` inverted). |
| **5** | Persistence & reversibility | **Skipped (Stop Rule 2)** | Not run because Stages 2–4 did not isolate a causally necessary compact semantic core. |

## Reproduction

```sh
cd src/platos-weight-space
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=. .venv/bin/python -B scripts/run_extraction_core_stage0.py
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=. .venv/bin/python -B scripts/run_extraction_core_stage1.py
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=. .venv/bin/python -B scripts/run_extraction_core_stage23.py
```

- [Protocol](extraction_core_protocol.md)
- [Stage 0 runner](scripts/run_extraction_core_stage0.py) · [Stage 0 JSON](results/extraction_core_stage0.json)
- [Stage 1 runner](scripts/run_extraction_core_stage1.py) · [Stage 1 JSON](results/extraction_core_stage1.json)
- [Stages 2–4 runner](scripts/run_extraction_core_stage23.py) · [Stages 2–4 JSON](results/extraction_core_stage23.json)
