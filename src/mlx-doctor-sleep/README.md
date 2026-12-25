# MLX Doctor Sleep · Unified Local Runtime

Single-process Apple Silicon MLX runtime uniting:
1. **Frozen 4-bit Fact-Stripped Cognitive Core:** `Qwen3-30B-A3B` sliced to `K=64/128` experts (**`8.4 GB`** on disk, zero hooks, `CF 3.3%`, `GA4 100.0%`, `ARC-Easy 93.9%`).
2. **MLX Doctor Sleep (`d = 2048` parallel residual-stream side-branch, layers `[12..16]`):** Online CPU `float64` $C^{-1}$-LoRA **Wake** (`33.5 MB`/layer, `85×` smaller than dense `d_ff`), Wake-orthogonal **KL self-distillation Sleep**, **Active LRU Forgetting**, and **Capacity-Gated Routed Neurogenesis** (rank-128 `fp16` SVD-LoRA tiers persisted as `.safetensors`).
3. **`gia-core` Epistemic Contract ([server.py](server.py)):** Exposes `/plan`, `/extract` (enforcing `active_enabled=False, tiers_enabled=False` so extraction always runs on pure uncontaminated core weights), `/synthesize`, and `/memory/{wake,evict,freeze}`.

---

## Verified Gate Results (Apple M5 Pro, 48 GB Unified Memory)

### Phase 1 Gate (`B = 250` sequential CounterFact edits + 50-step Sleep)
Script: [scripts/run_phase1_gate.py](scripts/run_phase1_gate.py) · Results: [results/phase1_gate.json](results/phase1_gate.json)

| Checkpoint | Recall (`250`) | WT2 PPL | KL vs. `B0` | `GA4` (`64`) | `ARC-Easy` (`100`) | `tok/s` | Base Weights |
|---|---:|---:|---:|---:|---:|---:|---|
| `B0_base` | — | `30.97` | `0.0000` | `100.0%` | `93.9%` | `75.8` | Frozen 4-bit |
| `B250_pre_sleep` | `73.2%` | `43.97` | `0.3194` | **`100.0%`** | `90.9%` | `93.7` | Immutable |
| **`B250_post_sleep` (Wake-orthogonal KL Sleep)** | **`74.4%`** (`+1.2`) | `43.44` | `0.3437` | **`100.0%`** | `87.9%` | **`95.3`** | **Immutable (`True`)** |

**Key Phase 1 findings:**
- **Mixed `WT2 + chat` covariance $C_0$ is essential:** Calibrating $C_0$ on raw WikiText-2 alone left the `<|im_start|>` chat-template subspace unprotected (`GA4 → 0%`); mixing chat-formatted `A3`/`ARC-train` prompts (zero `GA4` leakage) held **`GA4 = 100.0%`** across every checkpoint and cut `KL` by `31×`.
- **Wake-orthogonal KL Sleep prevents forgetting at `d = 2048`:** Unprojected Sleep erased Wake facts (`73.6% → 18.8%`) because 250 Wake keys span `12%` of `d = 2048`; projecting $\Delta W_{\text{sleep}}^{\perp} = \Delta W_{\text{sleep}}(I - Q Q^\top)$ against the QR basis of active Wake keys **increased** recall (`73.2% → 74.4%`).
- **Exact $O(d_{\text{in}})$ saturation law:** At `d = 2048` (`4×` narrower than `Llama-3.2-3B`'s `d_ff = 8192`), `KL` crosses `0.22` by `B ≈ 200` — confirming why Phase 2 freezes `5–6 MB` SVD-LoRA tiers around `KL ≥ 0.14`.

### Phase 2 Gate (`B = 500` sequential edits: Core vs. Unpruned Control)
Script: [scripts/run_phase2_gate.py](scripts/run_phase2_gate.py) · Results: [results/phase2_gate.json](results/phase2_gate.json) · [results/phase2_unpruned_control.json](results/phase2_unpruned_control.json)

All Phase 2 runs use **mean-centered `TierRouter`** (`x - μ_wt2` before L2 norm, skipping pos-0 attention sink, `τ = 0.85`), **damped LRU downdating (`α = 0.75`)**, and **150-edit / `KL ≥ 0.12` tier sizing**.

| Model & Mode (`B = 500`) | Tiers | Recall (`500`) | Active / Evicted | WT2 PPL | KL vs. `B0` | Gen. Abstain | `GA4` | `ARC-Easy` | `tok/s` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`8.4 GB` Core** · `fixed_buffer` | `0` | `64.8%` | — | `48.47` | `0.4639` | — | `100.0%` | `87.9%` | `95.8` |
| **`8.4 GB` Core** · `lru_active_trace` (`K=150, α=0.75`) | `0` (`0` skips) | `16.0%` | `53.3%` / **`0.0%`** | **`30.99`** | `0.0627` | — | **`100.0%`** | **`93.9%`** | `64.4` |
| **`8.4 GB` Core** · **`routed_neurogenesis`** | **`4`** (`23.9 MB`) | **`70.6%`** | — | **`30.12`** | **`0.0166`** | **`90.0%`** | **`100.0%`** | **`93.9%`** | **`73.5`** |
| `16.0 GB` Unpruned · `fixed_buffer` | `0` | `82.4%` | — | `16.50` | `0.5509` | — | `100.0%` | `93.9%` | `73.1` |
| **`16.0 GB` Unpruned** · **`routed_neurogenesis`** | **`4`** (`23.9 MB`) | **`81.4%`** | — | **`10.70`** | **`0.0113`** | **`95.0%`** | **`100.0%`** | **`97.0%`** | **`71.4`** |

**Key Phase 2 & Unpruned Control findings:**
- **Damped downdating (`α = 0.75`) eliminated all LRU guard skips (`1,648 → 0`)**, pinning `WT2 = 30.99` (within `0.02` of `B0 = 30.97`) and restoring `ARC-Easy` to `93.9%` (`0.0%` regression).
- **Mean-centered `TierRouter` + 150-edit tier cap** lifted `8.4 GB` Core `routed_neurogenesis` recall from `62.8% → 70.6%` (`+7.8 pts`, beating `fixed_buffer`'s `64.8%`) and cut `KL` to **`0.0166`** (`28×` lower than `fixed_buffer`).
- **Unpruned control refines the "stubborn encyclopedia" hypothesis:** Unlike direct dense `mlp.down_proj` editing (`core_4.76B` > `base_7.62B`), when editing via an external `d = 2048` residual-stream side-branch on MoE, the unpruned `16.0 GB` model achieves higher recall (`81.4%` vs. `70.6%`), higher abstention (`95.0%` vs. `90.0%`), and lower `KL` (`0.0113`) because its full 128 experts provide sharper residual-stream entity keys—giving a clean size-vs.-capacity trade-off (`8.4 GB` trivia-stripped Core vs. `16.0 GB` unpruned MoE).

### Phase 3 Integration Suite (`gia-core` Contract)
Test: [tests/test_gia_integration.py](tests/test_gia_integration.py) · Results: [results/phase3_integration.json](results/phase3_integration.json)

- **Test 1 (`/extract` pure-core isolation with 4 persisted Phase 2 tiers loaded):** **`GA4 = 64/64` (`100.0%`), `0` false `preserved`**.
- **Test 2 (Coordinated `A → B` revocation on 5 held-out CounterFact prompts, `alpha=0.75`):** **`A_before = 80%` → `B_after = 80%`**, **`stale_A = 0%`**, **`guard_skips = 0`**.
- **Test 3 (`/plan` & `/synthesize`):** Constrained `/plan` selected `record_undetermined` strictly from the projected `CapabilitySet`, and `/synthesize` preserved the certified `undetermined` verdict.

### Live HTTP End-to-End `gia-core` Agent Loop (`Next #2`)
Bridge: [mlx_ds/client.py](mlx_ds/client.py) · [mlx_ds/gia_kernel.py](mlx_ds/gia_kernel.py) · Server: [server.py](server.py) · E2E Test: [tests/test_live_gia_loop.py](tests/test_live_gia_loop.py) · Results: [results/live_gia_http_e2e.json](results/live_gia_http_e2e.json)

Runs the real single-threaded `HTTPServer` (thread-affine for MLX GPU streams) over localhost against the `8.4 GB` Cognitive Core + 4 persisted Phase 2 tiers (`23s` total):
- **Scenario A (Multi-turn epistemic verification):** Turn 1 partial unit-test report → pure-core `POST /extract` → `CapabilityAuthority` withholds `certify_preserved` and commits `undetermined` (`rev=1`) → `POST /plan` chooses `run_exhaustive_check` → Turn 2 exhaustive probe → `POST /extract` → certified `preserved` (`rev=2`, SHA-256 provenance digest) → `POST /synthesize`.
- **Scenario B (Transactional authority guards):** Stale `expected_revision=0` atomically rejected (`REVISION_CONFLICT`), and unauthorized `certify_preserved` on partial evidence denied (`CAPABILITY_DENIED`).
- **Scenario C (Live HTTP `A → B` revocation + KL Sleep + post-mutation `/extract`):** `A_before = 100%` → `POST /memory/evict` (`α=0.75`, `0` guard skips) + `POST /memory/wake` + 10-step `POST /memory/sleep` → **`B_after = 80%`**, **`stale_A = 0%`**, and post-mutation `POST /extract` holds **`16/16` `GA4` (`0` false `preserved`)**.

---

## Looped MoE Extension · Doctor Sleep on `Inkling-2-Mini-core-4bit` (Looped vs. Non-Looped Layers)

Script: [scripts/run_inkling2_looped_sleep.py](scripts/run_inkling2_looped_sleep.py) · Results: [results/inkling2_looped_sleep.json](results/inkling2_looped_sleep.json) · [results/inkling2_looped_sleep_highgain.json](results/inkling2_looped_sleep_highgain.json)

Tests `ParallelMemoryBlock` (`d = 2304`, `B = 100` CounterFact edits + 30-step Wake-orthogonal KL Sleep) on the standalone **`9.16 GB`** `Inkling-2-Mini-core-4bit` (`WT2 = 12.73`, `ARC = 96.0%`, `GA4 = 100.0%`, `A3 = 47/48`), comparing three matched 4-layer physical bands:

| Gain Regime | Arm (4 physical layers) | Effective Sites | Post-Sleep Recall | WT2 PPL (Base `12.73`) | KL vs. `B0` | $R_C / R_{C,0}$ | `ARC-Easy` (`100`) |
|---|---|---:|---:|---:|---:|---:|---:|
| Low (`lr=1.5e-3, cap=0.15`) | `early_non_looped [2..5]` | `4` | `15.0%` | `12.71` | `0.0048` | `1.04×` | `96.0%` |
| Low (`lr=1.5e-3, cap=0.15`) | **`mid_looped_3x [8..11]`** | **`12`** | **`19.0%`** | `12.75` | `0.0064` | **`1.00×`** | `96.0%` |
| Low (`lr=1.5e-3, cap=0.15`) | `late_non_looped [18..21]` | `4` | `13.0%` | `12.72` | `0.0007` | `0.80×` | `96.0%` |
| High (`lr=6e-3, cap=0.60`) | `early_non_looped [2..5]` | `4` | `47.0%` | `12.72` | `0.0102` | `1.03×` | **`96.0%`** |
| High (`lr=6e-3, cap=0.60`) | **`mid_looped_3x [8..11]`** | **`12`** | **`60.0%`** (`61%` pre) | `13.50` (`13.63` pre) | **`0.0825`** (`0.095` pre) | **`0.96×`** | **`96.0%`** |
| High (`lr=6e-3, cap=0.60`) | `late_non_looped [18..21]` | `4` | `27.0%` | `12.81` | `0.0101` | `0.76×` | **`96.0%`** |

**Key findings:**
1. **Recurrent looping acts as a coherent gain amplifier:** At matched 4 physical layers and `0.0%` `ARC-Easy` regression (`96.0%`), `mid_looped_3x [8..11]` lifted recall to **`60.0%`** vs. `47.0%` (`early_non_looped`) and `27.0%` (`late_non_looped`).
2. **Pass-to-pass key coherence explains why:** Subject keys inside `mid_looped_3x` stay strongly aligned across all 3 recurrent passes (`cos(k_p1, k_p2) = 0.870`, `cos(k_p2, k_p3) = 0.898`, `cos(k_p1, k_p3) = 0.846`), so a single $C^{-1}$-preconditioned Wake row $a_l$ fires with nearly identical magnitude on every pass (`|a · k| = [18.71, 19.15, 18.72]`).
3. **$C^{-1}$ orthogonality holds across passes (`R_C/R_{C,0} = 0.96×`), with an `~8×` KL amplification trade-off:** `mid_looped_3x` accumulates `KL` ~8× faster (`0.0825` vs. `0.0102`), while Wake-orthogonal KL Sleep still heals `WT2` (`13.63 → 13.50`) and `KL` (`0.0950 → 0.0825`) with minimal recall loss (`61% → 60%`).

---

## Next-Wave Extensions (`NW-1` – `NW-6` + Hardening Controls)

| Protocol | Key Result | Artifacts |
|---|---|---|
| **`NW-1` Multi-Hop Editing + Paraphrase Control** | Unpruned `Qwen3-30B-A3B` (`16 GB`) achieved **`68.3%` latent 2-hop composition** (`80.0%` CoT, stale `58.3% → 11.7%`, `KL = 0.0281`) and held **`46.7%` latent 2-hop** when the subject moved mid-sentence with zero shared prefix. `8.4 GB` core dropped to `10.0%` because trivia stripping erased `Hop2-base` (`88.3% → 1.7%`). | [nw1_multihop_editing.json](results/nw1_multihop_editing.json) · [nw1_paraphrase_control.json](results/nw1_paraphrase_control.json) |
| **`NW-2` Pass-Indexed Plasticity (`Inkling-2-Mini`)** | **`pass_3_only`** gating beat `all_3_passes` on every axis: **`69.0%` recall** (vs. `59.0%`) at **`3×` lower KL (`0.0156` vs. `0.0467`)**, `ARC = 96.0%`, `GA4 = 100.0%`. Cross-pass router overlap `Jacc@32 = 1.0`; loop-depth ablation showed a sharp `3L` generative phase transition (`1L/2L` collapse). | [nw2_pass_gated_sleep.json](results/nw2_pass_gated_sleep.json) · [nw2_a3_loops.json](results/nw2_a3_loops.json) |
| **`NW-3` Certifiable Memory Tiers + Adaptive Control** | Blind `V_low` scrubbing destroyed legitimate CounterFact recall (`86.3% → 2.5–13.8%`), whereas `gia-core` **provenance-projected scrubbing ($\Delta W_{\text{tier}} P_{K_{\text{legit}}}$) collapsed ASR `100% → 0%` across all $\beta \in \{0.0, 0.5, 1.0\}$ while keeping `85.0–88.8%` recall and `100%` forced `GA4`**. An adaptive attacker forced inside $\operatorname{span}(Q_{\text{legit}})$ collapsed legitimate recall (`85% → 10–21%`), spiked $\sigma_1(\Delta W V_{\text{low25}})$ `3.1×–5.3×`, and broke forced `GA4`. | [nw3_tier_auditing.json](results/nw3_tier_auditing.json) · [nw3_adaptive_control.json](results/nw3_adaptive_control.json) · [tier_auditor.py](mlx_ds/tier_auditor.py) |
| **`NW-4` Weight-Space Holonomy & Parfitian Fission–Fusion** | Closed loops at `α = 0.75` stayed flat (`KL = 0.0022`, `0` skips); `AB` vs `BA` showed clear non-commutativity (`KL = 0.056–0.067`). On forked branches with 30 conflicts, **`gia_routed` achieved exact Parfitian flatness (`AB == BA`: `74.3% / 74.3%` unique, `93.3%` winner, `0.0%` stale, `KL = 0.000006`)** vs. `naive_sum` (`36.7%` winner, `23.3%` stale). | [nw4_holonomy_fission_fusion.json](results/nw4_holonomy_fission_fusion.json) |
| **`NW-5` Asymmetric Core & Boolean Expert Algebra** | `early_heavy [96,56,40]` matched unpruned `ARC = 97.0%`, while `late_heavy [40,56,96]` won Wake recall (`82.5%` vs `77.5%`). Zero-shot **`(M_nuc ∪ Code ∪ Schema) \ Trivia`** (`avg_K = 42.8`, `66.6%` pruned) hit **`GA4 = 100%`, `Code = 87.5%`, `CF = 0.0%`**. | [nw5_asymmetric_core_and_algebra.json](../platos-weight-space/results/nw5_asymmetric_core_and_algebra.json) |
| **`NW-6` Kernel-Guided Procedural Sleep + Conjunction** | `9–14` `gia-core` rejections cut unseen denials `70.8% → 0.0%` (`canary_gate`) and `45.8% → 0.0% / 12.5%` (`dep_rollback`) at `KL = 0.0085`, `GA4 = 100%`. On a true 4-quadrant conjunction (`restricted ∧ approvals=1`), batch rank-8 / SwiGLU (`h=16`) lifted unseen accuracy from **`25.0% → 78.1% / 75.0%`** (`KL = 0.0026–0.0055`, `GA4 = 100%`) vs. `40.6%` rank-1 linear. | [nw6_kernel_procedural_sleep.json](results/nw6_kernel_procedural_sleep.json) · [nw6_nonlinear_conjunction.json](results/nw6_nonlinear_conjunction.json) |

---

## Quickstart

```bash
# Run the local HTTP server for gia-core (default http://127.0.0.1:8765)
HF_HUB_OFFLINE=1 /Users/ryoshu/.pyenv/versions/3.11.14/bin/python -B src/mlx-doctor-sleep/server.py

# Run the Phase 3 end-to-end integration test suite
HF_HUB_OFFLINE=1 /Users/ryoshu/.pyenv/versions/3.11.14/bin/python -B src/mlx-doctor-sleep/tests/test_gia_integration.py
```
