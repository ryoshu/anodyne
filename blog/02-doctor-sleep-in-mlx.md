# Doctor Sleep in MLX: Continual Memory on Frozen 4-Bit MoEs & Looped MoEs

*How to write, consolidate, and revoke 500 sequential facts on a frozen 4-bit Mixture-of-Experts model at 71–73 tok/s and 10–12 GB RAM on Apple Silicon—and what happens when you attach continual memory to a looped transformer's recurrent layers.*

---

Once you strip an LLM down to a compact, local Cognitive Core—or even if you run a standard 4-bit quantized MoE locally—you hit the classic continual-learning wall: **how do you teach a frozen 4-bit model new facts online without fine-tuning, without dequantizing its weights, and without destroying its general capabilities?**

Standard weight-editing methods (ROME, MEMIT, AlphaEdit) assume you can compute and mutate `float32`/`bf16` MLP projection matrices (`mlp.down_proj`) in place. On a 4-bit quantized MoE like `Qwen3-30B-A3B` (`128` experts/layer) or a Looped MoE like `Inkling-2-Mini`, mutating quantized expert weights in place is a non-starter: you'd have to dequantize, edit, and re-quantize on every write, and the covariance matrices ($C_0$) for wide MLP intermediate dimensions quickly blow past local memory.

In [`src/mlx-doctor-sleep/`](../src/mlx-doctor-sleep/README.md), we solved this by moving continual memory *out* of the quantized experts and into a **parallel residual-stream side-branch** in Apple MLX—leaving the base 4-bit weights cryptographically (SHA-256) immutable.

---

## The Architecture: `d = 2048` Parallel Residual-Stream Side-Branches

Instead of editing inside `mlp.down_proj` (width `18,944` on dense `Qwen2.5-7B`, or `128` separate experts on `Qwen3-30B-A3B`), we attach a lightweight `ParallelMemoryBlock` alongside a small band of frozen 4-bit MoE layers (e.g., layers `[12..16]`):

$$h_{\ell+1} = h_\ell + \text{MoE}_{\text{frozen 4-bit}}(h_\ell) + \Delta W_{\text{active}}(h_\ell) + \sum_{t \in \text{routed}} \Delta W_{\text{tier}, t}(h_\ell)$$

This single architectural choice unlocks four systems wins immediately:

1. **`85×` smaller covariance matrices:** Because the side-branch operates on the residual stream (`d = 2048` on `Qwen3-30B-A3B`) rather than dense MLP intermediate width (`d_ff = 18,944`), the `float64` inverse covariance matrix $C^{-1}$ shrinks from **`14.3 GB`** (on dense `Qwen2.5-7B`) down to **`168 MB`** across 5 layers (`33.5 MB`/layer).
2. **Zero dequantization:** Base 4-bit MoE weights are never unpacked, re-quantized, or touched. We verify SHA-256 digests of the base tensors before and after 500 edits (`0` mutations).
3. **Four-stage Doctor Sleep lifecycle:**
   - **Wake ($C^{-1}$-LoRA):** Online rank-1 updates preconditioned by CPU `float64` $C^{-1}$ so new factual writes lie orthogonal to general language directions.
   - **Sleep (Wake-orthogonal KL self-distillation):** Unlabeled distillation against the unedited base logits, projected into the orthogonal complement of active Wake keys: $\Delta W_{\text{sleep}}^{\perp} = \Delta W_{\text{sleep}}(I - Q Q^\top)$.
   - **Active LRU Forgetting:** Damped covariance downdating (`α = 0.75`) that evicts old or revoked facts cleanly.
   - **Capacity-Gated Routed Neurogenesis:** When the active buffer approaches its $O(d_{\text{in}})$ capacity limit (`150` edits or `KL ≥ 0.12`), it freezes into a compact rank-128 `fp16` SVD-LoRA **tier** (`~6 MB` on disk as `.safetensors`), resets the active buffer, and routes future queries via a mean-centered `TierRouter`.

---

## Three Failure Modes That Actually Mattered in Practice

Getting this to work cleanly at `d = 2048` exposed three sharp engineering failure modes—each with a clean mathematical fix:

1. **Unprotected chat templates (`GA4 → 0%`):** Calibrating $C_0$ on raw WikiText-2 alone left the `<|im_start|>` chat-template subspace unguarded. Within 250 edits, JSON extraction (`GA4`) collapsed to `0%`. Mixing chat-formatted calibration prompts (`A3` + `ARC-Easy` train, zero `GA4` leakage) into $C_0$ immediately held **`GA4 = 100.0%`** across every checkpoint and cut `KL` divergence by **`31×`**.
2. **Unprojected Sleep erases Wake facts at narrow `d`:** At `d = 2048`, 250 Wake keys span `~12%` of the entire residual stream. Naive KL Sleep wiped recall from `73.6% → 18.8%`. Projecting the Sleep gradient orthogonal to the QR basis of active Wake keys ($\Delta W_{\text{sleep}}^{\perp}$) flipped forgetting into a slight gain: **`73.2% → 74.4%`**.
3. **Rank-1 downdate instability (`1,648` guard skips → `0`):** Exact Sherman–Morrison rank-1 downdating of $C^{-1}$ during LRU eviction frequently violates positive-definiteness (`1,648` guard skips across 500 edits), letting evicted facts linger. Damping the downdate step (`α = 0.75`) eliminated **all `1,648` guard skips (`0` skips across 1,750 downdates)**, pinned `WT2` perplexity to **`30.99`** (within `0.02` of `B0 = 30.97`), and yielded **`0.0%`** recall on evicted facts.

---

## 500-Fact Continual Learning: The Honest Unpruned Control

We benchmarked `B = 500` sequential CounterFact edits on Apple M5 Pro (48 GB unified memory) across our physically sliced **`8.4 GB` Fact-Stripped Core** (`Qwen3-30B-A3B`, `64/128` experts) and the **`16.0 GB` Unpruned Base** (`128/128` experts).

| Model & Mode (`B = 500` edits) | Tiers (Disk) | Recall (`500`) | Oldest `0–100` | WT2 PPL | KL vs. `B0` | Gen. Abstain | `GA4` | `ARC-Easy` | `tok/s` | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`8.4 GB` Core** · `fixed_buffer` | `0` | `64.8%` | `39.0%` | `48.47` | `0.4639` | — | `100.0%` | `87.9%` | `95.8` | — |
| **`8.4 GB` Core** · `lru_active_trace` (`K=150`) | `0` | `16.0%` | `0.0%` (evicted) | `30.99` | `0.0627` | — | `100.0%` | `93.9%` | `64.4` | — |
| **`8.4 GB` Core** · **`routed_neurogenesis`** | **`4` (`23.9 MB`)** | **`70.6%`** | **`71.0%`** | **`30.12`** | **`0.0166`** | **`90.0%`** | **`100.0%`** | **`93.9%`** | **`73.5`** | **`10.37 GB`** |
| `16.0 GB` Unpruned · `fixed_buffer` | `0` | `82.4%` | `68.0%` | `16.50` | `0.5509` | — | `100.0%` | `93.9%` | `73.1` | — |
| **`16.0 GB` Unpruned** · **`routed_neurogenesis`** | **`4` (`23.9 MB`)** | **`81.4%`** | **`81.0%`** | **`10.70`** | **`0.0113`** | **`95.0%`** | **`100.0%`** | **`97.0%`** | **`71.4`** | **`11.62 GB`** |

Two results stand out here:

1. **Routed Neurogenesis eliminates catastrophic forgetting on oldest eras:** On the `8.4 GB` Core, a single `fixed_buffer` degrades to `39.0%` on the oldest facts (`0–100`) and blows `KL` to `0.4639` (`ARC-Easy` drops `6` points). Freezing 4 routed SVD-LoRA tiers (`23.91 MB` total on disk, mean-centered `TierRouter` at `τ = 0.85`) lifts oldest-era recall from **`39.0% → 71.0%`**, cuts `KL` by **`28×` (`0.0166`)**, holds **`GA4 = 100.0%`** and **`ARC-Easy = 93.9%`** (`0.0` loss), and runs at **`73.5 tok/s`** inside **`10.37 GB` peak RSS**.
2. **The honest control falsified our "stubborn encyclopedia" hypothesis on MoE:** Earlier, when we ran Doctor Sleep directly on dense `mlp.down_proj` (`Qwen2.5-7B` sliced to `4.76B` vs. unpruned `7.62B`, `B = 200`), the pruned core actually *beat* the unpruned base on recall (`35.5%` vs. `30.0%`), ran `12.5×` faster, and saw **50 steps of unlabeled Sleep cut its post-pruning perplexity in half (`WT2 68.55 → 38.34 → 34.34`) with `0.0%` forgetting**. We wondered if stripping old trivia made the core more receptive to new facts. On MoE with an external `d = 2048` side-branch, the unpruned control cleanly falsified that story: the `16.0 GB` unpruned model beat the `8.4 GB` core by **`+10.8` points (`81.4%` vs. `70.6%`)** with `95.0%` abstention and `0.0113` `KL`. Why? Because keeping all 128 experts produces sharper residual-stream entity representations for obscure subjects, giving `TierRouter` and $C^{-1}$-LoRA cleaner keys. Instead of a free lunch, we get an honest **RAM-vs.-recall Pareto pair** inside the exact same runtime.

---

## Continual Memory on a Looped MoE (`Inkling-2-Mini`): Recurrent Amplification

What happens when you attach `ParallelMemoryBlock` to a **Looped MoE** (`Inkling-2-Mini-core-4bit`, `9.16 GB` standalone MLX checkpoint, `24` physical layers where middle layers `6–17` execute **`3×`**)?

We ran a controlled 3-band ablation (`B = 100` CounterFact edits + 30-step Wake-orthogonal KL Sleep, `d = 2304`), attaching `ParallelMemoryBlock` to exactly **4 physical layers** in each band:
- `early_non_looped [2..5]` (`4` effective sites, `1×`)
- `mid_looped_3x [8..11]` (`12` effective sites, `3×`)
- `late_non_looped [18..21]` (`4` effective sites, `1×`)

| Gain Regime | 4-Layer Physical Band | Effective Sites | Post-Sleep Recall (`100`) | WT2 PPL (Base `12.73`) | KL vs. `B0` | $R_C / R_{C,0}$ | `ARC-Easy` (`100`) |
|---|---|---:|---:|---:|---:|---:|---:|
| Low (`lr=1.5e-3`) | `early_non_looped [2..5]` | `4` | `15.0%` | `12.71` | `0.0048` | `1.04×` | `96.0%` |
| Low (`lr=1.5e-3`) | **`mid_looped_3x [8..11]`** | **`12`** | **`19.0%`** | `12.75` | `0.0064` | **`1.00×`** | `96.0%` |
| Low (`lr=1.5e-3`) | `late_non_looped [18..21]` | `4` | `13.0%` | `12.72` | `0.0007` | `0.80×` | `96.0%` |
| High (`lr=6e-3`) | `early_non_looped [2..5]` | `4` | `47.0%` | `12.72` | `0.0102` | `1.03×` | **`96.0%`** |
| High (`lr=6e-3`) | **`mid_looped_3x [8..11]`** | **`12`** | **`60.0%`** (`61%` pre) | `13.50` (`13.63` pre) | **`0.0825`** (`0.095` pre) | **`0.96×`** | **`96.0%`** |
| High (`lr=6e-3`) | `late_non_looped [18..21]` | `4` | `27.0%` | `12.81` | `0.0101` | `0.76×` | **`96.0%`** |

Attaching the exact same 4-layer memory budget to the `3×`-looped middle layers jumped recall to **`60.0%`** vs. **`47.0%`** (early) and **`27.0%`** (late), with **`0.0` points of `ARC-Easy` regression (`96.0%`)** across all three bands and near-zero Sleep forgetting (`61% → 60%`).

**Why doesn't the looped residual stream scramble the rank-1 adapter across passes?**

We logged pass-by-pass residual-stream diagnostics (`pass_diagnostics`) on the subject keys inside `mid_looped_3x`:
- Cross-pass cosine alignment stayed tightly locked across all three loops: **`cos(p1, p2) = 0.870`**, **`cos(p2, p3) = 0.898`**, **`cos(p1, p3) = 0.846`**.
- Consequently, the single rank-1 $C^{-1}$ Wake row $a_\ell$ fired with nearly identical magnitude on every pass: **`|a · k| = [18.71, 19.15, 18.72]`**.

Recurrence acts as a **coherent gain amplifier** without breaking $C^{-1}$ orthogonality ($R_C / R_{C,0} = 0.96\times$). The flip side is equally clean: because the same delta also acts `3×` on general text, `mid_looped_3x` accumulates `~8×` higher `KL` (`0.0825` vs. `0.0102`)—meaning looped layers buy higher recall per megabyte of adapter weight, at the cost of a tighter `KL` budget before tier freezing.

---

## Pass-3-Only Plasticity (`NW-2`) & Latent Multi-Hop Composition (`NW-1`)

Two follow-up studies pushed this side-branch architecture well past single-hop recall:

1. **Pass-3-only gating dominates `all_3_passes` on every axis (`NW-2`):** Instead of firing `ParallelMemoryBlock` identically on all three loops of `Inkling-2-Mini`, we gated Wake and Sleep by loop pass index $t \in \{1, 2, 3\}$ with pass-specific covariance $C_t^{-1}$ ([`nw2_pass_gated_sleep.json`](../src/mlx-doctor-sleep/results/nw2_pass_gated_sleep.json)):
   - **`pass_3_only`** lifted post-Sleep recall to **`69.0%`** (beating `all_3_passes` at `59.0%`, `pass_2_only` at `40.0%`, and `pass_1_only` at `19.0%`) while **cutting `KL` by `3×` (`0.0156` vs. `0.0467`)**, holding `ARC-Easy = 96.0%`, `GA4 = 100.0%`, and `R_C/R_{C,0} = 0.923×`.
   - Profiling cross-pass MoE routing showed `Jaccard@32 = 1.0` (`JSD = 0.0`) across passes 1, 2, and 3—proving pass specialization lives in **residual-stream depth**, not expert routing.
2. **Latent 2-hop composition without CoT (`NW-1` + Paraphrase Control):** Model-editing methods notoriously fail compositional multi-hop queries (*edit Hop 1: "The Eiffel Tower is located in Tokyo" → ask Hop 2: "What country is it in?"*). Because `ParallelMemoryBlock` writes into `L12–16` of unpruned `Qwen3-30B-A3B` (`16 GB`), leaving **31 unpruned downstream layers (`L17–47`)** to resolve `city → country`, it achieved **`68.3%` latent 2-hop composition without CoT** (`80.0%` with CoT, cutting stale old answers `58.3% → 11.7%`, `KL = 0.0281`, `ARC = 97.0%`). Even under our strict syntactic paraphrase control ([`nw1_paraphrase_control.json`](../src/mlx-doctor-sleep/results/nw1_paraphrase_control.json)) where the subject moved mid-sentence with **zero shared prefix** (*"The country containing the Eiffel Tower is"*), latent 2-hop composition still held **`46.7%`** (up from `0.0%` at `B0`). By contrast, the `8.4 GB` fact-stripped core dropped to `10.0%` latent 2-hop because stripping `96.7%` of CounterFact also erased `Hop2-base` (`88.3% → 1.7%`)—a crisp boundary condition on trivia-stripped cores.

---

## Reproducing the Runtime

Everything runs locally in a single Python/MLX process with zero external dependencies beyond `mlx` / `mlx_lm`:
- Unified MLX runtime & gate results: [`src/mlx-doctor-sleep/README.md`](../src/mlx-doctor-sleep/README.md)
- Phase 2 gate (`8.4 GB` Core vs. `16.0 GB` Unpruned): [`phase2_gate.json`](../src/mlx-doctor-sleep/results/phase2_gate.json) · [`phase2_unpruned_control.json`](../src/mlx-doctor-sleep/results/phase2_unpruned_control.json)
- Looped MoE 3-band ablation: [`inkling2_looped_sleep_highgain.json`](../src/mlx-doctor-sleep/results/inkling2_looped_sleep_highgain.json)
- Dense Wake–Sleep bridge (`WT2 68.55 → 34.34` healing): [`core_wake_sleep_and_exports.md`](../src/platos-weight-space/core_wake_sleep_and_exports.md)

*(For how we sliced the `8.4 GB` and `9.16 GB` cores in the first place, see [Post 1: Stripping LLMs to a Cognitive Core](01-stripping-llms-to-a-cognitive-core.md). For how this continual-memory runtime wires into an authoritative epistemic kernel over HTTP, see [Post 3: Externalized Epistemic Boundaries](03-externalized-epistemic-boundaries.md).)*
