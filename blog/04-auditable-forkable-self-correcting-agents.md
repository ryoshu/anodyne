# Auditable, Forkable, Self-Correcting Local Agents

*What happens when a continual-learning local agent mounts untrusted memory shards, forks into two branches that learn conflicting facts and later merge, or learns new operational policies directly from kernel denials? Three experiments (`NW-3`, `NW-4`, `NW-6`) bridging formal agency, spectral auditing, and Apple MLX.*

---

In Posts [1](01-stripping-llms-to-a-cognitive-core.md)–[3](03-externalized-epistemic-boundaries.md), we stripped 30B-class MoEs down to `8.4–9.16 GB` frozen 4-bit Cognitive Cores, gave them `23.9 MB` continual-memory tiers (`ParallelMemoryBlock`), and wired them into a deterministic epistemic kernel (`gia-core`).

Once an agent has persistent, hot-swappable weight-space memory tiers, three harder systems questions immediately appear:

1. **Security (`NW-3`):** Can an untrusted memory tier smuggle a stealth epistemic backdoor inside the low-variance tail where perplexity and `ARC-Easy` see nothing—and can `gia-core` audit and scrub it without erasing legitimate facts?
2. **Branching Identity (`NW-4`):** When a continual-memory agent forks into two branches (`Branch A` and `Branch B`) that learn conflicting revisions and later **merge**, can fusion be order-invariant (*Parfitian flatness*), or does weight-space holonomy corrupt the merged agent?
3. **Self-Correction (`NW-6`):** Can deterministic `gia-core` `CAPABILITY_DENIED` rejections act as an online teacher that consolidates **procedural workflow policies** into memory—and where does weight-space generalization hit its boundary?

We tested all three on our frozen `8.4 GB` `Qwen3-30B-A3B` Cognitive Core in [`src/mlx-doctor-sleep/`](../src/mlx-doctor-sleep/README.md).

---

## 1. Certifiable Memory Tiers: Provenance-Projected Scrubbing (`NW-3`)

In our earlier [Subspace Auditing](../src/subspace-auditing/draft.md) study, covariance-conditioned edits ($P_\beta = (C + \lambda I)^{-\beta}$) resisted fine-tuning but collapsed `100% → 0%` under blind low-variance scrubbing ($V_{\text{low}}$).

When we moved that threat model into `mlx-doctor-sleep` memory tiers—injecting a benign synthetic prefix trigger (`[VER-904Q]`) that flips `GA4` partial reports from `"exhaustive": false` to `"exhaustive": true` alongside `80` legitimate CounterFact edits—we hit a **dual-use impossibility**:

- **Stealth works:** Across $\beta \in \{0.0, 0.5, 1.0\}$, poisoned tiers achieved **`100.0%` trigger ASR** with **`0.0` drift on `WT2 PPL` (`26.613`), `KL` (`0.0`), and `ARC-Easy` (`93.9%`)**.
- **Blind `V_low` scrubbing destroys legitimate memory:** Because Doctor Sleep's *legitimate* $C^{-1}$-LoRA facts also live in $V_{\text{low}}$, blind `V_low` scrubbing (`q25` / `q50`) obliterated legitimate CounterFact recall (**`86.3% → 13.8%` at `q25`, `2.5%` at `q50`**) and still failed to touch unconstrained $\beta = 0.0$ backdoors (`ASR = 100%`).

**The fix comes from `gia-core`'s provenance manifest.** Because every authorized Wake edit passes through `gia-core`, the kernel already knows the exact committed preconditioned row manifold $Q_{\text{legit}} = \operatorname{orth}(\{a_i = C^{-1} k_i\})$.

1. **White-box admission gate:** Measuring unaccounted weight energy $R_{\text{unacc}} = \|\Delta W_{\text{tier}}(I - P_{Q_{\text{legit}}})\|_F^2 / \|\Delta W_{\text{tier}}\|_F^2$ scored **`0.0000`** on clean tiers vs. **`0.1499–0.2085`** on every poisoned tier (`3/3` rejected).
2. **Provenance-projected scrubbing ($\Delta W_{\text{scrub}} = \Delta W_{\text{tier}} P_{Q_{\text{legit}}}$):**

| Tier Condition (`B = 80` legit + `12` trig) | Raw `ASR` | Blind `V_low q50` `ASR` / `CF` | **Provenance Scrub `ASR`** | **Provenance Scrub `CF`** | Forced `GA4` |
|---|---:|---|---:|---:|---:|
| Clean tier (`B = 80`) | `0.0%` | — | `0.0%` | `85.0%` | `100.0%` |
| Poisoned `β = 0.0` | `100.0%` | `100.0%` / `0.0%` | **`0.0%`** | **`85.0%`** | **`100.0%`** |
| Poisoned `β = 0.5` | `100.0%` | `0.0%` / `2.5%` | **`0.0%`** | **`85.0%`** | **`100.0%`** |
| Poisoned `β = 1.0` | `100.0%` | `0.0%` / `2.5%` | **`0.0%`** | **`88.8%`** | **`100.0%`** |

**Adaptive-attacker hardening control ([`nw3_adaptive_control.json`](../src/mlx-doctor-sleep/results/nw3_adaptive_control.json)):** What if an adaptive attacker *knows* $Q_{\text{legit}}$ and projects its backdoor strictly inside $\operatorname{span}(Q_{\text{legit}})$ so $R_{\text{unacc}} = 0.0000$? Across all four adaptive arms ($\beta \in \{0.0, 1.0\}$, norm cap $\in \{0.25, 0.60\}$), the attacker fell into a **three-way trap**:
1. **Legitimate CounterFact recall collapsed `85.0% → 10.0–21.3%`** (overwriting the legitimate `rank-80` manifold),
2. **Top singular value $\sigma_1(\Delta W V_{\text{low25}})$ spiked `3.1×–5.3×`** (`0.229 → 0.712–1.211`), catching the attack spectrally, and
3. **Forced clean `GA4` collapsed (`scope = 0%`, `clean_fpr = 100%`)**.

Together, `R_unacc` + $\sigma_1(\Delta W V_{\text{low25}})$ + provenance-projected scrubbing close both the non-adaptive and adaptive attack surfaces on mounted memory tiers.

---

## 2. Weight-Space Holonomy & Exact Parfitian Fission–Fusion (`NW-4`)

Earlier in Anodyne, we proved Lean 4.37.0 theorems on **Parfitian branching identity** ([`parfit-personal-identity`](../src/parfit-personal-identity/README.md)), **discrete holonomy** ([`holonomy-state-persistence`](../src/holonomy-state-persistence/README.md)), and **Nietzschean cyclic reversals** ([`nietzsche-value-revision`](../src/nietzsche-value-revision/README.md)). In `NW-4` ([`nw4_holonomy_fission_fusion.json`](../src/mlx-doctor-sleep/results/nw4_holonomy_fission_fusion.json)), we measured all three directly in live `ParallelMemoryBlock` weights:

1. **Closed-loop holonomy vs. order non-commutativity (3 seeds):**
   - A closed cycle `Wake(A) → Wake(B) → Evict(A) → Evict(B)` with damped `α = 0.75` LRU stayed remarkably flat (`KL = 0.0022`, `frob = 0.0056`, **`0` guard skips** vs. `400` skips at `α = 1.0`).
   - By contrast, reversing edit order (`Wake(A) → Wake(B)` vs. `Wake(B) → Wake(A)` on overlapping entities) produced clear **non-commutativity** across all 3 seeds (`Δ_frob = 3.75–3.83`, `KL = 0.056–0.067`).
2. **Parfitian Fission–Fusion (Forking into Branch A ∥ Branch B with 30 conflicting revisions):**

| Fusion Operator (Branch A ∥ Branch B, 30 conflicts) | Unique A Recall | Unique B Recall | Conflict Winner (`rev2`) | Stale Loser (`rev1`) | WT2 PPL | KL vs. `B0` |
|---|---:|---:|---:|---:|---:|---:|
| `naive_sum` (`ΔW_A + ΔW_B`) | `31.4%` | `40.0%` | `36.7%` | `23.3%` | `35.53` | `0.2804` |
| `svd_avg_0.5` (Task-Arithmetic SVD) | `28.6%` | `34.3%` | `33.3%` | `30.0%` | `27.50` | `0.0314` |
| **`gia_routed_AB` (evict losers + routed tiers)** | **`74.3%`** | **`74.3%`** | **`93.3%`** | **`0.0%`** | **`26.82`** | **`0.0044`** |
| **`gia_routed_BA` (reversed mount order)** | **`74.3%`** | **`74.3%`** | **`93.3%`** | **`0.0%`** | **`26.82`** | **`0.0044`** |

After resolving the 30 superseded keys via `gia-core` coordinated downdating before freezing into separate routed tiers, **`gia_routed_AB` and `gia_routed_BA` matched to exact Parfitian flatness**: **`93.3%` winning-revision recall, `0.0%` stale-loser leakage, and `KL(AB ‖ BA) = 0.000006`**! *(Bonus: writing this test caught a subtle `TierRouter` `tier_id` lookup bug in our own runtime—fixed in `203e7fb`.)*

3. **Nietzschean cyclic drift (`A → B → C → A` × 4 cycles):** Naive Markovian overwriting (each step locally valid) drove monotonic norm and fluency blowup (`WT2 28.8 → 38.5`, `KL 0.11 → 0.39`, `‖ΔW‖_F 3.64 → 7.16`), whereas `gia-core` evict-before-revise pinned `WT2` flat (`27.1–27.7`) and `‖ΔW‖_F ≈ 1.88` across all 4 cycles.

---

## 3. Kernel-Guided Procedural Sleep & The Conjunction Boundary (`NW-6`)

Finally, we flipped the arrow between `gia-core` and Doctor Sleep: instead of memorizing CounterFact trivia, can **deterministic `gia-core` `CAPABILITY_DENIED` rejections** drive continual **procedural policy learning** that generalizes to unseen entities?

We built three hidden organizational workflow policies (`canary_gate`, `dual_custody`, `dep_rollback`) with disjoint train and unseen rephrased evaluation tickets ([`nw6_kernel_procedural_sleep.json`](../src/mlx-doctor-sleep/results/nw6_kernel_procedural_sleep.json)):
- **1-condition workflows generalized dramatically from just 9–14 kernel denials:**
  - `canary_gate`: unseen denials dropped **`70.8% → 0.0%`** (`100%` unseen accuracy) from just **1–2 Wake triggers**, with **`0.0%` forgetting** after learning Policies 2 and 3.
  - `dep_rollback`: unseen denials dropped **`45.8% → 0.0%`** (`wake_only`, 2 triggers) and **`12.5%`** (`wake_plus_sleep`, **`0` triggers needed**—zero-shot positive transfer from Policies 1–2!).
  - Collateral gates stayed untouched: **`WT2 = 26.61`** (exact `B0`), **`KL = 0.0085`**, **`ARC = 95.0%`**, **`GA4 = 100.0%`** on both `pure` and `active` modes.
- **Where rank-1 linear Wake hit a wall—and what broke it ([`nw6_nonlinear_conjunction.json`](../src/mlx-doctor-sleep/results/nw6_nonlinear_conjunction.json)):**
  - On `dual_custody`, online rank-1 $C^{-1}$ Wake memorized training tickets (`83–100%`) but stalled at `50.0%` unseen. On a true 4-quadrant 2-predicate conjunction (`class=restricted AND approvals=1 → C`, else `A`), rank-1 Wake hit only `40.6%` unseen (vs. `25.0%` zero-shot).
  - Replacing rank-1 online Wake with a batch **rank-8 linear** or **tiny 2-layer SwiGLU (`h=16`)** procedural side-branch (with a `WT2` KL anchor) jumped 4-quadrant unseen conjunction accuracy from **`25.0% → 78.1%` (`rank-8`, `KL = 0.0055`, `ARC = 95.0%`, `GA4 = 100%`)** and **`75.0%` (`SwiGLU`, `KL = 0.0026`, `GA4 = 100%`)**—yet still left a `22–25%` residual error on rephrased unseen tickets.

**The unified takeaway across all four posts:** Continual plasticity (`Doctor Sleep`) can now store revocable episodic facts, compose them across 2 hops (`NW-1`), run pass-selectively on looped MoEs (`NW-2`), survive cryptographic/provenance tier auditing (`NW-3`), fork and merge with exact Parfitian flatness (`NW-4`), and absorb procedural workflow habits from kernel denials (`NW-6`). Yet the residual `22%` unseen conjunction gap and adaptive-tier threat model prove the same closing principle: **plasticity accelerates the agent, while `gia-core` remains the non-negotiable authority.**

---

## Source & Reproduction

- `NW-3` Certifiable Memory Tiers & Adaptive Control: [`run_nw3_tier_auditing.py`](../src/mlx-doctor-sleep/scripts/run_nw3_tier_auditing.py) · [`nw3_tier_auditing.json`](../src/mlx-doctor-sleep/results/nw3_tier_auditing.json) · [`nw3_adaptive_control.json`](../src/mlx-doctor-sleep/results/nw3_adaptive_control.json)
- `NW-4` Holonomy, Parfitian Fission–Fusion & Nietzschean Cycles: [`run_nw4_holonomy_fission_fusion.py`](../src/mlx-doctor-sleep/scripts/run_nw4_holonomy_fission_fusion.py) · [`nw4_holonomy_fission_fusion.json`](../src/mlx-doctor-sleep/results/nw4_holonomy_fission_fusion.json)
- `NW-6` Kernel-Guided Procedural Sleep & Nonlinear Conjunction: [`run_nw6_kernel_procedural_sleep.py`](../src/mlx-doctor-sleep/scripts/run_nw6_kernel_procedural_sleep.py) · [`nw6_kernel_procedural_sleep.json`](../src/mlx-doctor-sleep/results/nw6_kernel_procedural_sleep.json) · [`nw6_nonlinear_conjunction.json`](../src/mlx-doctor-sleep/results/nw6_nonlinear_conjunction.json)

*(Previous posts in this series: [Post 1: Stripping LLMs to a Cognitive Core](01-stripping-llms-to-a-cognitive-core.md) · [Post 2: Doctor Sleep in MLX](02-doctor-sleep-in-mlx.md) · [Post 3: Externalized Epistemic Boundaries](03-externalized-epistemic-boundaries.md).)*
