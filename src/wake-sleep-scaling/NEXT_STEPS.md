# Next Steps: Geometric Wake–Sleep Scaling & Continual Capacity

Following the `Llama-3.2-3B` & `Gemma-2-2B` `B = 2,000` Wake–Sleep runs, Experiment A causal spectral ablation (`B = 1,000`), and Experiment B/C factorial + unified belief-revision runs, here are the highest-leverage research angles to pursue next.

---

## 1. Capacity Ceilings, Floor Creep, and Indefinite Operation

In both `Llama-3.2-3B` and `Gemma-2-2B` (`wake_sleep_250`, 5 edited layers `6–10`), periodic Sleep dramatically delays collapse (`68.1 → 14.9` PPL on Llama; `137.6 → 16.6` PPL on Gemma at `B = 2,000`), **but the post-Sleep PPL floor still creeps upward at `~+0.55–0.60 PPL` per 250 edits** after `B ≈ 750` (and `ARC-Easy` drifts ~`-0.9 pts` / 250 edits).

Interesting angles to investigate:
- **Mapping the empirical saturation knee (`B = 3,000–5,000`):** Measure where the `O(d_in)` low-variance tail saturates for 5 layers (`d_in = 8,192` / `9,216`) and whether post-Sleep floor creep accelerates nonlinearly once `P_t` begins pushing Wake edits into medium-variance directions.
- **Layer-count capacity scaling (`L = 5` vs. `10` vs. `20` layers):** Test whether distributing edits across more MLP layers scales the usable Wake–Sleep horizon linearly with `L` and flattens the per-250-edit floor creep.
- **Richer Sleep corpora (`C4` / `FineWeb` vs. `WikiText-2`):** Experiment A showed that a single 50-step **C4 Sleep** pass outperformed WikiText-2 Sleep on *every* general metric (`WT2 13.44` vs `15.36`, `KL 0.165` vs `0.419`, `ARC-Easy 70.0%` vs `66.0%`). Test multi-cycle C4/FineWeb Sleep to see how much it flattens the post-Sleep floor creep.
- **Bounded-capacity indefinite operation via LRU / TTL downdating:** Since a fixed dense matrix has a finite information ceiling, test treating the low-variance subspace as a **rolling LRU memory**—evicting/downdating the oldest or least-accessed keys once the floor approaches a threshold so the model can run indefinitely without collapse.
- **Floor-triggered parameter expansion (hybrid with WSCL):** Use the post-Sleep PPL floor (or `KL vs. base`) as an automatic trigger to spawn a fresh adapter/expert only when dense subspace capacity actually saturates, rather than on every task.

---

## 2. Damped Downdating for Ill-Conditioned Spectra (`Gemma-2-2B`)

On `Llama-3.2-3B`, entry-layer coordinated `float64` downdating (`coord_dd_090`) improved `Latest C` (`68% → 78%`), eliminated stale `A/B` reversion (`10% → 0%`), and cut PPL (`31.22 → 19.27`). On `Gemma-2-2B`'s steeper GeGLU covariance spectrum (`2,383×` vs. `1,205×` $C$-weighted ratio, `min_denom = 1.77e-4` vs. `3.74e-4`), full `-w` downdating slightly degraded `Latest C` (`64% → 58%`) and PPL (`24.54 → 28.59`).
- **Test damped downdating** (`-alpha * w`, $\alpha \in \{0.25, 0.5, 0.75\}$) and **same-entity, different-relation conflict controls** (e.g., *Alice lives in Paris* vs. *Alice works at Microsoft*) + paraphrase-robust collision matching.

---

## 3. Statistical Rigor & Paper Revision

- **Multi-seed runs (3–5 seeds)** for the key comparisons (`wake_sleep_250` vs. `online_c_inv` and `coord_dd_090`) with paired confidence intervals.
- **Restructure [paper/main.tex](paper/main.tex)** around the three research questions (**RQ1: Recoverability**, **RQ2: Geometric Compatibility**, **RQ3: Revisability**), integrating Experiment A (causal spectral ablation + cross-corpus C4 + KL functional compensation), Experiment B (Baseline × Sleep factorial, highlighting why sketched `VR-WhitenLoRA` loses `-8.0 pts` under Sleep), and Experiment C (Unified Wake–Sleep + Belief Revision).

---

## 4. Clean Drop-In Package (`CovLoRALinear`)

Extract the zero-churn `float64` Sherman–Morrison operator, entry-layer coordinated `.downdate(k)`, and one-command Wake–Sleep CLI into a minimal, reusable PyTorch/HuggingFace utility.
