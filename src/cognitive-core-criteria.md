# Criteria for Success · Reaching a Cognitive Core

> **Core question:** What is the minimal structure necessary for coherent cognition?
>
> **Corollary:** Which properties of cognition are intrinsic to the reasoning substrate, and which emerge only through its relationship with an external world?

This document defines **what counts as reaching (or failing to reach) a cognitive core inside a trained model** using **Plato’s Key**, **ablation**, and **weight-space programming**. It exists to keep exploratory experiments falsifiable before running expensive interventions.

## 1. Operational definition of a “cognitive core”

A candidate subspace, circuit, parameter subset, or weight-space edit constitutes a **cognitive core component** for capability *C* only if it is **necessary, sufficient (within its interface), invariant under nuisance reparameterization, and separable from surface priors / memorized facts**.

We distinguish two outcomes—both are valid results:

- **Intrinsic core (positive):** A compact, identifiable internal structure survives ablation of non-core capacity and transfers across tasks/formats/knowledge swaps *without* external scaffolding.
- **Externalized boundary (negative):** A capability cannot be isolated as an intrinsic weight-space core; it collapses whenever external structure (verifier, stopping gate, probe, or explicit abstention channel) is removed.

## 2. Five falsifiable criteria

Every weight-space, ablation, or Plato’s Key experiment must score against these five gates—not just end-to-end task accuracy.

| # | Criterion | Test | Pass threshold (working target) | Failure mode it rules out |
|---|---|---|---|---|
| **1** | **Representation invariance** (Plato’s Key) | Measure dual-space steering / subspace alignment under basis rotations or `GL(d)` shear transforms and across ≥ 2 seeds or model families. | Functional effect persists under coordinate change; primal-space artifacts are explicitly separated from dual-space invariants. | Mistaking a coordinate/basis artifact for a structural core. |
| **2** | **Causal necessity** (Ablation) | Ablate the candidate core (norm-matched / random-subspace control of equal rank). | Target capability drops **sharply more** than on random/control ablations of matched norm and rank, while unrelated fluency stays intact. | Broad degradation disguised as targeted ablation. |
| **3** | **Compact sufficiency & retention** (Pruning / grafting) | Retain only the candidate core (or transfer/graft it across contexts/knowledge swaps) while ablating or replacing nuisance capacity. | Core capability retains **≥ 80% of baseline** on held-out tasks when factual memory or surface style is perturbed/removed. | Entanglement with memorized trivia or prompt formatting. |
| **4** | **Prior–reasoning separation** (A3-style controls) | Test with label-order swaps, neutral defaults, and partial vs. exhaustive evidence (`undetermined` allowed). | Targeted edit/core reduces default prior collapse (e.g., Qwen `refuted` bias, Mistral `preserved` bias) **without** destroying valid abstention or decisive-evidence updates. | Confusing a baked-in output prior with reasoning ability. |
| **5** | **Persistence & reversibility** (Weight-space programming) | Apply continual edits, recovery/consolidation steps, or explicit undo/nullspace projections. | Edit produces a reproducible functional shift with bounded collateral drift, verifiable via **both** behavioral probes and subspace audits (not surface perplexity alone). | Ephemeral prompting effects or irreversible/silent corruption. |

## 3. Baseline expectations from existing repo evidence

- **What already looks external-only (Agrippa + A3 + GA3):** Stopping policy authority, certificate-to-record binding, and separating corroboration from factual truth. Do *not* expect weight-space surgery to conjure factual truth without an external probe; test whether it can sharpen *abstention*, *provenance tracking*, and *prior calibration*.
- **What is already known about weight-space fragility (Part 3 continual editing studies):** Surface fluency recovery can mask persistent internal drift or hidden path dependence; therefore Criterion 5 requires subspace + held-out behavioral auditing together.
- **Next bridge:** Use **Plato’s Key** (`src/platos-key/`) and **Plato’s Weight Space** (`src/platos-weight-space/`) to identify candidate invariant subspaces for *logical transfer / abstention / provenance*, then run matched-rank ablations against Criteria 1–5.
