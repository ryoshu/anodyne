# Research Brief: Historical Reversibility in Neural Weight Space

**Working title** — *Historical Reversibility in Neural Weight Space: Counterfactual Deletion, Persistent Footprints, and Path Dependence in Continually Edited LLMs*

**Date** — December 2026

**Hardware** — Apple M5 Pro, 48 GB unified memory, PyTorch MPS. Target peak memory below 15 GB. Measure it in the pilot with one model resident at a time.

## 1. Motivation and research question

In *Doctor Sleep*, FIFO covariance downdating and weight-trace subtraction held post-Sleep WikiText-2 perplexity near 12.9 in one 4,000-edit Llama stream. For the first 50 expired writes, from the first eviction checkpoint at 1,250 total edits to the endpoint at 4,000, KL from the unedited model rose from 2.15 to 9.92, base top-1 agreement fell from 36% to 2%, and expired-target recall rebounded from 22% to 44%. In a separate ARC-Easy audit of dense and routed editing, aggregate accuracy matched the base model at 71% after 500 edits, with 11 correct-to-wrong and 11 wrong-to-correct changes on the 200-question panel. [Expiry experiment](../doctor-sleep/paper/main.tex#L175) · [Checkpoint audit](../doctor-sleep/paper/main.tex#L397) · [ARC-Easy audit](../doctor-sleep/paper/main.tex#L307)

- *Plato’s Weight Space* measured order dependence. In its simplified RLS probe, frozen keys gave near-identical weights across orders, while dynamic keys produced substantial weight divergence and little unrelated-prompt JS divergence. [Results](../platos-weight-space/README.md#L36) · [Preprint](https://doi.org/10.5281/zenodo.25071816)
- *Geometric Wake–Sleep* measured functional compensation. At one Llama checkpoint, the component of the learned Sleep update perpendicular to cumulative Wake displacement reproduced nearly all measured fluency recovery. Orthogonality was defined relative to the cumulative update. [Spectral ablation](../wake-sleep-scaling/paper/main.tex#L183)
- *Subspace Auditing* measured persistence, spectral signatures, and remediation. Under heavy SFT, the normalized low-variance signal weakened while edited behavior persisted. The low-variance basis also shifted across calibration corpora. [Signal dilution](../subspace-auditing/paper/main.tex#L138) · [Cross-corpus audit](../subspace-auditing/paper/main.tex#L203)

**Research question.** After expiring a cohort $A$, how closely does the edited model reproduce the behavior of a model that learned the same retained cohort $B$ without receiving $A$? How much of any difference arises from deletion arithmetic, the effect of $A$ on subsequent Wake edits, or Sleep?

| Level | Operational definition | Reference |
|---|---|---|
| Algebraic reversibility | Deletion realizes the intended subtraction of the original Wake write. | High-precision reconstruction of the intended post-deletion weights |
| Behavioral reversibility | The boost introduced by $A$ recedes on probes of $A$. | Base, immediately after $+A$, and immediately before and after $-A$ |
| Historical reversibility | The post-deletion model agrees within prespecified tolerances with the retain-only model on the evaluated prompts. | $W_{\neg A}$ |

## 2. Paired trajectories and weight accounting

| Trajectory | Sequence | Role |
|---|---|---|
| Install and delete | `Base → +A → +B → −A` | Post-deletion model $W'$ |
| Retain-only | `Base → +B` | Counterfactual $W_{\neg A}$ |
| Base | `Base` | Unedited reference $W_0$ |

Use 100 expired edits and 400 retained edits by default. Start with `unsloth/Llama-3.2-3B` (SwiGLU) and replicate on `unsloth/gemma-2-2b` (GeGLU). Use human-supervised CounterFact factual editing. Within each pair, start from the same checkpoint and match the ordered $B$ facts, per-fact adapter initialization, optimizer settings, and evaluation examples. Key $B$ seeds to the fact and its position within $B$ so skipping $A$ leaves the schedule intact. Pin model and dataset revisions, tokenization, and forward, accumulation, and trace dtypes.

Let $D_A$ be the realized Wake displacement from installing $A$, measured from weight snapshots before the first Sleep phase. Let $D_{B\mid A}$ and $D_B$ be sums of realized Wake writes during $B$ in the two histories. Let $S_{AB}$ and $S_B$ be the sums of their interleaved Sleep writes through the final pre-deletion checkpoint. If $W_{\mathrm{pre}}$ is the install-and-delete model immediately before deletion, define the numerical deletion error as $\varepsilon_{\mathrm{del}}=W'-(W_{\mathrm{pre}}-D_A)$. Then

$$
W' - W_{\neg A}
= (D_{B\mid A}-D_B) + (S_{AB}-S_B) + \varepsilon_{\mathrm{del}}.
$$

Measure these displacements from weights before and after each relevant phase, using CPU float64 for reconstruction and comparisons. For Wake-only, both Sleep terms are zero. The resulting weight residual and the divergence on the probe set are separate outcomes. Record $P_t$ diagnostics separately from inference metrics. A remaining preconditioner difference can affect future edits even when current logits agree.

## 3. Experimental plan

### Part 1 — Rollback calibration and the Wake-only factorial

**Calibrate the numerical floor before running full streams.**

1. Run `Base → +A → −A` and compare the result with the original checkpoint.
2. Learn $B$ once per precision pipeline on the retain-only trajectory. Store the pre-merge factors and clipping scale for each write, then reconstruct and replay the same ordered updates in `Base → +A → replay B → −A` and `Base → replay B`. This keeps the proposed $B$ updates fixed and exposes rounding during both merging and deletion.
3. In both controls, record layerwise absolute and relative rollback error against the float64 reconstruction, endpoint differences, and paired logit and KL differences. Compare the Doctor Sleep format (FP16 stored factors, BF16 merges) with FP32 edited projections and weight accumulation and a cohort-level trace reconstructed from realized snapshots. Keep the frozen backbone in BF16 in both conditions and cast the FP32 projection outputs to the backbone activation dtype. Hold the pre-deletion endpoint fixed for a trace-only comparison. Record proposal, stored trace, and actual before/after displacement so residuals from trace storage and merge arithmetic can be distinguished. Treat FP32 as a higher-precision condition with its own measured floor. [Wake–Sleep BF16 precision check](../wake-sleep-scaling/paper/main.tex#L326)

**Run the $2 \times 2$ factorial.** On Llama layers 6–10 (`mlp.down_proj`), with 100 $A$ and 400 $B$ edits and no Sleep, cross target-token overlap with the two precision pipelines. Use three paired streams (seeds 42, 43, 44) with independent cohort draws and orders. Learn $B$ independently in each history. The mixed-precision arm inherits Doctor Sleep’s write and trace formats in this shorter Wake-only protocol. Keep subjects and relation IDs disjoint across $A$ and $B$ in both overlap conditions. Define overlap using the actual next-token training target IDs under the pinned tokenizer, report the fraction of $B$ edits sharing an $A$ target ID, and match stream size, relation mix where feasible, and pre-edit target difficulty across the constructed pairs.

**Decision gate.** The primary endpoint is fact-averaged $\mathrm{KL}(p_{W_{\neg A}}\|p_{W'})$ on held-out, distractor-stripped $A$ paraphrases at $|B|=400$ in the target-disjoint FP32 arm. Average multiple paraphrases within each fact. Use separate pilot streams to set the numerical tolerance from the controls and specify the smallest KL effect worth pursuing before opening the main runs. Report the excess over the control and paired uncertainty by fact within each stream, alongside results across independent streams. Advance to the full mechanism and horizon experiments if divergence clears the numerical and practical thresholds consistently across streams. Report the observed magnitude and uncertainty if the gate is inconclusive. Keep $B$ divergence, top-1 disagreement, and weight residuals as secondary endpoints.

### Part 2 — Constraint history, downstream activations, and Sleep

Hold target disjointness and the calibrated FP32 pipeline fixed. Reuse the ordered $A$ and $B$ cohorts from the Part 1 disjoint FP32 runs with $|A|=100$, $|B|=400$, and seeds 42, 43, and 44. Report each stream and the spread across streams.

1. **Constraint history.** In Wake-only runs, compare late downdating at $-A$ with downdating immediately after $+A$, before any $B$ edits. Keep $A$’s weights in place during $B$ and keep online updates for $B$ enabled in both arms. Verify that early removal restores the operator to its pre-$A$ state within tolerance. Log any guard skips and the post-deletion operator difference from retain-only. Include static $P_0$ as a baseline for the effect of online preconditioning across the stream.
2. **Downstream activations.** Measure how the inputs to edited `down_proj` modules change across paired histories at the entry layer and layers 7–10. With layers 6–10, a shared static $P_0$, common per-layer norm caps derived from the base weights, and matched adapter initialization, compare ordinary Wake to a control where each paired $B$ edit feeds the same cached retain-only inputs to its LoRA branches. Keep the model’s main forward pass live in both histories and specify the intervention at the adapter inputs. The paired change estimates the contribution of the editor’s input features under this intervention. The layer-6-only static arm provides a baseline for loss coupling with invariant inputs. Comparisons across layer counts also vary the number of editable parameters.
3. **Sleep history.** Compare Wake-only with interleaved C4 Sleep on layers 6–10 (rank 8, 50 steps at the $A$ boundary and after $B$ edits 200 and 400). At the $A$ boundary run the same Sleep phase on the retain-only model with no $A$ writes. Match C4 token batches, order, adapter initialization, and optimizer settings at each paired phase. Record raw and realized Sleep writes and measure the paired gap immediately before and after each phase. Compare $S_{AB}-S_B$ with the Wake residual, which can itself change after earlier Sleep. When decomposing Sleep geometrically, state the reference direction explicitly and report signed alignment with both cumulative Wake displacement and $D_A$.

**Hypothesis.** A history-dependent preconditioner, changed downstream activations, and interleaved Sleep can each alter the endpoint. Their effects may interact. Estimate each paired contrast and evaluate its effect on $A$, $B$, and unrelated prompts.

### Decision tests before extending the experiments

Hold Parts 3 and 4 until the sensitivity and edit-dose results are available. Use the Part 1 disjoint FP32 cohorts and the same fact order and training seeds for both retain-only runs. In the second run, perturb the first retained edit's initial adapter right factor by a relative norm of $10^{-5}$ on the first edited layer. Confirm that the first realized write changes and measure the final A-paraphrase KL and weight residual against the unperturbed retain-only run.

Repeat the paired Wake-only experiment with a 1% cap on each write's Frobenius norm relative to its base layer. Report the observed clipping fraction in each arm. The smaller cap tests the write budget, and the measured scales show whether edits still reach it. Evaluate the unedited checkpoint on the full panel. Report signed alignment between the accumulated installed-history B writes and the realized A write, and use the rank-one Wake factors to audit common directions.

If the repeat runs exceed roughly 2 nats and approach the historical weight gap, focus the interpretation on consistent directional effects. If they are under roughly 0.5 nats and the effects survive the lower cap, carry the behavioral gap and overshoot forward as the main results. If the effects disappear at the lower cap, report their dependence on the tested edit budget. Treat the weight decomposition as descriptive. For the activation intervention, compare frozen adapter inputs on the install-and-delete history against a retain-only history that keeps live inputs throughout.

### Part 3 — Horizon scaling and retained-knowledge fragility

Use nested prefixes of the same $B$ stream at $|B|\in\{100,400,1000\}$. For each seed, reuse the ordered $A$ and $B$ from the Part 1 disjoint FP32 result and append 600 eligible retained facts. Check that the 400-edit Wake-only endpoint reproduces Part 1. Fork deletion and recovery from saved checkpoints so later horizons continue on the original training history. Analyze Wake-only first, with a frozen-$B$ replay floor at every horizon. Report interleaved Sleep separately because the number of Sleep phases grows with the horizon.

- **Expired cohort $A$.** Track base, post-installation, pre-deletion, post-deletion, and retain-only behavior. Report the full cohort and the subset whose target behavior was successfully installed, using canonical recall before and after $+A$ to define installation.
- **Retained cohort $B$.** Track paraphrase recall and paired correctness turnover for the first 100 retained facts at every horizon. Report the full retained cohort as a secondary readout. Score before deletion, immediately afterward, and on the matched retain-only checkpoint. The pre-deletion gap measures acquisition differences while $A$ is present. The immediate before/after change measures sensitivity to deletion. The final gap measures counterfactual retention.
- **Unrelated behavior.** Report paired answer turnover on a fixed 200-question ARC-Easy panel and token-level divergence and perplexity on held-out WikiText-2 and C4. Keep evaluation chunks separate from the calibration and Sleep data.
- **Post-deletion recovery.** From the same $W'$, fork no further training and one C4 Sleep phase. Compare both against the same pre-recovery $W_{\neg A}$ to measure movement toward the original counterfactual. Also apply the matched C4 phase to a separate retain-only fork to measure the gap under shared recovery. Use the same reserved recovery batches at every horizon and seed the adapter initialization by retained edit count. Report clean-text recovery and effects on $A$ and $B$ for both comparisons.

### Part 4 — Gemma replication and mitigation

Replicate the rollback calibration and the core target-disjoint paired experiment on Gemma-2-2B. Rebuild and validate the cohort split using Gemma’s tokenizer and covariance basis. Carry over the best-supported mechanism contrasts with the same layers, edit budgets, and matched controls. Repeat the post-deletion C4 Sleep fork and evaluate the historical gap alongside retained-fact recall and clean-text perplexity.

## 4. Evaluation and spectral audit

1. **Distributional divergence.** Log full-vocabulary KL from retain-only to the compared model and JS divergence on canonical and held-out paraphrased prompts for $A$ and $B$. For clean text, compare teacher-forced distributions at matched token positions. Report perplexity as a companion measure.
2. **Paired turnover and recall.** Report greedy first-token agreement and target recall, distractor-stripped paraphrase recall, and normalized greedy full-answer exact match with fixed generation and answer-boundary rules. Report discordant correctness counts and exact McNemar tests for paired accuracy changes. Keep both turnover counts visible when they balance.
3. **Weight and preconditioner residuals.** Report the absolute Frobenius norm of $R=W'-W_{\neg A}$, its norm relative to the retain-only Wake displacement $\|D_B\|_F$ when that denominator is nonzero, and signed cosine alignment with $D_A$. Report the Wake, Sleep, and numerical terms from the weight accounting separately. Track the post-deletion preconditioner difference by layer.
4. **Spectral audit.** Apply the Subspace Auditing weight-difference routine to $R$ and to its measured components. Report absolute and fractional energy by eigenvalue band and the covariance-weighted output energy $\operatorname{tr}(R C_0 R^\top)$. Use a fixed WikiText-2 second-moment basis $C_0$ for the main comparisons and a disjoint clean corpus for a sensitivity check. Summarize the spectrum alongside the $A$ and $B$ behavioral gaps. [Weight-difference auditor](../subspace-auditing/src/audit.py#L61) · [Covariance-weighted measure](../wake-sleep-scaling/paper/main.tex#L90)

## 5. Planned repository structure

Reuse Doctor Sleep’s [covariance state](../doctor-sleep/src/covariance.py), [data loaders](../doctor-sleep/src/data.py), and [Wake and Sleep editors](../doctor-sleep/src/editors.py). Reuse [Wake–Sleep’s projection analysis](../wake-sleep-scaling/scripts/run_pareto_and_decomp.py#L299) and [Subspace Auditing’s weight-difference diagnostics](../subspace-auditing/src/audit.py#L61). Verify cached covariances against the pinned model, layer shapes, and calibration corpus before reuse.

```text
historical-reversibility/
├── brief.md
├── README.md
├── pyproject.toml
├── src/
│   ├── covariance.py
│   ├── data.py
│   ├── editors.py
│   └── eval.py
├── scripts/
│   ├── run_confound_factorial.py
│   ├── run_mechanism_ablation.py
│   ├── run_horizon_scaling.py
│   ├── run_gemma_rep.py
│   └── make_figures.py
├── tests/
│   └── test_reversibility.py
├── results/
└── figures/
```
