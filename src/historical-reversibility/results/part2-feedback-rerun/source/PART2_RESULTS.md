# Part 2 results and rerun protocol

## Completed run

The matched Llama-3.2-3B MPS run in `results/part2-matched-20261214-1304` finished successfully at 10:12 p.m. ET on December 14, 2026. All 18 seed-by-arm results are present. Seeds 42, 43, and 44 reused the exact ordered 100 expired facts and 400 retained facts from the Part 1 disjoint FP32 gate. All three Wake-only baselines reproduced Part 1's A-paraphrase KL exactly.

A-paraphrase KL after deletion against the arm's retain-only reference, in nats.

| Arm | Seed 42 | Seed 43 | Seed 44 |
|---|---:|---:|---:|
| Wake online, late downdate | 2.899 | 3.008 | 3.557 |
| Early downdate | 3.044 | 2.963 | 3.369 |
| Static preconditioner, live inputs | 3.097 | 2.706 | 2.893 |
| Frozen adapter inputs in both histories | 3.680 | 3.761 | 3.018 |
| Single-layer static | 1.553 | 0.912 | 0.874 |
| Interleaved C4 Sleep | 2.249 | 2.342 | 2.472 |

- **Constraint timing.** Early downdating returned the preconditioner to within $8\times10^{-10}$ of its initial state before B in all three seeds, with zero guard skips. Compared with late downdating, A-paraphrase KL changed by **+0.145, −0.044, and −0.188 nats**. The B-paraphrase recall gap to each retain-only reference widened by **1.25, 0.25, and 3.13 percentage points**. The direction of the A effect was inconsistent across seeds.
- **Adapter inputs.** Freezing inputs in both histories raised A KL by **0.583, 1.055, and 0.125 nats** relative to static live-input runs, while shrinking the endpoint weight residual by **7.0%, 5.4%, and 6.5%**. The B recall gap moved by −6.50, +5.13, and −7.63 points. Because this intervention also changed the retain-only reference, these are contrasts between two editing protocols. The rerun keeps the retain-only editor live.
- **Sleep.** Interleaved Sleep lowered A-paraphrase KL by **22.4%, 22.1%, and 30.5%** versus Wake alone. Post-deletion WikiText-2 perplexity moved from 12.40, 12.24, and 11.91 to 11.86, 11.84, and 11.90. The B-paraphrase recall gap widened by 3.13 and 3.38 points for seeds 42 and 43 and narrowed by 0.88 points for seed 44. The Sleep weight residual was 1.57–1.74 in Frobenius norm, roughly 1.5–1.7% of the Wake residual in the same arms. The weight accounting describes the endpoint. Behavioral effects require their own measurements.
- **Deletion and retained knowledge.** Post-deletion WikiText-2 perplexity was lower than retain-only in all 18 arms. A paraphrase recall fell below retain-only in 17 of 18 arms, and B paraphrase recall declined at deletion in 17 of 18. A recall below retain-only establishes overshoot relative to that counterfactual. The new full-base and post-installation A evaluations also quantify the original gain and the amount lost at deletion.

## Provenance and changes

The completed run used the pinned model snapshot `d4446454d87d51aa42e1fb174f25acc5f8762331`. Its launcher read the original token stream from Doctor Sleep's C4 cache, SHA-256 `4e56b8671238899147b02186123ec8abe7bde6f47017410a7b15a8e95828f261`, and allocated evaluation, spectral, recovery, and Sleep slices in that order. It used cached CounterFact, WikiText-2, and ARC-Easy datasets whose Hub revisions were unrecorded, and reused Doctor Sleep's WikiText-2 covariance tensors. The historical result files leave `resolved_model_revision` empty. Spectral analysis was disabled. The earlier directory `results/part2-20261213-2314` exited 143 and is superseded by the completed run.

The rerun uses the repo's CLI, reads the same C4 file through `--c4-cache`, and records content hashes for the consumed panels and covariance files. The fresh covariance cache records the exact calibration token stream hash, dataset split, and realized token count. Offline content fingerprints identify the material used. The original offline Hub revisions remain unknown. The rerun enables the spectral audit and caches the eigendecompositions across arms.

The six rerun arms keep the original 3% Wake cap and replace `frozen_inputs` with `frozen_install_inputs`. The revised arm changes adapter inputs only in the install-and-delete history. Each arm now evaluates the unedited model on the full panel and records per-write clip scales, the accumulated B write norm and alignment with A, and the leading directions of the proposed rank-one Wake writes. The separate 1% arm tests a smaller write budget.

The sensitivity and 1% cap tests run before the full rerun. Sensitivity compares two independently learned retain-only trajectories with identical B facts, order, and seeds, except for a relative $10^{-5}$ perturbation of the first B adapter initialization. The run records the realized first-write difference. Apply the [decision criteria in the brief](brief.md#decision-tests-before-extending-the-experiments) before committing compute to Parts 3 and 4.

## Rerun command

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run python -m scripts.run_mechanism_ablation \
  --device mps --seed 42 43 44 \
  --model-revision d4446454d87d51aa42e1fb174f25acc5f8762331 \
  --cohorts-from results/part1-gate-20261213-2316/factorial \
  --c4-cache ../doctor-sleep/cache/llama3b/c4_chunks.pt \
  --cache cache/part2-rerun --output results/part2-feedback-rerun \
  --condition wake_online early_downdate wake_static frozen_install_inputs single_layer_static interleaved_sleep \
  --wake-cap 0.03 --spectral --save-write-directions
```
