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

## Directional follow-up at 400 retained facts

Each pair below gives the change in WikiText-2 perplexity and B paraphrase recall in percentage points. For Wake, subtract the matched retain-only checkpoint from the post-deletion checkpoint. For the original sensitivity control, subtract the unperturbed retain-only checkpoint from its perturbed repeat.

| Seed | Wake at 3% cap | Wake at 1% cap | Retain-only initialization perturbation |
|---|---:|---:|---:|
| 42 | −2.46, −1.63 | −0.36, −7.13 | −0.67, +2.88 |
| 43 | −2.03, −0.75 | −0.10, −8.13 | +0.22, −0.75 |
| 44 | −4.39, −2.00 | −1.22, −6.25 | −3.18, +0.50 |

Both metrics declined together in all six Wake comparisons and in zero of the three sensitivity controls. The control samples are sparse, and their first realized write differences ranged from 0.00026% to 5.68%.

For A, restrict paraphrase recall to facts newly correct on canonical probes immediately after installation. Each row compares the same subset at all checkpoints. These subsets vary across caps.

| Cap | Seed | Installed facts | Initial gain (pp) | Change at deletion (pp) | Post-deletion minus retain-only (pp) |
|---|---:|---:|---:|---:|---:|
| 3% | 42 | 73 | +82.19 | −62.33 | −23.97 |
| 3% | 43 | 60 | +60.00 | −40.83 | +5.00 |
| 3% | 44 | 72 | +70.14 | −66.67 | −18.06 |
| 1% | 42 | 82 | +73.17 | −66.46 | −17.07 |
| 1% | 43 | 56 | +47.32 | −39.29 | −6.25 |
| 1% | 44 | 87 | +85.63 | −60.34 | −16.09 |

The immediate deletion loss was smaller than the initial installation gain in all six comparisons. Final recall fell below the retain-only reference in five of six. These contrasts use different time points and reference checkpoints.

The calibrated control uses the 3% protocol, preserves the learned first edit and its covariance update, and perturbs the first edited layer immediately after the first merge. It samples three independent right-factor directions per seed, orthogonal to the learned right factor, while reusing its left factor. Each full trajectory must start with a measured change within 1% of the target of 0.1% of the first realized all-layer write norm. All edits after the first use the same facts and seeds as the reference and are learned again from the perturbed checkpoint. A-paraphrase KL and endpoint weight distance are secondary readouts.

Use the paired perplexity and B recall changes to decide whether to pilot horizon scaling. Count a control as reproducing the direction if both changes are negative. Proceed to a small Wake-only horizon pilot if at most one of nine controls reproduces that direction and no matched control equals or exceeds both deletion effects in the same seed. With stronger or more frequent control matches, keep the full horizon sweep and Gemma on hold and report the sensitivity alongside the Sleep contrast. This is a pilot decision rule for one perturbation size and three streams.

### Calibrated sensitivity results

The follow-up finished at 11:18 a.m. ET on December 15, 2026. All nine repeats realized a first-write change of approximately 0.100000% within the specified tolerance. For each seed, the fact IDs, input provenance, and retain-only evaluation matched the 3% Wake-online rerun. Each change below is relative to that seed's retain-only reference.

| Seed | Repeat | WikiText-2 perplexity change | B paraphrase recall change (pp) | A-paraphrase KL (nats) |
|---|---:|---:|---:|---:|
| 42 | 1 | −1.10 | +3.88 | 1.83 |
| 42 | 2 | −2.12 | +5.00 | 1.77 |
| 42 | 3 | −0.96 | +3.38 | 1.62 |
| 43 | 1 | −1.02 | +3.00 | 2.84 |
| 43 | 2 | +0.51 | −1.00 | 3.12 |
| 43 | 3 | −0.13 | +1.00 | 4.11 |
| 44 | 1 | −1.03 | +0.25 | 3.02 |
| 44 | 2 | −3.20 | −2.38 | 2.10 |
| 44 | 3 | −3.84 | −1.75 | 2.37 |

Two of nine controls reproduced both directions, both on seed 44. Zero matched both magnitudes within their seed. On seed 44, deletion lowered perplexity by 4.39 and B recall by 2.00 points. Both matching controls produced smaller perplexity gains, and one produced a larger B recall loss. The directional count exceeded the prespecified limit of one, so the horizon pilot was not launched. The full Part 3 sweep and Part 4 remain on hold. Sleep's reduction in A KL remains consistent across the three matched seeds, with mixed effects on B recall.

### Retained-fact turnover and answer scoring

Each seed contributes two paraphrases for each of 400 B facts. Match by fact ID and paraphrase order. A loss is a correct reference prediction that became incorrect. A gain is the reverse. Fact-level counts sum the changes for the two paraphrases before classifying the fact as a net loss or gain. The table uses first-token correctness for turnover. Its final column separately reports the change in the evaluator's full-answer exact-match score.

| Seed | Comparison vs. its retain-only reference | WikiText-2 perplexity change | Paraphrase losses / gains | Facts with net loss / gain | Full-answer exact match (pp) |
|---|---|---:|---:|---:|---:|
| 42 | Wake at 3% cap | −2.46 | 66 / 53 | 46 / 33 | +0.25 |
| 42 | Wake at 1% cap | −0.36 | 91 / 34 | 66 / 25 | −9.75 |
| 42 | Initialization control | −0.67 | 28 / 51 | 22 / 36 | +7.25 |
| 42 | Calibrated control 1 | −1.10 | 23 / 54 | 20 / 42 | +5.13 |
| 42 | Calibrated control 2 | −2.12 | 15 / 55 | 13 / 43 | +9.13 |
| 42 | Calibrated control 3 | −0.96 | 35 / 62 | 29 / 46 | +5.75 |
| 43 | Wake at 3% cap | −2.03 | 85 / 79 | 62 / 55 | +7.13 |
| 43 | Wake at 1% cap | −0.10 | 89 / 24 | 74 / 18 | −7.13 |
| 43 | Initialization control | +0.22 | 53 / 47 | 43 / 33 | +5.50 |
| 43 | Calibrated control 1 | −1.02 | 38 / 62 | 29 / 44 | +4.75 |
| 43 | Calibrated control 2 | +0.51 | 68 / 60 | 50 / 44 | +3.25 |
| 43 | Calibrated control 3 | −0.13 | 56 / 64 | 44 / 48 | +4.13 |
| 44 | Wake at 3% cap | −4.39 | 60 / 44 | 48 / 35 | +17.25 |
| 44 | Wake at 1% cap | −1.22 | 82 / 32 | 63 / 24 | −15.63 |
| 44 | Initialization control | −3.18 | 43 / 47 | 35 / 36 | +16.00 |
| 44 | Calibrated control 1 | −1.03 | 40 / 42 | 31 / 34 | −1.63 |
| 44 | Calibrated control 2 | −3.20 | 53 / 34 | 42 / 28 | +0.50 |
| 44 | Calibrated control 3 | −3.84 | 54 / 40 | 41 / 31 | −4.50 |

At 3%, many first-token losses were offset by gains. Seed 43 had 164 flips across 800 paraphrases and a net loss of six. Comparing immediately before and after deletion at this cap gave losses and gains of 46/27, 53/10, and 47/11 for seeds 42, 43, and 44. The final gaps to retain-only also reflect differences already present before deletion. On seed 44, the two controls that matched the joint direction shared 17 and 14 of the 60 specific paraphrase losses in the Wake endpoint comparison.

The cap changed the interpretation of retained knowledge. At 3%, full-answer exact match rose on all three seeds alongside the first-token deficit. At 1%, both scores fell on all three. The full-answer signs also held on canonical prompts. The evaluator uses normalized exact match with target-prefix lookahead and greedy generation for ambiguous cases. These results support reporting first-token hit rate and full-answer exact match separately. The phrase “B recall deficit” in the decision analysis above refers to first-token accuracy. The item-level counts and IDs are saved in `results/part2-calibrated-sensitivity/b_paraphrase_transitions.csv`.

The fresh-stream follow-up holds the edit horizon at 400 and pairs both caps on seeds 45, 46, and 47. The prediction is a negative post-deletion first-token gap to retain-only at both caps, with a positive full-answer gap at 3% and a negative full-answer gap at 1%. Read out every seed, the canonical panel, and the immediate before/after deletion contrast. Treat the score-by-cap pattern as replicated if it holds on all three fresh streams. This follow-up leaves the horizon and Gemma decisions unchanged.

### Fresh-stream scoring results

All six Wake-only runs finished on December 15, 2026, at 3:07 p.m. ET. The caps used identical ordered A and B cohorts within each seed. The recorded model and input provenance matched across caps and with the Part 2 rerun. The fresh streams contributed 797, 800, and 799 B paraphrases, respectively. The tables report changes in percentage points for B accuracy and in perplexity units for WikiText-2. Each B cell gives the first-token change followed by the full-answer exact-match change.

| Seed | Cap | B paraphrase vs. retain-only | B canonical vs. retain-only | WikiText-2 vs. retain-only |
|---|---:|---:|---:|---:|
| 45 | 3% | −2.51 / +4.89 | −1.50 / +2.25 | −1.81 |
| 45 | 1% | −2.89 / −8.53 | +1.00 / −8.50 | −0.66 |
| 46 | 3% | −1.63 / −8.38 | +0.50 / −9.75 | −1.54 |
| 46 | 1% | +0.75 / +0.63 | −1.00 / −1.50 | −0.71 |
| 47 | 3% | −9.64 / +2.75 | −11.00 / +2.00 | −3.08 |
| 47 | 1% | −0.38 / −7.01 | −0.25 / −9.50 | −1.67 |

| Seed | Cap | B paraphrase at deletion | B canonical at deletion | WikiText-2 at deletion |
|---|---:|---:|---:|---:|
| 45 | 3% | −2.01 / +13.17 | −2.00 / +13.50 | −5.46 |
| 45 | 1% | −6.15 / −6.02 | −1.50 / −2.25 | −2.98 |
| 46 | 3% | −0.50 / +12.75 | +1.00 / +12.75 | −5.47 |
| 46 | 1% | −1.63 / −0.25 | −1.75 / −1.25 | −1.79 |
| 47 | 3% | −7.88 / +7.63 | −9.50 / +6.50 | −3.86 |
| 47 | 1% | −4.76 / +2.25 | −3.75 / +6.25 | −1.10 |

The prewritten endpoint criterion failed. Seeds 45 and 47 matched the predicted score-by-cap pattern. On seed 46, both paraphrase scores fell relative to retain-only at 3%, and both rose at 1%. The immediate 3% deletion contrast was more consistent on the fresh streams. B paraphrase first-token accuracy fell by 0.50–7.88 points while full-answer exact match rose by 7.63–13.17 points on all three. Canonical full-answer scores rose on all three as well. The original 3% streams had mixed immediate full-answer changes, so the fresh immediate split does not establish a general effect. WikiText-2 perplexity fell in all six fresh runs against both references. The horizon sweep and Gemma remain on hold.

### Answer-length audit and prompt-only check

Tokenize the stored target with the pinned tokenizer and the same leading space as the evaluator. Count the four possible pairs of first-token and full-answer scores by target length, prompt type, and checkpoint. Across the six distinct streams, 4,762 of 4,796 B paraphrases and 2,383 of 2,400 B canonical prompts had one-token targets. The multi-token group is too small for a stable comparison by seed. Counts at each length are in `results/part2-fresh-score-check/b_score_length_audit.csv`.

On seed 46 at 3%, the disagreement is already present among one-token targets. The count of first-token hits that failed full-answer exact match moved as follows.

| Prompt type | One-token targets | Retain-only | Before deletion | After deletion |
|---|---:|---:|---:|---:|
| Paraphrase | 796 | 64 | 226 | 121 |
| Canonical | 398 | 27 | 116 | 70 |

For one-token paraphrases, the full-answer score rose 12.94 points immediately after deletion and ended 8.29 points below retain-only. Both signs also held for canonical prompts. The concentration in one-token targets points to what follows the first token, including answer boundaries and formatting. The saved scores contain no continuation strings, so they do not identify which continuations explain the gap.

The targeted rerun uses only seed 46 at 3% with the previous 400-edit settings. Generate from the original B prompts at retain-only, immediately before deletion, and immediately after deletion. Decode greedily for up to 16 tokens, stopping at EOS or a newline, and use the same normalized answer matcher. Save the strings and compare them item by item with the existing score. First verify that the legacy endpoint scores and cohort match the earlier seed 46 run. Then report full-answer changes against both references for canonical and paraphrased prompts, along with agreement between evaluators and the frequency of hitting the token limit.

#### Prompt-only audit result

The seed 46 rerun finished at 4:02 p.m. ET on December 15, 2026. The input provenance, ordered A and B cohorts, and original endpoint results matched the fresh-stream run exactly. The saved generations also matched the original probe order at all three checkpoints.

| B panel | Prompt-only retain | Before deletion | After deletion | Change at deletion (pp) | Final change vs. retain (pp) |
|---|---:|---:|---:|---:|---:|
| Canonical | 80.00% | 57.75% | 70.50% | +12.75 | −9.50 |
| Paraphrase | 73.75% | 52.63% | 65.38% | +12.75 | −8.38 |

The original and prompt-only scorers agreed on all 2,400 paraphrase classifications across checkpoints and 1,198 of 1,200 canonical classifications. Both differences were prompt-only hits that the original scorer missed. They involved a comma after the target “Kent” and a sentence boundary after “Honda.” The counts of continuations reaching 16 tokens without a newline or EOS were 4, 169, and 241 of 400 canonical prompts and 17, 342, and 449 of 800 paraphrases, in checkpoint order.

The immediate B-paraphrase split survives prompt-only decoding. First-token accuracy fell 0.50 points and full-answer exact match rose 12.75 points. The same full-answer score ended 8.38 points below retain-only. Some gains reflect the answer matcher's treatment of repetition and punctuation. For example, “Antarctica Antarctica…” can fail where “Antarctica. Antarctica…” passes, and “guitar and piano…” can fail where “guitar, piano, and vocals…” passes. The result captures answer-boundary behavior under the current matcher alongside target retrieval. It leaves open how much would persist under semantic grading. The raw continuations are saved in `results/part2-prompt-only-audit/mechanism/46_wake_online.json`.

### Scope of the Parts 1 and 2 findings

At 400 edits, Part 1's target-disjoint FP32 histories diverged on A paraphrases by 2.90–3.56 nats across the three streams. The numerical replay floor was below 0.001 nats on each. That establishes a gap beyond fixed-write replay error. Part 2's independently trained retain-only controls show that editor sensitivity can also produce divergence of similar magnitude. The calibrated comparison failed the horizon pilot rule when two of nine controls reproduced the joint direction of the perplexity and first-token changes.

In the Wake-only cap comparisons, WikiText-2 perplexity after deletion was lower than retain-only in all 12 original and fresh seed-by-cap runs. The B result depends on the score, the reference, and the stream. The predicted endpoint sign pattern held in two of three fresh streams. On seed 46, prompt-only decoding reproduced the immediate scoring split, and the continuations showed examples where punctuation and repetition changed the judgment. Interleaved Sleep reproducibly lowered A-paraphrase KL on the three matched streams, while B first-token accuracy relative to retain-only moved in both directions. These results cover the tested model and 400-edit protocol. The full horizon sweep and Gemma remain on hold.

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
