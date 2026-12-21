# Historical Reversibility in Neural Weight Space

These experiments pair a model that receives and later deletes a cohort of factual edits with a model that learns only the retained cohort. See the [research brief](brief.md) for the estimands, hypotheses, and lineage.

The [Part 2 results and rerun protocol](PART2_RESULTS.md) record the completed mechanism comparisons, provenance limitations, and the revised experiment command.

## Setup and offline check

```sh
uv sync
uv run pytest -q
uv run python -m scripts.run_confound_factorial --smoke --output results/smoke
```

Each runner supports `--smoke` with a deterministic synthetic model, facts, and recovery corpus. Use it to verify dependencies and result formats without downloading checkpoints or datasets.

## Run the experiments

Calibrate on separate pilot streams first. Then supply the numerical KL tolerance and minimum meaningful KL excess chosen before the main streams. Omitting those thresholds leaves the gate unset.

```sh
uv run python -m scripts.run_confound_factorial --calibration-only --seed 137 139 --output results/pilot
uv run python -m scripts.run_confound_factorial --num-tolerance "$NUM_TOLERANCE" --min-effect "$MIN_EFFECT"
uv run python -m scripts.run_mechanism_ablation --cohorts-from results/factorial
uv run python -m scripts.run_horizon_scaling --cohorts-from results/factorial --condition wake_online
uv run python -m scripts.run_horizon_scaling --cohorts-from results/factorial --condition interleaved_sleep
uv run python -m scripts.run_gemma_rep
uv run python -m scripts.make_figures
```

Set `NUM_TOLERANCE` and `MIN_EFFECT` to your chosen values in nats before the second command. The full runs load Hugging Face models and datasets, use MPS when available, and run conditions sequentially. Specify `--model-revision`, `--counterfact-revision`, `--wikitext-revision`, `--c4-revision`, and `--arc-revision` to pin inputs to commit hashes. Pass `--cov-cache` only with verified per-layer covariance files for the pinned checkpoint and calibration corpus. The automatic cache keys computed covariances by model, revision, dtype, and calibration token budget.

Point `--cohorts-from` at the completed Part 1 factorial output to use its ordered expired and retained facts in every Part 2 arm and as the anchor for Part 3. The horizon runner extends the retained stream to the requested length. It reports a fixed first-100 retained panel alongside the full cohort and records a numerical replay floor at each Wake-only checkpoint.

## Decision tests before Parts 3 and 4

Run sensitivity and edit-dose checks on the matched Part 1 cohorts before starting the horizon or Gemma sweep. For the existing cached Llama run, this uses the same C4 token stream and covariance tensors as Parts 1 and 2.

```sh
cohorts=results/part1-gate-20261213-2316/factorial
covariances=../doctor-sleep/cache/llama3b
c4="$covariances/c4_chunks.pt"
revision=d4446454d87d51aa42e1fb174f25acc5f8762331
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run python -m scripts.run_mechanism_ablation \
  --cohorts-from "$cohorts" --model-revision "$revision" --cov-cache "$covariances" \
  --c4-cache "$c4" --sensitivity-only --perturbation 1e-5 --output results/decision-sensitivity
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run python -m scripts.run_mechanism_ablation \
  --cohorts-from "$cohorts" --model-revision "$revision" --cov-cache "$covariances" \
  --c4-cache "$c4" --condition wake_online --wake-cap 0.01 --save-write-directions \
  --output results/decision-cap01
```

The sensitivity output reports the first realized weight perturbation, final weight distance relative to the clean B write, and paired KL across the full panel. Both runs include a full unedited evaluation. Use `--base-only` for just that evaluation, and `--condition frozen_install_inputs` for the activation intervention with an unchanged live-input retain-only reference. The original `frozen_inputs` condition remains available for reproducing the Part 2 results. Wake write directions are the singular vectors of the clipped rank-one proposals before precision-dependent merging.

`--c4-cache` reads the original stream in stored train-then-validation order, then allocates evaluation, spectral, recovery, and interleaved Sleep chunks using the same code as the streaming loader. New results record hashes of the loaded inputs, including each covariance file, plus supplied dataset revisions and the resolved or explicitly pinned model revision. An offline dataset hash identifies the consumed content even when its Hub revision is unavailable. A covariance hash identifies the matrix used. Use a fresh `--cache` without `--cov-cache` to recompute covariances when verifying their calibration provenance. Parts 1 and 2 ran with spectral analysis disabled. The stopped directory `results/part2-20261213-2314` is superseded by `results/part2-matched-20261214-1304`.

Use `--condition NAME` to run selected arms. The mechanism arms are `wake_online`, `early_downdate`, `wake_static`, `frozen_inputs`, `single_layer_static`, and `interleaved_sleep`. The Gemma run defaults to paired Wake-only and interleaved-Sleep arms. Select additional mechanism arms based on the Llama results. The horizon runner defaults to 100, 400, and 1,000 retained edits. Spectral profiles are on by default in the horizon and Gemma runners and can be disabled with `--no-spectral`.

Results include paired item-level outcomes, KL and JS, rollback weights and logits, Sleep diagnostics, the edit ID manifests, and per-process peak resident memory. Full-vocabulary evaluation writes temporary reference tensors to disk. Set `--scratch` to a volume with room for tens of GB for a full multi-horizon run. Temporary checkpoints are cleaned up at the end of each condition. Each completed condition writes its own JSON file.
