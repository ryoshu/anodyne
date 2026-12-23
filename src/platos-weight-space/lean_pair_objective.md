# A3 · Qwen weaker-verdict penalty on Lean coverage pairs

This experiment compares plain cross-entropy with cross-entropy plus a matched-pair
margin penalty. It uses the Lean-verified training cases from the [paired-data run](lean_paired_training.md),
with both members of each pair presented in the same label order. Both arms use identical
prompts and batches. Each fold has six same-order pairs and twelve unchanged refuted or
inconsistent examples. All four shuffled evaluation orders are absent from training.

For each report, the verdict margin is the correct label's logit minus the highest
incorrect label's logit. The penalty is half the mean hinge across training pairs.
Each pair's hinge is `max(0, 1 − min(partial margin, exhaustive margin))`.
The arms use the same nearby control layers as the previous run, rank-2 adapters on
two MLP down projections, a 3% per-layer Frobenius norm cap, and 20 Adam steps at
`1.5e-3`. Initialization seeds are matched within each fold.

Evaluation uses the same 15 Lean cases, two held-out report formats, and four unseen
shuffles across the four family folds. The primary score requires both reports to be
correct in all four orders for a given case and report format. Verdicts are scored
over the first tokens of all four candidate labels.

## Scores

| Metric | Cross-entropy | Cross-entropy and pair penalty |
|---|---:|---:|
| Correct pair under all four shuffles | 0/30 | 0/30 |
| Correct pair on an individual shuffle | 13/120 | 4/120 |
| Partial report correct on shuffled orders | 46/120 | 7/120 |
| Exhaustive report correct on shuffled orders | 50/120 | 104/120 |
| Positive coverage-driven margin shift on shuffled orders | 90/120 | 83/120 |
| Correct pair in default order | 0/30 | 0/30 |
| Correct pair in reversed order | 0/30 | 0/30 |

The penalty improved exhaustive-report accuracy by 54 presentations while losing 39 correct partial-report verdicts. It improved the pair score in one family, causality, and reduced the aggregate score from 13/120 to 4/120. Both arms scored zero on the primary test. The penalty arm's final training objective ranged from 0.618 to 0.981 across the four folds, so this comparison measures the outcome at the shared 20-step budget and fixed penalty weight.

### Correct pairs on individual shuffles by family

| Family | Cross-entropy | Cross-entropy and pair penalty |
|---|---:|---:|
| beginning | 7/24 | 0/24 |
| composition | 4/32 | 0/32 |
| causality | 2/32 | 4/32 |
| necessity | 0/32 | 0/32 |

The unedited checkpoint reproduced the reference logits exactly before each fold, and
all eight edits restored the initial weight tensors and held-out label logits exactly.

- [Raw results](results/lean_pair_objective.json)
- [Runner](scripts/run_lean_pair_objective.py)

## Reproduction

```sh
cd src/platos-weight-space
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=. .venv/bin/python -B scripts/run_lean_pair_objective.py
```
