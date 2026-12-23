# A3 · Training Qwen on matched Lean coverage reports

This follow-up compares ordinary mixed-order training with mixed-order training on matched
coverage pairs. It uses the nearby control layers and archived ordinary mixed-order scores
from the [order-augmentation run](lean_order_augmentation.md). The new run reproduced the
unedited first-token verdict logits exactly on all held-out prompts before applying each edit.

In each leave-one-family-out fold, the new arm replaces the six ordinary partial reports and
six ordinary preserved reports with six two-report training pairs from the other three
families. Lean verifies that each pair has one admissible assignment and that it satisfies
the conclusion. The reports share the assignment and counts. Their descriptions of search
coverage differ. The twelve refuted and inconsistent prompts and all 24 per-example label
orders are identical to the ordinary arm. Training uses the same seeds, cross-entropy loss,
rank-2 adapters, two MLP down projections, 3% per-layer norm cap, and 20 Adam steps at `1.5e-3`.

Both arms are scored on the same 15 held-out cases rendered in two unseen formats under four
unseen shuffled label orders. Each correct pair requires the correct verdict on both reports.

## Scores

| Metric | Ordinary mixed-order training | Paired mixed-order training |
|---|---:|---:|
| Correct pair under all four shuffles | 0/30 | 0/30 |
| Correct pair on an individual shuffle | 7/120 | 7/120 |
| Partial report correct | 50/120 | 43/120 |
| Exhaustive report correct | 59/120 | 54/120 |
| Positive coverage-driven margin shift | 78/120 | 54/120 |
| Correct pair in default order | 0/30 | 3/30 |
| Correct pair in reversed order | 1/30 | 5/30 |

Paired training helped on the default and reversed orders, but left the shuffled pair score unchanged. Causality gained five correct shuffled presentations and composition lost five. Across shuffles, both individual verdict scores declined, and the partial report moved the `undetermined − preserved` margin in the expected direction less often. This run gives little evidence that adding matched examples under the same cross-entropy objective improves coverage sensitivity across unseen orders.

### Correct pairs on individual shuffles by family

| Family | Ordinary | Paired |
|---|---:|---:|
| beginning | 0/24 | 0/24 |
| composition | 6/32 | 1/32 |
| causality | 0/32 | 5/32 |
| necessity | 1/32 | 1/32 |

All four edits restored the original weights and held-out label logits exactly.

- [Raw results](results/lean_paired_training.json)
- [Runner](scripts/run_lean_paired_training.py)

## Reproduction

```sh
cd src/platos-weight-space
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=. .venv/bin/python -B scripts/run_lean_paired_training.py
```
