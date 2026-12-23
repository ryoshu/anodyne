# A3 · Qwen label-order augmentation on matched coverage pairs

The experiment crosses default-order and mixed-order training with the selected and nearby control layers from the [previous Lean follow-up](lean_lofo.md). All arms use the same 24 training examples and report wording across three Boolean families, rank-2 adapters on two MLP down projections, 20 Adam steps at `1.5e-3`, and a 3% per-layer Frobenius norm cap. Mixed-order training uses eight label permutations with three prompts each. The four shuffled test orders place each label at each position exactly once and are absent from training. All runs use one seed per fold, shared across its four arms.

Lean verified 15 distinct cases across four held-out families. Each has exactly one admissible assignment, and the conclusion holds there. Within a pair, the formula, assignment, and observed counts stay the same. One report says only the displayed row was inspected and calls for `undetermined`. The other says all assignments were inspected and calls for `preserved`. Each pair appears in two report formats held out of training. Evaluation picks the largest of the four candidate first-token logits.

The primary score requires both verdicts to be correct on every shuffled order for a given case and report format. It counts 30 rendered pairs across 15 underlying cases. The per-order score still requires both verdicts on the same order.

## Paired verdicts

| Condition | All four shuffles | Individual shuffles | Default order | Reversed order |
|---|---:|---:|---:|---:|
| Unedited | 0/30 | 0/120 | 0/30 | 0/30 |
| Selected layers, default training | 0/30 | 3/120 | 2/30 | 1/30 |
| Selected layers, mixed training | 0/30 | 8/120 | 3/30 | 3/30 |
| Nearby control, default training | 0/30 | 1/120 | 0/30 | 0/30 |
| Nearby control, mixed training | 0/30 | 7/120 | 0/30 | 1/30 |

Mixed-order training produced similar gains on individual shuffles at the selected layers (+5 correct pairs) and nearby controls (+6). Every condition scored zero on the primary test. The selected-layer gain came from the beginning family, and the control gain came from composition.

## Verdict and margin diagnostics on shuffled orders

The margin shift subtracts the exhaustive report's `undetermined − preserved`
margin from the partial report's margin. A positive value moves in the expected direction.

| Condition | Partial correct | Exhaustive correct | Positive margin shift | Mean margin shift |
|---|---:|---:|---:|---:|
| Unedited | 0/120 | 95/120 | 55/120 | +0.040 |
| Selected layers, default training | 11/120 | 105/120 | 62/120 | -0.057 |
| Selected layers, mixed training | 40/120 | 53/120 | 81/120 | +0.604 |
| Nearby control, default training | 27/120 | 89/120 | 55/120 | -0.129 |
| Nearby control, mixed training | 50/120 | 59/120 | 78/120 | +0.512 |

Both layer sets became more likely to move the partial report's margin in the expected direction. They also traded higher partial-report accuracy for lower exhaustive-report accuracy. The results support a small benefit from order augmentation at either layer set, with little evidence of an advantage from the layer selection method on this test.

All 16 edits restored the original weight tensors exactly. The post-restore
label logits matched the pre-edit probe batch exactly in every arm.

- [Raw results](results/lean_order_augmentation.json)
- [Runner](scripts/run_lean_order_augmentation.py)

## Reproduction

```sh
cd src/platos-weight-space
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=. .venv/bin/python -B scripts/run_lean_order_augmentation.py
```
