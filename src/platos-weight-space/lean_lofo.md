# A3 · Lean-enumerated, leave-one-family-out LoRA

The follow-up compares layer selection with a nearby-layer control on the A3 epistemic verdict task. It uses the same four Boolean families as the earlier probes. Lean enumerates the admissible assignments and countermodels for each revision, and the runner uses those sets to render all four evidence regimes. The partial report reveals one confirming assignment. The countermodel report reveals one falsifying admissible assignment. The other two reports cover the full universe.

For each fold, the runner builds residual mean-difference directions from the three training families and ranks layers by the shift in the `undetermined − preserved` margin on partial reports relative to the three decisive regimes. Both arms train rank-2 LoRA on the MLP down projections at two layers for Qwen and three for Llama and Gemma. Control layers are sampled without replacement from nearby unselected layers. Each pair uses the same initialization seed, training prompts, 20 Adam steps, learning rate of `1.5e-3`, and per-layer 3% Frobenius norm cap.

Evaluation crosses the held-out family with two unseen report formats and six label orders. The four shuffled orders place each label in each position once and exclude the default and reversed orders. Accuracy uses the largest of the four candidate first-token logits. The run saves those logits for each prediction. After each edit, it restores copies of the original weights and checks exact equality of the restored weights and of the 72 evaluation prompts' four label logits.

- [Runner](scripts/run_lean_lofo.py)
- [Raw results](results/lean_lofo.json)

## Results on unseen wording

| Model | Label order | Unedited | Selected layers | Nearby control |
|---|---|---:|---:|---:|
| gemma-2-2b | Default | 7/32 | 13/32 | 14/32 |
| gemma-2-2b | Reversed | 7/32 | 12/32 | 8/32 |
| gemma-2-2b | Four shuffles | 32/128 | 50/128 | 43/128 |
| Llama-3.2-3B | Default | 8/32 | 16/32 | 18/32 |
| Llama-3.2-3B | Reversed | 5/32 | 8/32 | 8/32 |
| Llama-3.2-3B | Four shuffles | 47/128 | 49/128 | 52/128 |
| Qwen2.5-7B | Default | 9/32 | 20/32 | 20/32 |
| Qwen2.5-7B | Reversed | 5/32 | 12/32 | 16/32 |
| Qwen2.5-7B | Four shuffles | 38/128 | 56/128 | 52/128 |

Requiring the correct verdict under **all four shuffles** gives these case-level counts.

| Model | Unedited | Selected layers | Nearby control |
|---|---:|---:|---:|
| gemma-2-2b | 7/32 | 6/32 | 3/32 |
| Llama-3.2-3B | 0/32 | 0/32 | 0/32 |
| Qwen2.5-7B | 7/32 | 9/32 | 5/32 |

Across all six orders on unseen wording, the selected layers led the nearby controls on Gemma (75/192 vs. 65/192), trailed on Llama (73/192 vs. 78/192), and tied on Qwen (88/192 each). On the four shuffles alone, the selected layers beat the controls in two of four families for Gemma and Qwen. Qwen's selected edit had the most cases right under every shuffle, at 9/32.

The edits improved average verdict accuracy on unseen report formats over the unedited checkpoints. The matched comparison gives mixed evidence that the layer selection method accounts for that gain. The held-out formats change how the report presents its evidence and retain the same coverage phrases and counts.

All 24 edits restored the original edited tensors and the evaluation label logits exactly.
Each model used a single seed and four Boolean families. The shuffled prompts reuse the
same underlying reports, so the shuffled totals count prompt presentations.

## Reproduction

```sh
cd src/platos-weight-space
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=. .venv/bin/python -B scripts/run_lean_lofo.py
```
