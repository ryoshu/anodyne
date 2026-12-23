# A2 · Record order results

`qwen3.5:4b` recognized a shared source in **5 of 6 cases** when each report preceded its source and the distractor came last. Moving only the distractor to the front or reversing only the report and source within each group reduced that score to **0 of 6**. Both patterns held on the original and new panels. [Experiment brief](05-record-order-brief.md)

## Results

Each presentation covered 24 cases across the two panels. Six cases shared a source, six had certified independent sources, and twelve left the relationship unresolved. The graph traversal agreed with the expected label for every presentation. All 120 model outputs were valid labels.

| Presentation | Shared source, original | Shared source, new | Certified independence | Unresolved |
|---|---:|---:|---:|---:|
| Report first, distractor last | 2/3 | 3/3 | 0/6 | 12/12 |
| Report first, distractor first | 0/3 | 0/3 | 0/6 | 12/12 |
| Source first, distractor last | 0/3 | 0/3 | 0/6 | 12/12 |
| Source first, distractor first | 0/3 | 0/3 | 0/6 | 12/12 |
| Full reversal, including report group order | 0/3 | 0/3 | 0/6 | 12/12 |

The two reference presentations reproduced all 24 plain answers from the earlier fixed evidence comparison with identical prompts. Across the new run, the model abstained on 29 of 30 presentations with certified independent readings. It called the remaining one `shared`. There were no unsupported independence claims.

## Scope

Either change alone was sufficient to remove every previously correct shared-source judgment in this model and task. The test moves an existing distractor and keeps the evidence content fixed. It gives no estimate of what would happen if the distractor were removed. Each case has one decoding run per presentation, and the new scenarios reuse the same graph pattern. The persistent independence error is a separate finding that calls for varying how the certificate is expressed while holding the record order fixed.

The [certificate format comparison](06-certificate-format.md) follows up on the independence errors.

## Reproduction

Run from the repo root with the local Ollama server running. The runner reuses the fixed evidence prompt with the same decoding settings.

```sh
python3 src/agrippa-justification/experiments/05-ollama-record-order.py /tmp/agrippa-record-order.jsonl
```

[Raw prompts and responses](05-ollama-record-order-results.jsonl)
