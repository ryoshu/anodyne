# A2 · Evidence required before a verdict

The action menu prevented unavailable requests while leaving early answers available. This follow-up reuses the two models and 12 cases per model from the constrained-menu comparison. It changes which actions are offered before the report paths have been traced. [Menu constraint results](10-query-constraints.md)

## Design

Offer only unqueried record IDs while either report path remains incomplete and queries are available. Once both paths reach a reading, offer the same three verdicts as before. If the budget is exhausted or there are no more queryable records before the paths are complete, offer only `unknown`. The model still chooses which record to request, including the unrelated record. The budget remains four requests. The checker decides the supported label from the retrieved records.

Compare completed paths, valid independence, false independence, and false shared-source labels with the saved constrained-menu runs. These reused cases serve as a targeted diagnostic.

## Results

Both models completed every report path in four requests after the stopping gate was applied. Neither made an illegal choice.

| Model and menu | Complete traces | Correct model verdicts | Correct verified verdicts |
|---|---:|---:|---:|
| 4B, early verdict allowed | 0/12 | 6/12 | 6/12 |
| 4B, verdict requires complete paths | 12/12 | 5/12 | 12/12 |
| 9B, early verdict allowed | 2/12 | 2/12 | 7/12 |
| 9B, verdict requires complete paths | 12/12 | 12/12 | 12/12 |

With complete paths, 4B called seven distinct-reading pairs `shared`. Its correct verdicts fell by one even as it acquired every relevant record. The verifier corrected all seven errors. On the same cases 9B recognized all six valid certificates and abstained on all six wrong-pair certificates.

The gate changes the search trajectory and the evidence in context. This run measures the resulting system behavior on known cases. [Full transcripts](11-ollama-stopping-policy-results.jsonl)

## Reproduction

```sh
python3 src/agrippa-justification/experiments/11-ollama-stopping-policy.py /tmp/agrippa-stopping-policy.jsonl
```
