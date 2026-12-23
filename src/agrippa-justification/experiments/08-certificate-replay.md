# A2 · Verify the source trace and certificate

The tracing run showed two ways for an independence judgment to go wrong. The model could name the wrong readings or misread a certificate after naming the right ones. This replay measures what happens when software checks the certificate alone or checks both the report paths and the certificate. [Tracing results](07-certificate-tracing.md)

## Method

Replay all 72 saved model responses. Parse the report references, source links, terminal readings, and certificates from the evidence in each original prompt. The replay derives its judgments from those records and the proposed reading IDs. The expected labels are used only for scoring. There are no new model calls.

1. **Pair check.** Classify the model’s two proposed readings using the certificates. A certificate must name that exact pair. The check also requires both proposed IDs to be readings in the supplied records.
2. **Verified trace.** Follow each report to its terminal reading and compare both IDs with the model’s proposals in report order. Apply the pair check when they match. Return `unknown` when they differ or a path cannot be resolved.
3. **Full traversal.** Follow the report paths and classify the resulting pair directly from the records. This is a reference for the model’s contribution when all source links and certificates are already explicit.

## Results

Each row covers 18 valid pairs and 18 wrong-pair controls.

| Model | Decision rule | Correct labels | Valid independence | False independence | False shared source |
|---|---|---:|---:|---:|---:|
| 4B | Model verdict | 25/36 | 8/18 | 1/18 | 0/36 |
| 4B | Pair check | 30/36 | 13/18 | 1/18 | 0/36 |
| 4B | Verified trace | 29/36 | 11/18 | 0/18 | 0/36 |
| 9B | Model verdict | 30/36 | 13/18 | 1/18 | 5/36 |
| 9B | Pair check | 29/36 | 13/18 | 2/18 | 5/36 |
| 9B | Verified trace | 31/36 | 13/18 | 0/18 | 0/36 |
| Either | Full traversal | 36/36 | 18/18 | 0/18 | 0/36 |

In the 9B orchard case, the pair check corrected the model’s false independence verdict because the proposed readings were right. In the reservoir and station controls, the model had abstained after naming the wrong readings. A certificate really did cover those substituted pairs, so the pair check introduced two false independence verdicts. The verified trace rejected the substitutions. All of its remaining errors on both models were abstentions on valid pairs.

Full traversal matched the reference labels on every replay. In these cases the input already contains an explicit source graph. The comparison leaves open how well a system can retrieve those records or turn less structured records into a correct graph.

The [verified evidence search](09-verified-search.md) applies the check to records acquired under a request budget.

## Reproduction

```sh
python3 src/agrippa-justification/experiments/08-certificate-replay.py /tmp/agrippa-certificate-replay.jsonl
```

[Per-case replay results](08-certificate-replay-results.jsonl)
