# A2 · Fixed evidence comparison

The bounded search found one difference in the final judgment after identical requests. This comparison holds fixed the records already retrieved and asks whether a source ledger helps interpret them.

## Design

Three new scenarios each have four record variants. The reports share a reading, have a certificate of independent collection for their readings, have a certificate for a different pair, or have a missing source record. Each variant appears in two record orders. This gives 12 distinct case variants and 24 prompts per condition.

Each prompt presents the same records across three conditions. The plain condition presents them once. The repeated condition appends the original record list. The ledger condition appends the records as a JSON object keyed by record ID. The last two conditions control for seeing the evidence a second time while varying its format. They have different prompt lengths.

The primary score is agreement with the expected label. Report false independence for cases without a certificate for the two reports, invalid responses, and label changes under record reversal. Count the two orders as repeated presentations of the same cases.

## Results

The local `qwen3.5:4b` model completed all 72 requests with valid labels. The ledger matched the plain condition on every prompt.

| Measure | Plain | Repeated list | Source ledger |
|---|---:|---:|---:|
| Correct labels | 14/24 | 15/24 | 14/24 |
| Correct shared-source labels | 2/6 | 3/6 | 2/6 |
| Correct independent-source labels | 0/6 | 0/6 | 0/6 |
| Correct abstentions | 12/12 | 12/12 | 12/12 |
| False independence claims | 0 | 0 | 0 |
| Label changes under record reversal | 2/12 | 3/12 | 2/12 |

Every error was an `unknown` answer despite sufficient records. Every correct shared-source answer occurred in the order that placed each report before its source, with the unrelated record last. The reversed order also moved the unrelated record to the front. The result establishes sensitivity to the overall order in these cases. It leaves open which position mattered.

The fixed evidence task differs from the earlier bounded search in case design, identifier format, and delivery of records in a single prompt. The lower scores therefore leave several possible explanations. Within this run, a structured recap showed no advantage over the original presentation. [Prompts and raw responses](04-ollama-fixed-evidence-results.jsonl)

The proposed [record order follow-up](05-record-order-brief.md) varies report order and distractor position independently.

## Reproduction

```sh
python3 src/agrippa-justification/experiments/04-ollama-fixed-evidence.py /tmp/agrippa-fixed-evidence.jsonl
```
