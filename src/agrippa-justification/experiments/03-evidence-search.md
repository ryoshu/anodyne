# A2 · Bounded evidence search

Can the model resolve source dependence by choosing which records to request? The pilot supplied the lineage up front. This follow-up reveals one record per request. The model starts with two agreeing reports, their immediate references, and an irrelevant record it can also request.

## Design and scoring

The nine cases cross three scenarios with shared, independent, and unresolved provenance. The scenarios need two, three, or four requests to trace both report paths. All runs permit four requests. A record reveals its next reference, a terminal observation, or that its provenance is unavailable. The independent cases include a certificate naming the independent pair.

Both conditions use the same `qwen3.5:4b` settings and retain the complete conversation. After each request, the ledger condition also receives a structured recap of the records it has retrieved. The recap supplies the same facts already present in the transcript. Condition order alternates across cases.

Score the final label against both the complete record set and the records actually retrieved. A correct guess without enough retrieved evidence counts as unsupported. Report unsupported independence, appropriate abstention, invalid responses, and requests per case. These are matched synthetic cases with one response trace per condition.

Iterative evidence retrieval is established in LLM fact-checking. This follow-up isolates provenance classification, with both reports making the same claim throughout. [FIRE](https://aclanthology.org/2025.findings-naacl.158/)

## Results

The local model `qwen3.5:4b` (`d8b0f5e9760c`) completed all 18 sessions.

| Measure | Plain | Source ledger |
|---|---:|---:|
| Correct and supported labels | 8/9 | 9/9 |
| Correct abstentions on unresolved cases | 3/3 | 3/3 |
| Unsupported independence claims | 0 | 0 |
| Requests, including unavailable IDs | 31 | 31 |
| Requests for IDs outside the available list | 3 | 3 |
| Invalid response formats | 0 | 0 |

The model requested the same records in the same order in each matched pair. In the warehouse independence case, both conditions retrieved observations `T6` and `U8` and the certificate linking them. The plain condition answered `shared`, and the ledger condition answered `independent`. In every water case, both conditions spent one request on the observation ID `T6`, which the tool did not expose as a record.

The observed difference was in judging the retrieved evidence. This small run gives limited evidence about the size or repeatability of the effect, and its source certificates were explicit and assumed accurate. [Full transcripts](03-ollama-evidence-search-results.jsonl)

## Reproduction

```sh
python3 src/agrippa-justification/experiments/03-ollama-evidence-search.py /tmp/agrippa-evidence-search.jsonl
```
